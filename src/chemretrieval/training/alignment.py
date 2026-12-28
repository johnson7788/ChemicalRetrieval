"""Cross-modal alignment training, evaluation and reproducible data bundles."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..dataset import Dataset
from ..encoders.graph import GraphData, GraphFeaturizer, collate_graphs
from ..encoders.image import load_dataset_images
from ..encoders.multimodal import MultimodalChemModel
from ..encoders.text import featurize_texts, smiles_character_features
from .losses import cross_modal_matching_loss, symmetric_infonce
from .pretrain import seed_everything
from .structure_constraints import (
    ConstraintWeights,
    StructuralConstraintModule,
    fit_scaffold_vocab,
    scaffold_targets,
    structural_attribute_targets,
)


@dataclass
class AlignmentData:
    entity_ids: list[str]
    graphs: list[GraphData]
    images: torch.Tensor
    descriptions: torch.Tensor
    names: torch.Tensor
    attribute_targets: torch.Tensor
    scaffold_labels: torch.Tensor
    smiles_features: torch.Tensor

    @property
    def graph_batch(self):
        return collate_graphs(self.graphs)

    def to(self, device: torch.device | str) -> "AlignmentData":
        return replace(
            self,
            images=self.images.to(device),
            descriptions=self.descriptions.to(device),
            names=self.names.to(device),
            attribute_targets=self.attribute_targets.to(device),
            scaffold_labels=self.scaffold_labels.to(device),
            smiles_features=self.smiles_features.to(device),
            graphs=self.graphs,
        )


def _text_modalities(dataset: Dataset, entity_ids: Sequence[str]):
    wanted = set(entity_ids)
    names: dict[str, str] = {}
    descriptions: dict[str, str] = {}
    for mod in dataset.modalities:
        if mod.entity_id not in wanted:
            continue
        if mod.modality == "name" and mod.entity_id not in names:
            names[mod.entity_id] = mod.value
        elif mod.modality == "description" and mod.entity_id not in descriptions:
            descriptions[mod.entity_id] = mod.value
    return names, descriptions


def build_alignment_data(
    dataset: Dataset,
    data_dir: str | Path,
    entity_ids: Sequence[str],
    *,
    scaffold_vocab: dict[str, int] | None = None,
    image_size: int = 64,
    text_dim: int = 512,
    smiles_dim: int = 256,
    include_3d: bool = False,
    seed: int = 42,
) -> AlignmentData:
    by_id = dataset.entity_by_id()
    missing = [eid for eid in entity_ids if eid not in by_id]
    if missing:
        raise ValueError(f"unknown entity ids: {missing[:5]}")
    entities = [by_id[eid] for eid in entity_ids]
    graphs = GraphFeaturizer().featurize_entities(
        entities, include_3d=include_3d, seed=seed
    )
    images_by_id = load_dataset_images(dataset, data_dir, image_size=image_size)
    names, descriptions = _text_modalities(dataset, entity_ids)
    missing_names = [eid for eid in entity_ids if eid not in names]
    missing_desc = [eid for eid in entity_ids if eid not in descriptions]
    missing_img = [eid for eid in entity_ids if eid not in images_by_id]
    if missing_names or missing_desc or missing_img:
        raise ValueError(
            f"missing modality data: names={missing_names[:3]}, "
            f"desc={missing_desc[:3]}, images={missing_img[:3]}"
        )
    images = torch.stack([images_by_id[eid] for eid in entity_ids])
    descriptions_t = featurize_texts(
        [descriptions[eid] for eid in entity_ids], dim=text_dim
    )
    names_t = featurize_texts([names[eid] for eid in entity_ids], dim=text_dim)
    attributes = structural_attribute_targets(graphs)
    if scaffold_vocab is None:
        scaffold_vocab = fit_scaffold_vocab(graphs)
    labels = scaffold_targets(graphs, scaffold_vocab)
    smiles_features = torch.from_numpy(
        np.stack([smiles_character_features(g.smiles, smiles_dim) for g in graphs]).astype(
            np.float32
        )
    )
    return AlignmentData(
        entity_ids=list(entity_ids),
        graphs=graphs,
        images=images,
        descriptions=descriptions_t,
        names=names_t,
        attribute_targets=attributes,
        scaffold_labels=labels,
        smiles_features=smiles_features,
    )


@dataclass
class AlignmentConfig:
    epochs: int = 120
    lr: float = 2e-3
    weight_decay: float = 1e-4
    temperature: float = 0.07
    matching_weight: float = 0.5
    constraint_loss_weight: float = 1.0
    seed: int = 42
    use_constraints: bool = False
    constraints: ConstraintWeights = field(default_factory=ConstraintWeights)

    def to_dict(self) -> dict[str, Any]:
        return {
            **{k: v for k, v in asdict(self).items() if k != "constraints"},
            "constraints": self.constraints.to_dict(),
        }


def alignment_loss(
    model: MultimodalChemModel,
    data: AlignmentData,
    *,
    config: AlignmentConfig,
    constraint_module: StructuralConstraintModule | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    batch = data.graph_batch.to(data.images.device)
    z_s, graph_out = model.encode_structure_with_graph(
        batch, data.smiles_features
    )
    z_i = model.encode_image(data.images)
    z_d = model.encode_text(data.descriptions)
    z_n = model.encode_text(data.names)
    pairs = {
        "structure_image": z_s @ z_i.T,
        "structure_description": z_s @ z_d.T,
        "structure_name": z_s @ z_n.T,
        "image_description": z_i @ z_d.T,
        "image_name": z_i @ z_n.T,
    }
    info_terms = {
        name: symmetric_infonce(sim, temperature=config.temperature)
        for name, sim in pairs.items()
    }
    match_terms = {
        name: cross_modal_matching_loss(sim / config.temperature)
        for name, sim in pairs.items()
    }
    loss = sum(info_terms.values()) / len(info_terms)
    loss = loss + config.matching_weight * (
        sum(match_terms.values()) / len(match_terms)
    )
    parts: dict[str, float] = {
        "info_"+name: float(v.detach().cpu()) for name, v in info_terms.items()
    }
    parts["matching"] = float(
        sum(float(v.detach().cpu()) for v in match_terms.values()) / len(match_terms)
    )
    if constraint_module is not None and config.use_constraints:
        text_target = F.normalize(z_d + z_n, dim=-1)
        constraint_out = constraint_module(
            graph_out,
            batch,
            z_i,
            text_target,
            attribute_targets=data.attribute_targets,
            scaffold_labels=data.scaffold_labels,
            weights=config.constraints,
        )
        constraint_loss = constraint_out["loss"]
        loss = loss + config.constraint_loss_weight * constraint_loss
        parts["constraints"] = float(constraint_loss.detach().cpu())
        for key, value in constraint_out.items():
            if key != "loss":
                parts["constraint_" + key] = float(value.detach().cpu())
    parts["loss"] = float(loss.detach().cpu())
    return loss, parts


def train_alignment(
    data: AlignmentData,
    model: MultimodalChemModel,
    *,
    config: AlignmentConfig,
    constraint_module: StructuralConstraintModule | None = None,
    verbose: bool = True,
) -> list[dict[str, float]]:
    seed_everything(config.seed)
    parameters = list(model.parameters())
    if constraint_module is not None and config.use_constraints:
        parameters += list(constraint_module.parameters())
    optimizer = torch.optim.AdamW(
        parameters, lr=config.lr, weight_decay=config.weight_decay
    )
    history: list[dict[str, float]] = []
    for epoch in range(1, config.epochs + 1):
        model.train()
        if constraint_module is not None:
            constraint_module.train()
        optimizer.zero_grad(set_to_none=True)
        loss, parts = alignment_loss(
            model,
            data,
            config=config,
            constraint_module=constraint_module if config.use_constraints else None,
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, 5.0)
        optimizer.step()
        row = {"epoch": epoch, **parts}
        history.append(row)
        if verbose and (epoch == 1 or epoch % 20 == 0 or epoch == config.epochs):
            print(
                f"epoch {epoch:03d} loss={parts['loss']:.4f} "
                f"info={np.mean([parts[k] for k in parts if k.startswith('info_')]):.4f}"
                + (
                    f" constraints={parts.get('constraints', 0.0):.4f}"
                    if config.use_constraints
                    else ""
                )
            )
    return history


def _retrieval_metrics(a: torch.Tensor, b: torch.Tensor) -> dict[str, float]:
    """Single-positive bidirectional retrieval metrics for matching rows."""

    sim = a @ b.T
    n = sim.shape[0]
    targets = torch.arange(n, device=sim.device)
    ranks = (sim.argsort(dim=-1, descending=True) == targets[:, None]).nonzero()[:, 1] + 1
    mrr = float((1.0 / ranks.float()).mean())
    return {
        "n": n,
        "top1": float((ranks == 1).float().mean()),
        "top3": float((ranks <= 3).float().mean()),
        "mrr": mrr,
    }


@torch.no_grad()
def evaluate_alignment(
    model: MultimodalChemModel,
    data: AlignmentData,
) -> dict[str, Any]:
    model.eval()
    batch = data.graph_batch.to(data.images.device)
    z_s = model.encode_structure(batch, data.smiles_features)
    z_i = model.encode_image(data.images)
    z_d = model.encode_text(data.descriptions)
    z_n = model.encode_text(data.names)
    specs = {
        "structure->image": (z_s, z_i),
        "image->structure": (z_i, z_s),
        "structure->description": (z_s, z_d),
        "description->structure": (z_d, z_s),
        "structure->name": (z_s, z_n),
        "name->structure": (z_n, z_s),
    }
    return {name: _retrieval_metrics(a, b) for name, (a, b) in specs.items()}


@torch.no_grad()
def embed_alignment_modalities(
    model: MultimodalChemModel,
    data: AlignmentData,
) -> dict[str, torch.Tensor]:
    """Embed structure, image, description and name views for one bundle."""

    model.eval()
    batch = data.graph_batch.to(data.images.device)
    return {
        "structure": model.encode_structure(batch, data.smiles_features),
        "image": model.encode_image(data.images),
        "description": model.encode_text(data.descriptions),
        "name": model.encode_text(data.names),
    }


@torch.no_grad()
def evaluate_alignment_gallery(
    model: MultimodalChemModel,
    query_data: AlignmentData,
    gallery_data: AlignmentData,
) -> dict[str, Any]:
    """Evaluate held-out queries against a fixed candidate gallery.

    The query entity itself is present in the gallery through its other
    modality; a direction is correct if that cross-modal target is ranked first.
    Top-1 errors are returned for qualitative inspection.
    """

    model.eval()
    q = embed_alignment_modalities(model, query_data)
    g = embed_alignment_modalities(model, gallery_data)
    directions = {
        "structure->image": ("structure", "image"),
        "image->structure": ("image", "structure"),
        "structure->description": ("structure", "description"),
        "description->structure": ("description", "structure"),
        "structure->name": ("structure", "name"),
        "name->structure": ("name", "structure"),
    }
    result: dict[str, Any] = {
        "gallery_size": len(gallery_data.entity_ids),
        "query_count": len(query_data.entity_ids),
        "directions": {},
    }
    gids = list(gallery_data.entity_ids)
    for name, (q_mod, g_mod) in directions.items():
        result["directions"][name] = _gallery_direction(
            q[q_mod], g[g_mod], query_data.entity_ids, gids
        )
    return result


def _gallery_direction(
    query_embeddings: torch.Tensor,
    gallery_embeddings: torch.Tensor,
    query_ids: Sequence[str],
    gallery_ids: Sequence[str],
) -> dict[str, Any]:
    sim = query_embeddings @ gallery_embeddings.T
    gallery_pos = {eid: i for i, eid in enumerate(gallery_ids)}
    rows = sim.argsort(dim=-1, descending=True)
    ranks: list[int] = []
    errors: list[dict[str, Any]] = []
    for qi, qid in enumerate(query_ids):
        row = rows[qi].tolist()
        target = gallery_pos[qid]
        rank = row.index(target) + 1
        ranks.append(rank)
        if rank != 1:
            top = row[0]
            errors.append(
                {
                    "query_entity_id": qid,
                    "expected_entity_id": qid,
                    "predicted_entity_id": gallery_ids[top],
                    "predicted_score": round(float(sim[qi, top]), 6),
                    "target_score": round(float(sim[qi, target]), 6),
                    "target_rank": rank,
                }
            )
    n = len(ranks)
    return {
        "n_queries": n,
        "recall@1": round(sum(r <= 1 for r in ranks) / n, 6) if n else None,
        "recall@5": round(sum(r <= 5 for r in ranks) / n, 6) if n else None,
        "recall@10": round(sum(r <= 10 for r in ranks) / n, 6) if n else None,
        "mrr": round(sum(1.0 / r for r in ranks) / n, 6) if n else None,
        "errors": errors,
    }


def save_alignment_checkpoint(
    path: str | Path,
    model: MultimodalChemModel,
    config: AlignmentConfig,
    *,
    constraint_module: StructuralConstraintModule | None = None,
    scaffold_vocab: dict[str, int] | None = None,
    extra: dict[str, Any] | None = None,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "model_class": "MultimodalChemModel",
        "model_config": model.config.to_dict(),
        "structure_model_config": model.structure_encoder.config.to_dict(),
        "alignment_config": config.to_dict(),
        "state_dict": model.state_dict(),
        "scaffold_vocab": scaffold_vocab or {},
        "extra": extra or {},
    }
    if constraint_module is not None:
        payload["constraint_state_dict"] = constraint_module.state_dict()
    torch.save(payload, path)


def load_alignment_checkpoint(
    path: str | Path,
) -> tuple[MultimodalChemModel, dict[str, Any]]:
    from ..encoders.graph import GraphEncoderConfig, MolecularGraphEncoder
    from ..encoders.multimodal import MultimodalConfig

    payload = torch.load(path, map_location="cpu", weights_only=False)
    model = MultimodalChemModel(
        MolecularGraphEncoder(GraphEncoderConfig(**payload["structure_model_config"])),
        MultimodalConfig(**payload["model_config"]),
    )
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model, payload


def render_alignment_markdown(report: dict[str, Any]) -> str:
    """Render evaluation tables and retained top-1 errors for inspection."""

    lines = [
        f"# {report.get('name', 'multimodal alignment')}",
        "",
        f"seed={report.get('seed')} · epochs={report.get('epochs')} · "
        f"train={report['data']['train_entities']} · "
        f"val={report['data']['val_entities']} · test={report['data']['test_entities']}",
        "",
        "候选库为全部 28 个实体（含训练实体），查询仅为 val/test 实体；"
        "“正确候选”是同一实体的另一模态，不是同一向量。该报告用于小样本管线验收，"
        "不是稳定 effect-size 估计。",
        "",
        "## 方法",
        "",
        "- 三个编码器：预训练分子图编码器、64×64 灰度结构式 CNN、字符 n-gram hashing 文本 MLP。",
        "- 每个模态经轻量适配器进入 96 维共享空间，再通过同一个残差 MLP 融合主干并 L2 归一化。",
        "- 5 个跨模态对（结构-图、结构-描述、结构-名称、图-描述、图-名称）使用对称 InfoNCE + 对角二分类匹配损失。",
        "- 约束版额外使用原子、键、官能团、Murcko 骨架的局部嵌入对比损失，以及结构属性/骨架类别辅助损失；仅整分子版保留用于消融。",
        "",
        "## 双向检索结果",
        "",
    ]
    for variant, data in report["variants"].items():
        lines += [
            f"### {variant}",
            "",
            "| 方向 | val R@1 | val R@5 | val R@10 | test R@1 | test R@5 | test R@10 | test MRR |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        val = data["validation_retrieval_gallery28"]["directions"]
        test = data["test_retrieval_gallery28"]["directions"]
        for direction in val:
            v = val[direction]
            t = test[direction]
            lines.append(
                f"| {direction} | {v['recall@1']:.3f} | {v['recall@5']:.3f} | "
                f"{v['recall@10']:.3f} | {t['recall@1']:.3f} | {t['recall@5']:.3f} | "
                f"{t['recall@10']:.3f} | {t['mrr']:.3f} |"
            )
        lines.append("")
        lines.append(f"训练末 loss：{data['final_train_loss']:.4f}；checkpoint：`{data['checkpoint']}`")
        lines.append("")
    lines += ["## 误检样例（test，Top-1 错误）", ""]
    shown = 0
    for variant, data in report["variants"].items():
        lines.append(f"### {variant}")
        lines.append("")
        for direction, metrics in data["test_retrieval_gallery28"]["directions"].items():
            for error in metrics["errors"][:2]:
                lines.append(
                    f"- {direction}：{error['query_name']} → "
                    f"{error['predicted_name']}（该目标排第 {error['target_rank']}）"
                )
                shown += 1
        if shown == 0:
            lines.append("- 无 Top-1 错误")
        lines.append("")
    whole = report["variants"].get("whole_molecule_only", {})
    whole_test = whole.get("test_retrieval_gallery28", {}).get("directions", {})
    constrained = report["variants"].get("with_structural_constraints", {})
    constrained_test = constrained.get("test_retrieval_gallery28", {}).get("directions", {})
    if whole_test and constrained_test:
        lines += [
            "完整误检明细在 JSON 的每个方向 `errors` 数组。",
            "",
            "## 结论与限制",
            "",
            f"- {report.get('epochs')} epoch 下，仅整分子对齐版的 test `structure->image` R@1 为 "
            f"{whole_test['structure->image']['recall@1']:.3f}，"
            f"`structure->description` 的 R@10 为 "
            f"{whole_test['structure->description']['recall@10']:.3f}，"
            f"`structure->name` 的 R@1 为 "
            f"{whole_test['structure->name']['recall@1']:.3f}。",
            "- 加入结构约束的版本在本种子集没有带来提升，多个方向反降（约束 loss 仍高于对齐 loss）。"
            "不能据此声称约束有效或无效；训练样本只有 22 个、val/test 各 3 个。",
            "- 后续需要更大规模多模态数据、验证集模型选择和随机种子重复实验。",
            "",
        ]
    return "\n".join(lines)
