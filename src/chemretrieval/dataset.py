"""JSONL dataset container, coverage statistics and consistency checks."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path
from typing import Any, Iterable

from .schema import KNOWN_MODALITIES, ModalityRecord, MoleculeEntity, ReactionRecord

SCHEMA_VERSION = 1


@dataclass
class Dataset:
    entities: list[MoleculeEntity] = field(default_factory=list)
    modalities: list[ModalityRecord] = field(default_factory=list)
    reactions: list[ReactionRecord] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    # ------------------------------------------------------------------ I/O
    def save(self, directory: str | Path) -> Path:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        _write_jsonl(directory / "entities.jsonl", (e.to_dict() for e in self.entities))
        _write_jsonl(directory / "modalities.jsonl", (m.to_dict() for m in self.modalities))
        _write_jsonl(directory / "reactions.jsonl", (r.to_dict() for r in self.reactions))
        manifest = {
            "schema_version": SCHEMA_VERSION,
            "entity_count": len(self.entities),
            "modality_record_count": len(self.modalities),
            "reaction_count": len(self.reactions),
            "files": {
                "entities": "entities.jsonl",
                "modalities": "modalities.jsonl",
                "reactions": "reactions.jsonl",
            },
            "metadata": self.metadata,
        }
        (directory / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        return directory

    @classmethod
    def load(cls, directory: str | Path) -> "Dataset":
        directory = Path(directory)
        manifest_path = directory / "manifest.json"
        metadata: dict[str, Any] = {}
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest.get("schema_version") != SCHEMA_VERSION:
                raise ValueError(
                    f"unsupported schema_version {manifest.get('schema_version')!r}"
                )
            metadata = manifest.get("metadata", {})
        entities = [
            MoleculeEntity.from_dict(d)
            for d in _read_jsonl(directory / "entities.jsonl")
        ]
        modalities = [
            ModalityRecord.from_dict(d)
            for d in _read_jsonl(directory / "modalities.jsonl")
        ]
        reactions = [
            ReactionRecord.from_dict(d)
            for d in _read_jsonl(directory / "reactions.jsonl")
        ]
        return cls(
            entities=entities,
            modalities=modalities,
            reactions=reactions,
            metadata=metadata,
        )

    # -------------------------------------------------------- introspection
    def entity_by_id(self) -> dict[str, MoleculeEntity]:
        return {e.entity_id: e for e in self.entities}

    def modalities_for(self, entity_id: str) -> list[ModalityRecord]:
        return [m for m in self.modalities if m.entity_id == entity_id]

    def validate(self) -> list[str]:
        """Return a list of human-readable consistency errors (empty = valid)."""

        errors: list[str] = []
        ids = [e.entity_id for e in self.entities]
        if len(ids) != len(set(ids)):
            duplicates = sorted({i for i in ids if ids.count(i) > 1})
            errors.append(f"duplicate entity_id values: {duplicates[:10]}")
        id_set = set(ids)
        for e in self.entities:
            if not e.canonical_smiles or not e.inchi_key:
                errors.append(f"{e.entity_id}: missing canonical_smiles/inchi_key")
        seen: set[tuple[str, str, str, str | None]] = set()
        for m in self.modalities:
            if m.entity_id not in id_set:
                errors.append(f"modality references unknown entity {m.entity_id}")
            key = (m.entity_id, m.modality, m.value, m.locator)
            if key in seen:
                errors.append(
                    f"duplicate modality record for {m.entity_id} / {m.modality}"
                )
            seen.add(key)
        reaction_ids = [r.reaction_id for r in self.reactions]
        if len(reaction_ids) != len(set(reaction_ids)):
            errors.append("duplicate reaction_id values")
        return errors

    def coverage(self) -> dict[str, Any]:
        n = len(self.entities)
        per_modality: dict[str, dict[str, Any]] = {}
        all_modalities = sorted(set(KNOWN_MODALITIES) | {m.modality for m in self.modalities})
        for modality in all_modalities:
            records = [m for m in self.modalities if m.modality == modality]
            entity_ids = {m.entity_id for m in records}
            per_modality[modality] = {
                "records": len(records),
                "entities": len(entity_ids),
                "fraction": round(len(entity_ids) / n, 4) if n else 0.0,
            }
        by_entity: dict[str, set[str]] = {}
        for m in self.modalities:
            by_entity.setdefault(m.entity_id, set()).add(m.modality)
        pairs = {
            f"{a}+{b}": {
                "entities": sum(1 for mods in by_entity.values() if {a, b} <= mods),
                "fraction": round(
                    sum(1 for mods in by_entity.values() if {a, b} <= mods) / n, 4
                )
                if n
                else 0.0,
            }
            for a, b in combinations(sorted(per_modality), 2)
        }
        return {
            "entity_count": n,
            "modality_records": len(self.modalities),
            "reaction_count": len(self.reactions),
            "modality_coverage": per_modality,
            "modality_pair_coverage": pairs,
        }

    def split_entity_ids(self) -> list[str]:
        return sorted(e.entity_id for e in self.entities)

    def as_dict(self) -> dict[str, Any]:
        return {
            "entities": [e.to_dict() for e in self.entities],
            "modalities": [m.to_dict() for m in self.modalities],
            "reactions": [r.to_dict() for r in self.reactions],
            "metadata": self.metadata,
        }


def _write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON ({exc})") from exc
    return rows
