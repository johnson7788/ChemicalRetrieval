#!/usr/bin/env python3
"""Build a 100k PubChem entity expansion from a bulk SDF shard."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from rdkit import Chem, RDLogger

from chemretrieval.dataset import Dataset
from chemretrieval.normalize import inchi_key, standardize_smiles
from chemretrieval.schema import ModalityRecord, MoleculeEntity

RDLogger.DisableLog("rdApp.*")


def _num(mol, name: str) -> float | None:
    try:
        return float(mol.GetProp(name))
    except Exception:
        return None


def _text(mol, name: str) -> str | None:
    try:
        value = mol.GetProp(name).strip()
        return value or None
    except Exception:
        return None


def _draw_chunk(task):
    from rdkit.Chem.Draw import rdMolDraw2D

    stem, smiles_list, image_size = task
    out_dir = Path(stem)
    out_dir.mkdir(parents=True, exist_ok=True)
    done = 0
    for cid, smiles in smiles_list:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            continue
        drawer = rdMolDraw2D.MolDraw2DCairo(image_size, image_size)
        drawer.DrawMolecule(mol)
        drawer.FinishDrawing()
        (out_dir / f"pubchem_CID{cid}.png").write_bytes(drawer.GetDrawingText())
        done += 1
    return done


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sdf", type=Path, default=Path(".data_cache/pubchem/sdf_part0.sdf.gz"))
    parser.add_argument("--out", type=Path, default=Path("data/pubchem_100k"))
    parser.add_argument("--limit", type=int, default=100_000)
    parser.add_argument("--no-images", action="store_true")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--image-size", type=int, default=300)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    started = time.time()
    source_sha = hashlib.sha256(args.sdf.read_bytes()).hexdigest()
    seen_inchikey: set[str] = set()
    seen_cid: set[str] = set()
    skipped: Counter[str] = Counter()
    entities: list[MoleculeEntity] = []
    modalities: list[ModalityRecord] = []
    image_jobs = []
    scanned = 0

    with gzip.open(args.sdf, "rb") as fh:
        supplier = Chem.ForwardSDMolSupplier(fh, sanitize=False)
        for mol in supplier:
            scanned += 1
            if len(entities) >= args.limit:
                break
            if mol is None:
                skipped["invalid_record"] += 1
                continue
            cid = _text(mol, "PUBCHEM_COMPOUND_CID")
            if not cid:
                skipped["missing_cid"] += 1
                continue
            if cid in seen_cid:
                skipped["duplicate_cid"] += 1
                continue
            component_count = _num(mol, "PUBCHEM_COMPONENT_COUNT")
            if component_count is not None and component_count != 1:
                skipped["multi_component"] += 1
                continue
            raw_smiles = _text(mol, "PUBCHEM_SMILES") or _text(
                mol, "PUBCHEM_CONNECTIVITY_SMILES"
            )
            if not raw_smiles:
                skipped["missing_smiles"] += 1
                continue
            try:
                canonical = standardize_smiles(raw_smiles)
            except Exception:
                skipped["invalid_smiles"] += 1
                continue
            ik = inchi_key(canonical)
            if ik in seen_inchikey:
                skipped["duplicate_inchikey"] += 1
                continue
            name = (
                _text(mol, "PUBCHEM_IUPAC_NAME")
                or _text(mol, "PUBCHEM_IUPAC_SYSTEMATIC_NAME")
                or _text(mol, "PUBCHEM_IUPAC_TRADITIONAL_NAME")
            )
            if not name:
                skipped["missing_name"] += 1
                continue

            seen_cid.add(cid)
            seen_inchikey.add(ik)
            eid = f"pubchem:CID{cid}"
            props = {}
            for src, dst in (
                ("PUBCHEM_XLOGP3_AA", "XLogP"),
                ("PUBCHEM_CACTVS_TPSA", "TPSA"),
                ("PUBCHEM_CACTVS_HBOND_DONOR", "HBondDonorCount"),
                ("PUBCHEM_CACTVS_HBOND_ACCEPTOR", "HBondAcceptorCount"),
                ("PUBCHEM_CACTVS_ROTATABLE_BOND", "RotatableBondCount"),
            ):
                v = _num(mol, src)
                if v is not None:
                    props[dst] = v
            entities.append(
                MoleculeEntity(
                    entity_id=eid,
                    canonical_smiles=canonical,
                    inchi_key=ik,
                    name=name,
                    iupac_name=name,
                    molecular_formula=_text(mol, "PUBCHEM_MOLECULAR_FORMULA"),
                    molecular_weight=_num(mol, "PUBCHEM_MOLECULAR_WEIGHT"),
                    properties=props,
                    source="PubChem",
                    source_id=cid,
                )
            )
            modalities.append(
                ModalityRecord(
                    entity_id=eid,
                    modality="structure",
                    value=canonical,
                    source="PubChem",
                    source_id=cid,
                    locator=f"https://pubchem.ncbi.nlm.nih.gov/compound/{cid}",
                )
            )
            modalities.append(
                ModalityRecord(
                    entity_id=eid,
                    modality="name",
                    value=name,
                    source="PubChem",
                    source_id=cid,
                )
            )
            if not args.no_images:
                image_rel = f"images/pubchem_CID{cid}.png"
                modalities.append(
                    ModalityRecord(
                        entity_id=eid,
                        modality="image",
                        value=image_rel,
                        source="RDKit 2D depiction from PubChem isomeric SMILES",
                        source_id=cid,
                        locator=f"https://pubchem.ncbi.nlm.nih.gov/compound/{cid}",
                    )
                )
                image_jobs.append((cid, canonical))
            if len(entities) % 20000 == 0:
                print(
                    f"accepted {len(entities)} / scanned {scanned} / "
                    f"{round(time.time() - started, 1)}s",
                    flush=True,
                )

    if len(entities) != args.limit:
        raise SystemExit(
            f"only accepted {len(entities)} entities after scanning {scanned}; "
            f"skipped={dict(skipped)}"
        )
    print(f"accepted {len(entities)} after scanning {scanned}")

    if not args.no_images:
        out_images = args.out / "images"
        out_images.mkdir(exist_ok=True)
        chunks = [image_jobs[i : i + 500] for i in range(0, len(image_jobs), 500)]
        tasks = [(str(out_images), chunk, args.image_size) for chunk in chunks]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            done = sum(pool.map(_draw_chunk, tasks))
        print(f"images drawn: {done}")

    dataset = Dataset(
        entities=entities,
        modalities=modalities,
        reactions=[],
        metadata={
            "name": "chemretrieval-pubchem-100k-v1",
            "description": "PubChem bulk SDF expansion for staged scaling; images are RDKit 2D depictions.",
            "retrieved_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "source_file": args.sdf.name,
            "source_sha256": source_sha,
            "source_url": (
                "https://ftp.ncbi.nlm.nih.gov/pubchem/Compound/CURRENT-Full/SDF/"
                "Compound_000000001_000500000.sdf.gz"
            ),
            "source_records_scanned": scanned,
            "accepted_limit": args.limit,
            "skipped": dict(skipped),
            "license_note": "PubChem data are NCBI/NLM public data; preserve per-record attribution.",
            "image_size": f"{args.image_size}x{args.image_size}",
        },
    )
    errors = dataset.validate()
    if errors:
        raise SystemExit("dataset validation failed: " + "; ".join(errors[:10]))
    dataset.save(args.out)
    coverage = dataset.coverage()
    (args.out / "coverage.json").write_text(
        json.dumps(coverage, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(coverage["modality_coverage"], ensure_ascii=False))
    print(f"wrote {args.out} in {round(time.time() - started, 1)}s")


if __name__ == "__main__":
    main()
