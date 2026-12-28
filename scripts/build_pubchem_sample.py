#!/usr/bin/env python3
"""Build a small reproducible PubChem seed dataset for ChemRetrieval-FM.

Only the Python standard library plus the project package is required. The
dataset is intentionally small: it exercises the data contract and coverage
checks; it is not a full PubChem download.
"""

from __future__ import annotations

import argparse
import json
import re
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from chemretrieval.dataset import Dataset
from chemretrieval.normalize import (
    InvalidStructureError,
    inchi_key,
    molecule_properties,
    standardize_smiles,
)
from chemretrieval.schema import ModalityRecord, MoleculeEntity

PROPERTY_FIELDS = (
    "Title,MolecularFormula,CanonicalSMILES,IsomericSMILES,InChIKey,"
    "IUPACName,XLogP,TPSA,MolecularWeight,HBondDonorCount,"
    "HBondAcceptorCount,RotatableBondCount"
)
PUGREST = "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound"
PUGREST_DESCRIPTION = (
    "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/{cid}/description/JSON"
)


def _get_json(url: str, attempts: int = 3) -> dict:
    last_error: Exception | None = None
    for attempt in range(attempts):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "ChemRetrieval-FM/0.1"})
            with urllib.request.urlopen(req, timeout=30) as response:
                return json.loads(response.read().decode("utf-8"))
        except Exception as exc:  # network hiccups: retry with back-off
            last_error = exc
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"GET failed after {attempts} attempts: {url}") from last_error


def _download(url: str, destination: Path, attempts: int = 3) -> bool:
    for attempt in range(attempts):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "ChemRetrieval-FM/0.1"})
            with urllib.request.urlopen(req, timeout=45) as response:
                data = response.read()
            if not data.startswith(b"\x89PNG"):
                raise ValueError("response is not a PNG")
            destination.write_bytes(data)
            return True
        except Exception:
            time.sleep(1.5 * (attempt + 1))
    return False


def _find_descriptions(payload: dict) -> list[dict]:
    out: list[dict] = []
    info = payload.get("InformationList", {}).get("Information", [])
    for entry in info:
        desc = entry.get("Description")
        source = entry.get("DescriptionSourceName", "")
        if isinstance(desc, str) and desc.strip():
            out.append(
                {
                    "text": desc.strip(),
                    "source": source,
                    "url": entry.get("DescriptionURL"),
                }
            )
    return out


def build(names: list[str], out_dir: Path, *, download_images: bool = True) -> Dataset:
    out_dir.mkdir(parents=True, exist_ok=True)
    image_dir = out_dir / "images"
    image_dir.mkdir(exist_ok=True)
    entities: list[MoleculeEntity] = []
    modalities: list[ModalityRecord] = []
    failures: list[dict] = []
    retrieved_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    for index, name in enumerate(names, 1):
        quoted = urllib.parse.quote(name, safe="")
        url = f"{PUGREST}/name/{quoted}/property/{PROPERTY_FIELDS}/JSON"
        try:
            payload = _get_json(url)
            props = payload["PropertyTable"]["Properties"][0]
        except Exception as exc:
            print(f"[{index}/{len(names)}] FAILED {name!r}: {exc}")
            failures.append({"name": name, "error": str(exc)})
            continue

        cid = int(props["CID"])
        raw_isomeric = props.get("SMILES") or props.get("CanonicalSMILES") or ""
        try:
            canonical = standardize_smiles(raw_isomeric)
            properties = molecule_properties(canonical)
        except InvalidStructureError as exc:
            print(f"[{index}/{len(names)}] INVALID {name!r}: {exc}")
            failures.append({"name": name, "cid": cid, "error": str(exc)})
            continue

        entity_id = f"pubchem:CID{cid}"
        props_clean: dict = {}
        for key in (
            "XLogP",
            "TPSA",
            "HBondDonorCount",
            "HBondAcceptorCount",
            "RotatableBondCount",
        ):
            if key in props and props[key] is not None:
                props_clean[key] = props[key]
        entity = MoleculeEntity(
            entity_id=entity_id,
            canonical_smiles=canonical,
            inchi_key=inchi_key(canonical),
            name=props.get("Title") or name,
            iupac_name=props.get("IUPACName"),
            molecular_formula=props.get("MolecularFormula") or properties["molecular_formula"],
            molecular_weight=float(props.get("MolecularWeight") or properties["molecular_weight"]),
            properties=props_clean,
            source="PubChem",
            source_id=str(cid),
        )
        entities.append(entity)

        modalities.append(
            ModalityRecord(
                entity_id=entity_id,
                modality="structure",
                value=canonical,
                source="PubChem",
                source_id=str(cid),
                locator=f"https://pubchem.ncbi.nlm.nih.gov/compound/{cid}",
            )
        )
        if entity.name:
            modalities.append(
                ModalityRecord(
                    entity_id=entity_id,
                    modality="name",
                    value=entity.name,
                    source="PubChem",
                    source_id=str(cid),
                )
            )
        if entity.iupac_name:
            modalities.append(
                ModalityRecord(
                    entity_id=entity_id,
                    modality="name",
                    value=entity.iupac_name,
                    source="PubChem",
                    source_id=str(cid),
                )
            )

        try:
            desc_payload = _get_json(PUGREST_DESCRIPTION.format(cid=cid))
            descriptions = _find_descriptions(desc_payload)
            # Prefer an ontology-style definition over regulatory warnings.
            chosen = next(
                (
                    d
                    for d in descriptions
                    if "chebi" in d["source"].lower() and len(d["text"]) >= 40
                ),
                None,
            )
            if chosen is None:
                chosen = next((d for d in descriptions if len(d["text"]) >= 40), None)
            if chosen is not None:
                modalities.append(
                    ModalityRecord(
                        entity_id=entity_id,
                        modality="description",
                        value=chosen["text"],
                        source=chosen["source"] or "PubChem PUG-View",
                        source_id=str(cid),
                        locator=chosen.get("url"),
                    )
                )
        except Exception as exc:
            print(f"  description failed for {name!r}: {exc}")

        if download_images:
            image_url = f"{PUGREST}/cid/{cid}/PNG?image_size=300x300"
            image_path = image_dir / f"pubchem_CID{cid}.png"
            if _download(image_url, image_path):
                modalities.append(
                    ModalityRecord(
                        entity_id=entity_id,
                        modality="image",
                        value=f"images/{image_path.name}",
                        source="PubChem",
                        source_id=str(cid),
                        locator=image_url,
                    )
                )
            else:
                print(f"  image failed for {name!r}")
        print(f"[{index}/{len(names)}] {name!r} -> {entity_id} {entity.canonical_smiles[:60]}")
        time.sleep(0.25)  # remain polite to the public API

    dataset = Dataset(
        entities=entities,
        modalities=modalities,
        reactions=[],
        metadata={
            "name": "chemretrieval-pubchem-seed",
            "description": "Small curated PubChem seed; not a full database snapshot.",
            "retrieved_at": retrieved_at,
            "query_names": names,
            "failures": failures,
            "sources": ["PubChem PUG-REST", "PubChem PUG-View"],
            "license_note": "PubChem data are NCBI/NLM public data; preserve per-record attribution.",
            "image_size": "300x300",
        },
    )
    errors = dataset.validate()
    if errors:
        raise SystemExit("dataset validation failed:\n" + "\n".join(errors))
    dataset.save(out_dir)
    (out_dir / "coverage.json").write_text(
        json.dumps(dataset.coverage(), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(dataset.coverage(), ensure_ascii=False, indent=2))
    return dataset


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--names", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("data/sample"))
    parser.add_argument("--no-images", action="store_true")
    args = parser.parse_args()
    names = [
        line.strip()
        for line in args.names.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    build(names, args.out, download_images=not args.no_images)


if __name__ == "__main__":
    main()
