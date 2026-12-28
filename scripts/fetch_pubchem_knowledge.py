#!/usr/bin/env python3
"""Fetch property/activity/literature/patent knowledge summaries for seed entities."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
import urllib.parse
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

from chemretrieval.dataset import Dataset

UA = {"User-Agent": "ChemRetrieval-FM/0.1 (research prototype)"}


def fetch_json(url: str, cache: Path, *, attempts: int = 3):
    cache.parent.mkdir(parents=True, exist_ok=True)
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    last = None
    for attempt in range(attempts):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=90) as response:
                raw = response.read()
            data = json.loads(raw)
            cache.write_bytes(raw)
            return data
        except Exception as exc:  # network retries
            last = exc
            time.sleep(1.0 + attempt)
    raise RuntimeError(f"failed {url}: {last}")


def _assaysummary(cid: str, cache: Path) -> dict:
    url = (
        "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/"
        f"{cid}/assaysummary/JSON"
    )
    try:
        data = fetch_json(url, cache / f"assaysummary_{cid}.json")
        columns = data["Table"]["Columns"]["Column"]
        rows = data["Table"].get("Row", [])
        index = {name: i for i, name in enumerate(columns)}
        outcome_i = index.get("Activity Outcome")
        aid_i = index.get("AID")
        name_i = index.get("Assay Name")
        outcomes = Counter()
        active_samples = []
        seen = set()
        for row in rows:
            cells = row.get("Cell", [])
            if outcome_i is not None and outcome_i < len(cells):
                outcomes[cells[outcome_i]] += 1
            if (
                outcome_i is not None
                and outcome_i < len(cells)
                and str(cells[outcome_i]).lower().startswith("active")
            ):
                key = (cells[aid_i] if aid_i is not None else "", cells[name_i] if name_i is not None else "")
                if key not in seen and len(active_samples) < 3:
                    seen.add(key)
                    active_samples.append(
                        {
                            "aid": key[0],
                            "assay_name": key[1][:300],
                        }
                    )
        return {
            "n_assay_rows": len(rows),
            "outcome_counts": dict(outcomes),
            "active_assay_samples": active_samples,
        }
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}


def _pug_view_section(cid: str, heading: str, cache: Path) -> dict:
    url = (
        "https://pubchem.ncbi.nlm.nih.gov/rest/pug_view/data/compound/"
        f"{cid}/JSON?heading={urllib.parse.quote(heading)}"
    )
    try:
        data = fetch_json(url, cache / f"pugview_{cid}_{heading.replace(' ', '_')}.json")
        record = data.get("Record", {})
        refs = record.get("Reference", [])
        ref_summaries = []
        for ref in refs[:5]:
            ref_summaries.append(
                {
                    "source": ref.get("SourceName"),
                    "source_id": ref.get("SourceID"),
                    "name": ref.get("Name"),
                    "url": ref.get("URL"),
                }
            )
        return {"n_references": len(refs), "reference_samples": ref_summaries, "raw": data}
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}


def build_one(entity, dataset_dir: Path, cache: Path) -> dict:
    cid = str(entity.source_id)
    activity = _assaysummary(cid, cache)
    literature_raw = _pug_view_section(cid, "Literature", cache)
    patents_raw = _pug_view_section(cid, "Patents", cache)
    patent_ids: set[str] = set()
    if "raw" in patents_raw:
        text = json.dumps(patents_raw.pop("raw"))
        patent_ids = set(re.findall(r"patent/([A-Za-z0-9_-]+)", text))
    literature_section = literature_raw.pop("raw", None)
    if literature_section is not None:
        lit_text = json.dumps(literature_section)
        # Also retain visible reference URLs (documents) from PUG-View.
        urls = re.findall(r"https?://[^\"\\ ]+", lit_text)
        literature_raw["reference_url_count"] = len(set(urls))
    return {
        "entity_id": entity.entity_id,
        "name": entity.name,
        "cid": cid,
        "properties": {
            "molecular_formula": entity.molecular_formula,
            "molecular_weight": entity.molecular_weight,
            "iupac_name": entity.iupac_name,
            **entity.properties,
        },
        "bioactivity": activity,
        "literature": literature_raw,
        "patents": {
            "n_patent_ids_listed": len(patent_ids),
            "patent_id_samples": sorted(patent_ids)[:5],
            "note": "PUG-View listed identifiers only; not full patent count.",
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/sample"))
    parser.add_argument("--out", type=Path, default=Path("data/sample/knowledge.json"))
    parser.add_argument("--cache", type=Path, default=Path(".knowledge_cache"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    ds = Dataset.load(args.data)
    records = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(build_one, e, args.data, args.cache): e for e in ds.entities
        }
        for fut in as_completed(futures):
            e = futures[fut]
            try:
                record = fut.result()
                records[e.entity_id] = record
                print(
                    f"{e.entity_id}: assays={record['bioactivity'].get('n_assay_rows')}, "
                    f"lit_refs={record['literature'].get('n_references')}, "
                    f"patents={record['patents']['n_patent_ids_listed']}"
                )
            except Exception as exc:
                print(f"FAILED {e.entity_id}: {exc}")
    payload = {
        "name": "chemretrieval-knowledge-seed-v1",
        "retrieved_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source": "PubChem PUG-REST assaysummary + PUG-View Literature/Patents",
        "license_note": "PubChem public data; preserve per-record attribution; PUG-View references may include third-party sources.",
        "n_records": len(records),
        "records": {k: records[k] for k in sorted(records)},
    }
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.out} ({len(records)} records)")


if __name__ == "__main__":
    main()
