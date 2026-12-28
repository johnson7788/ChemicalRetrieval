#!/usr/bin/env python3
"""Fetch real activity/PubMed/patent associations for 10k of the 100k entities."""

from __future__ import annotations

import argparse
import json
import re
import time
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

UA = {"User-Agent": "ChemRetrieval-FM/0.1 (research prototype)"}
PUGREST = "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/"
PUGVIEW = "https://pubchem.ncbi.nlm.nih.gov/rest/pug_view/data/compound/"


def _get(url: str, *, attempts: int = 3, timeout: int = 180) -> bytes:
    last = None
    for i in range(attempts):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=timeout) as response:
                return response.read()
        except Exception as exc:
            last = exc
            code = getattr(exc, "code", None)
            if code == 404:
                raise
            time.sleep(1.2 * (i + 1))
    raise RuntimeError(f"failed {url}: {last}")


def _summarize_assay_table(payload: dict, cids: list[str]) -> dict:
    cols = payload["Table"]["Columns"]["Column"]
    rows = payload["Table"].get("Row", [])
    idx = {c: i for i, c in enumerate(cols)}
    outcomes = defaultdict(Counter)
    active_samples = defaultdict(list)
    seen_active = defaultdict(set)
    pmids = defaultdict(set)
    counts = Counter()
    cid_i = idx.get("CID")
    outcome_i = idx.get("Activity Outcome")
    aid_i = idx.get("AID")
    name_i = idx.get("Assay Name")
    pmid_i = idx.get("PubMed ID")
    for row in rows:
        cells = row.get("Cell", [])
        if cid_i is None or cid_i >= len(cells):
            continue
        cid = str(cells[cid_i])
        counts[cid] += 1
        if outcome_i is not None and outcome_i < len(cells):
            outcome = str(cells[outcome_i])
            outcomes[cid][outcome] += 1
            if outcome.lower().startswith("active"):
                key = (
                    cells[aid_i] if aid_i is not None and aid_i < len(cells) else "",
                    cells[name_i] if name_i is not None and name_i < len(cells) else "",
                )
                if key not in seen_active[cid] and len(active_samples[cid]) < 3:
                    seen_active[cid].add(key)
                    active_samples[cid].append(
                        {"aid": key[0], "assay_name": key[1][:300]}
                    )
        if pmid_i is not None and pmid_i < len(cells):
            for p in re.findall(r"\d+", str(cells[pmid_i])):
                pmids[cid].add(p)
    out = {}
    for cid in cids:
        p = sorted(pmids.get(cid, set()), key=int)
        out[cid] = {
            "n_assay_rows": int(counts.get(cid, 0)),
            "outcome_counts": dict(outcomes.get(cid, {})),
            "active_assay_samples": active_samples.get(cid, []),
            "n_pmids_from_assay_rows": len(p),
            "pmid_samples": p[:5],
        }
    return out


def fetch_assay_batch(cids: list[str], cache: Path) -> dict:
    key = f"{cids[0]}_{cids[-1]}_{len(cids)}"
    path = cache / "assaysummary" / f"batch_{key}.json"
    if path.exists():
        return json.loads(path.read_text())
    url = PUGREST + ",".join(cids) + "/assaysummary/JSON"
    try:
        raw = _get(url)
    except Exception as exc:
        if getattr(exc, "code", None) == 404:
            summary = {
                cid: {
                    "n_assay_rows": 0,
                    "outcome_counts": {},
                    "active_assay_samples": [],
                    "n_pmids_from_assay_rows": 0,
                    "pmid_samples": [],
                }
                for cid in cids
            }
        else:
            raise
    else:
        try:
            # PubChem assaysummary can contain raw control characters inside
            # assay names; strict=False accepts those. Occasionally a very
            # large response is truncated by the server; split that batch.
            summary = _summarize_assay_table(json.loads(raw, strict=False), cids)
        except json.JSONDecodeError:
            if len(cids) <= 1:
                raise
            mid = len(cids) // 2
            summary = {}
            summary.update(fetch_assay_batch(cids[:mid], cache))
            summary.update(fetch_assay_batch(cids[mid:], cache))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, ensure_ascii=False))
    return summary


def fetch_patents(cid: str, cache: Path) -> dict:
    path = cache / "patents" / f"{cid}.json"
    if path.exists():
        return json.loads(path.read_text())
    url = PUGVIEW + cid + "/JSON?heading=Patents"
    try:
        data = json.loads(_get(url))
        text = json.dumps(data)
        ids = sorted(set(re.findall(r"patent/([A-Za-z0-9_-]+)", text)))
        summary = {
            "n_patent_ids_listed": len(ids),
            "patent_id_samples": ids[:5],
            "note": "PUG-View listed identifiers only; not full patent count.",
            "status": "ok",
        }
    except Exception as exc:
        if getattr(exc, "code", None) == 404:
            summary = {
                "n_patent_ids_listed": 0,
                "patent_id_samples": [],
                "note": "PUG-View heading unavailable (404).",
                "status": "not_found",
            }
        else:
            summary = {"error": f"{type(exc).__name__}: {exc}", "status": "error"}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, ensure_ascii=False))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=10_000)
    parser.add_argument("--batch-size", type=int, default=200)
    parser.add_argument("--assay-workers", type=int, default=4)
    parser.add_argument("--patent-workers", type=int, default=8)
    parser.add_argument("--cache", type=Path, default=Path(".knowledge_cache_scale"))
    parser.add_argument("--out", type=Path, default=Path("data/pubchem_100k/knowledge_10k_rich.json"))
    args = parser.parse_args()

    ents = []
    with Path("data/pubchem_100k/entities.jsonl").open() as fh:
        for line in fh:
            ents.append(json.loads(line))
            if len(ents) >= args.limit:
                break
    by_cid = {str(e["source_id"]): e for e in ents}
    cids = list(by_cid)
    print(f"selected {len(cids)} entities", flush=True)

    t0 = time.time()
    batches = [cids[i : i + args.batch_size] for i in range(0, len(cids), args.batch_size)]
    assay_summary = {}
    with ThreadPoolExecutor(max_workers=args.assay_workers) as pool:
        futs = {pool.submit(fetch_assay_batch, b, args.cache): b for b in batches}
        for i, fut in enumerate(as_completed(futs), 1):
            assay_summary.update(fut.result())
            print(f"assay batch {i}/{len(batches)} done {round(time.time()-t0,1)}s", flush=True)

    patents = {}
    with ThreadPoolExecutor(max_workers=args.patent_workers) as pool:
        futs = {pool.submit(fetch_patents, cid, args.cache): cid for cid in cids}
        for i, fut in enumerate(as_completed(futs), 1):
            cid = futs[fut]
            patents[cid] = fut.result()
            if i % 1000 == 0:
                print(f"patent {i}/{len(cids)} done {round(time.time()-t0,1)}s", flush=True)

    records = {}
    for cid in cids:
        e = by_cid[cid]
        a = assay_summary[cid]
        p = patents[cid]
        records[e["entity_id"]] = {
            "entity_id": e["entity_id"],
            "name": e.get("name"),
            "cid": cid,
            "properties": {
                "molecular_formula": e.get("molecular_formula"),
                "molecular_weight": e.get("molecular_weight"),
                "iupac_name": e.get("iupac_name"),
                **e.get("properties", {}),
            },
            "bioactivity": {
                "n_assay_rows": a["n_assay_rows"],
                "outcome_counts": a["outcome_counts"],
                "active_assay_samples": a["active_assay_samples"],
            },
            "literature": {
                "n_references": a["n_pmids_from_assay_rows"],
                "reference_samples": [
                    {"source": "PubMed", "source_id": pmid} for pmid in a["pmid_samples"]
                ],
                "source": "PubMed IDs listed in PubChem BioAssay summary",
            },
            "patents": p,
            "knowledge_level": "pubchem_bioassay_pugview_10k",
            "source": "PubChem PUG-REST assaysummary + PUG-View Patents",
        }
    payload = {
        "name": "chemretrieval-knowledge-100k-rich-10k-v1",
        "retrieved_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source": "PubChem PUG-REST assaysummary (activity+PubMed) + PUG-View Patents",
        "license_note": "PubChem public data; preserve per-record attribution; PUG-View references may include third-party sources.",
        "n_records": len(records),
        "records": records,
    }
    args.out.write_text(json.dumps(payload, ensure_ascii=False) + "\n", encoding="utf-8")
    stats = {
        "n_records": len(records),
        "n_with_assay_rows": sum(v["bioactivity"]["n_assay_rows"] > 0 for v in records.values()),
        "n_with_pmids": sum(v["literature"]["n_references"] > 0 for v in records.values()),
        "n_with_patent_ids": sum(v["patents"].get("n_patent_ids_listed", 0) > 0 for v in records.values()),
        "n_with_any_link": sum(
            v["bioactivity"]["n_assay_rows"] > 0
            or v["literature"]["n_references"] > 0
            or v["patents"].get("n_patent_ids_listed", 0) > 0
            for v in records.values()
        ),
    }
    print("STATS", json.dumps(stats))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
