#!/usr/bin/env python3
"""Download a PubChem SDF bulk shard using parallel HTTP range requests.

Raw data is cached under .data_cache/ (gitignored); the derived expansion
dataset is written by the next stage.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import time
import urllib.request
from pathlib import Path

URL = (
    "https://ftp.ncbi.nlm.nih.gov/pubchem/Compound/CURRENT-Full/SDF/"
    "Compound_000000001_000500000.sdf.gz"
)


def _fetch(start: int, end: int, url: str, dest: Path) -> int:
    for attempt in range(4):
        try:
            req = urllib.request.Request(
                url, headers={"Range": f"bytes={start}-{end - 1}"}
            )
            with urllib.request.urlopen(req, timeout=180) as resp:
                data = resp.read()
            if len(data) != end - start:
                raise IOError(f"short range {len(data)} != {end - start}")
            dest.write_bytes(data)
            return len(data)
        except Exception:
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"failed range {start}-{end - 1}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=URL)
    parser.add_argument("--out", type=Path, default=Path(".data_cache/pubchem/sdf_part0.sdf.gz"))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--chunks", type=int, default=24)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists():
        print(f"exists: {args.out} ({args.out.stat().st_size} bytes)")
        return
    req = urllib.request.Request(args.url, method="HEAD")
    with urllib.request.urlopen(req, timeout=60) as resp:
        total = int(resp.headers["Content-Length"])
    print(f"total {total} bytes; downloading with {args.workers} workers/{args.chunks} chunks")
    partdir = args.out.parent / (args.out.name + ".parts")
    partdir.mkdir(exist_ok=True)
    bounds = []
    for i in range(args.chunks):
        lo = total * i // args.chunks
        hi = total * (i + 1) // args.chunks
        part = partdir / f"{i:02d}"
        if part.exists() and part.stat().st_size == hi - lo:
            continue
        bounds.append((lo, hi, part))
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(_fetch, lo, hi, args.url, part) for lo, hi, part in bounds]
        for f in concurrent.futures.as_completed(futures):
            print("part done", f.result(), flush=True)
    with args.out.open("wb") as out:
        for i in range(args.chunks):
            out.write((partdir / f"{i:02d}").read_bytes())
    print("merged", args.out, args.out.stat().st_size)


if __name__ == "__main__":
    main()
