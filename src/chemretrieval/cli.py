"""Command line entry point for stats, search and the prototype benchmark."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .benchmark import render_markdown, run_benchmark
from .dataset import Dataset
from .knowledge import KnowledgeStore
from .retrieval import ChemRetrievalEngine


def _dump(payload: object) -> None:
    print(json.dumps(payload, ensure_ascii=False, indent=2))


def _cmd_stats(args: argparse.Namespace) -> None:
    ds = Dataset.load(args.data)
    errors = ds.validate()
    if errors:
        raise SystemExit("dataset validation failed:\n" + "\n".join(errors))
    output = ds.coverage()
    if args.include_splits and (Path(args.data) / "splits.json").exists():
        splits = json.loads((Path(args.data) / "splits.json").read_text())
        output["splits"] = splits.get("summary", {})
        output["leakage"] = splits.get("checks", {})
    _dump(output)


def _cmd_search(args: argparse.Namespace) -> None:
    ds = Dataset.load(args.data)
    engine = ChemRetrievalEngine(ds)
    response = engine.search(
        args.query,
        mode=args.mode,
        top_k=args.top_k,
        query_kind=args.query_kind,
        use_chirality=args.use_chirality,
        include_vectors=not args.no_vectors,
    )
    _dump(response.to_dict())
    raise SystemExit(0 if response.ok else 2)


def _cmd_benchmark(args: argparse.Namespace) -> None:
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    report = run_benchmark(args.data, config, output_path=args.out)
    markdown = render_markdown(report)
    md_path = Path(args.md)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(markdown, encoding="utf-8")
    print(markdown)
    print(f"wrote {args.out} and {md_path}")


def _cmd_knowledge(args: argparse.Namespace) -> None:
    ds = Dataset.load(args.data)
    store = KnowledgeStore.load(args.knowledge)
    if args.entity_id:
        result = store.lookup_by_entity(args.entity_id)
    elif args.query:
        result = store.lookup_by_smiles(args.query, ChemRetrievalEngine(ds))
    else:
        raise SystemExit("provide either --query SMILES or --entity-id")
    _dump(result)
    raise SystemExit(0 if result.get("found") else 2)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="chemretrieval",
        description="ChemRetrieval-FM prototype CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_stats = sub.add_parser("stats", help="show dataset coverage statistics")
    p_stats.add_argument("--data", default="data/sample")
    p_stats.add_argument("--include-splits", action="store_true")
    p_stats.set_defaults(func=_cmd_stats)

    p_search = sub.add_parser("search", help="search the dataset")
    p_search.add_argument("--data", default="data/sample")
    p_search.add_argument("--query", required=True)
    p_search.add_argument(
        "--mode",
        choices=["exact", "substructure", "similarity"],
        default="exact",
    )
    p_search.add_argument("--top-k", type=int, default=5)
    p_search.add_argument("--query-kind", choices=["smarts", "smiles"], default="smarts")
    p_search.add_argument("--use-chirality", action="store_true")
    p_search.add_argument(
        "--no-vectors",
        action="store_true",
        help="omit the 2048-dimensional fingerprint vectors from output",
    )
    p_search.set_defaults(func=_cmd_search)

    p_bench = sub.add_parser("benchmark", help="run the fixed prototype benchmark")
    p_bench.add_argument("--data", default="data/sample")
    p_bench.add_argument("--config", default="benchmarks/prototype_v1.json")
    p_bench.add_argument("--out", default="reports/prototype_benchmark.json")
    p_bench.add_argument("--md", default="reports/prototype_benchmark.md")
    p_bench.set_defaults(func=_cmd_benchmark)

    p_knowledge = sub.add_parser(
        "knowledge", help="look up properties/activity/literature/patents from a molecule"
    )
    p_knowledge.add_argument("--data", default="data/sample")
    p_knowledge.add_argument("--knowledge", default="data/sample/knowledge.json")
    p_knowledge.add_argument("--query", help="SMILES query resolved by exact structure search")
    p_knowledge.add_argument("--entity-id")
    p_knowledge.set_defaults(func=_cmd_knowledge)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
