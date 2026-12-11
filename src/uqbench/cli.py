"""Command-line entry point: ``uqbench <command>``."""

import argparse
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="uqbench", description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="repository root (default: current directory)")
    commands = parser.add_subparsers(dest="command", required=True)

    fetch = commands.add_parser("fetch", help="retrieve raw data files and verify their checksums")
    fetch.add_argument("sources", nargs="*", help="source names (default: all)")

    clean = commands.add_parser("clean", help="clean raw datasets into data/processed")
    clean.add_argument("datasets", nargs="*", help="dataset names (default: all)")
    clean.add_argument(
        "--check",
        action="store_true",
        help="write nothing; recompute and compare with the summary report and data/processed",
    )

    split = commands.add_parser("split", help="partition cleaned datasets into cluster-disjoint subsets")
    split.add_argument("datasets", nargs="*", help="dataset names (default: all)")
    split.add_argument(
        "--check",
        action="store_true",
        help="write nothing; recompute and compare with the files in data/splits",
    )

    train = commands.add_parser("train", help="train the benchmark models with Chemprop and keep them")
    train.add_argument("datasets", nargs="*", help="dataset names (default: all partitioned datasets)")
    train.add_argument("--repeats", type=int, nargs="+", help="repeats to train (default: all)")
    train.add_argument("--gpus", default="0", help="comma-separated GPU numbers (default: 0)")
    train.add_argument("--per-gpu", type=int, default=1, help="jobs run at once on each GPU (default: 1)")
    train.add_argument("--dry-run", action="store_true", help="list the jobs that would run and stop")

    predict = commands.add_parser("predict", help="predict the held-back molecules with the trained models")
    predict.add_argument("datasets", nargs="*", help="dataset names (default: all partitioned datasets)")
    predict.add_argument("--repeats", type=int, nargs="+", help="repeats to predict (default: all)")
    predict.add_argument("--gpus", default="0", help="comma-separated GPU numbers (default: 0)")
    predict.add_argument("--per-gpu", type=int, default=1, help="repeats predicted at once on each GPU (default: 1)")
    predict.add_argument("--dry-run", action="store_true", help="list the repeats that would be predicted and stop")

    metrics = commands.add_parser("metrics", help="calibrate and evaluate the uncertainties on the held-back molecules")
    metrics.add_argument("datasets", nargs="*", help="dataset names (default: all partitioned datasets)")
    metrics.add_argument("--workers", type=int, default=8, help="processes to use (default: 8)")

    table = commands.add_parser("table", help="update the dataset table of the manuscript from the cleaned data")
    table.add_argument("manuscript", type=Path, help="LaTeX file that contains the table")
    table.add_argument("--write", action="store_true", help="modify the file (default: only show the changes)")

    check = commands.add_parser(
        "verify-chembl", help="check the ChEMBL extracts kept in the repository against ChEMBL itself"
    )
    check.add_argument(
        "--from-dump",
        action="store_true",
        help="use the archived database dump of the pinned release (several GB) instead of the web API",
    )

    args = parser.parse_args(argv)
    if args.command == "fetch":
        from .fetch import fetch_all

        fetch_all(args.root, args.sources)
    elif args.command == "clean":
        from .clean import clean_all

        sys.exit(0 if clean_all(args.root, args.datasets, args.check) else 1)
    elif args.command == "split":
        from .split import split_all

        sys.exit(0 if split_all(args.root, args.datasets, args.check) else 1)
    elif args.command == "train":
        from .train import train_all

        done = train_all(args.root, args.datasets, args.repeats, args.gpus.split(","), args.per_gpu, args.dry_run)
        sys.exit(0 if done else 1)
    elif args.command == "predict":
        from .predict import predict_all

        done = predict_all(args.root, args.datasets, args.repeats, args.gpus.split(","), args.per_gpu, args.dry_run)
        sys.exit(0 if done else 1)
    elif args.command == "metrics":
        from .metrics import metrics_all

        sys.exit(0 if metrics_all(args.root, args.datasets, args.workers) else 1)
    elif args.command == "table":
        from .table import update_manuscript

        update_manuscript(args.root, args.manuscript, args.write)
    elif args.command == "verify-chembl":
        sys.exit(verify_chembl(args.root, args.from_dump))


def verify_chembl(root: Path, from_dump: bool) -> int:
    """Check every ChEMBL extract. Return 0 if all match, 1 otherwise."""
    from .chembl import ReleaseMismatch, matches_chembl
    from .config import RAW_DIR, load_config, source_path

    status = 0
    for name, source in load_config(root)["sources"].items():
        if "chembl" not in source:
            continue
        release = source["chembl"]["release"]
        try:
            same = matches_chembl(source["chembl"], source_path(root, source), root / RAW_DIR, from_dump)
        except ReleaseMismatch as mismatch:
            print(f"{name}: not checked. {mismatch}. Use --from-dump to check against the {release} dump.")
            status = 1
            continue
        route = "database dump" if from_dump else "web API"
        print(f"{name}: {'matches' if same else 'DIFFERS FROM'} {release} ({route})")
        status = status if same else 1
    return status
