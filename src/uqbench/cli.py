"""Command-line entry point: ``uqbench <command>``."""

import argparse
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="uqbench", description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="repository root (default: current directory)")
    parser.add_argument(
        "--scheme",
        default="cluster",
        help="split scheme of config/splits.yaml, for the stages from `split` on (default: cluster)",
    )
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

    clean.add_argument(
        "--no-summary",
        action="store_true",
        help="record the datasets' own report rows only; 'uqbench summary' assembles the summary reports",
    )

    split = commands.add_parser("split", help="partition cleaned datasets into subsets, by the chosen scheme")
    split.add_argument("datasets", nargs="*", help="dataset names (default: all)")
    split.add_argument(
        "--check",
        action="store_true",
        help="write nothing; recompute and compare with the files in data/splits/<scheme>",
    )
    split.add_argument(
        "--no-summary",
        action="store_true",
        help="record the datasets' own report rows only; 'uqbench summary' assembles the summary reports",
    )

    commands.add_parser("summary", help="assemble the summary reports from the per-dataset report files (all schemes)")

    train = commands.add_parser("train", help="train the benchmark models with Chemprop and keep them")
    train.add_argument("datasets", nargs="*", help="dataset names (default: all partitioned datasets)")
    train.add_argument("--repeats", type=int, nargs="+", help="repeats to train (default: all)")
    train.add_argument("--gpus", default="0", help="comma-separated GPU numbers (default: 0)")
    train.add_argument("--per-gpu", type=int, default=1, help="jobs run at once on each GPU (default: 1)")
    train.add_argument("--dry-run", action="store_true", help="list the jobs that would run and stop")

    fold = commands.add_parser("fold", help="write the training and validation molecules of one repeat of a dataset")
    fold.add_argument("dataset")
    fold.add_argument("repeat", type=int)

    train_job = commands.add_parser("train-job", help="train one model on a free GPU slot (config/machine.yaml)")
    train_job.add_argument("dataset")
    train_job.add_argument("repeat", type=int)
    train_job.add_argument("model", help="model name, e.g. ensemble_3, mve, quantile_0.1")

    predict_job = commands.add_parser("predict-job", help="predict one repeat of a dataset on a free GPU slot")
    predict_job.add_argument("dataset")
    predict_job.add_argument("repeat", type=int)

    commands.add_parser("manifests", help="list the finished models and prediction files in data/reports")

    predict = commands.add_parser("predict", help="predict the held-back molecules with the trained models")
    predict.add_argument("datasets", nargs="*", help="dataset names (default: all partitioned datasets)")
    predict.add_argument("--repeats", type=int, nargs="+", help="repeats to predict (default: all)")
    predict.add_argument("--gpus", default="0", help="comma-separated GPU numbers (default: 0)")
    predict.add_argument("--per-gpu", type=int, default=1, help="repeats predicted at once on each GPU (default: 1)")
    predict.add_argument("--dry-run", action="store_true", help="list the repeats that would be predicted and stop")

    metrics = commands.add_parser("metrics", help="calibrate and evaluate the uncertainties on the held-back molecules")
    metrics.add_argument("datasets", nargs="*", help="dataset names (default: all partitioned datasets)")
    metrics.add_argument("--workers", type=int, default=8, help="processes to use (default: 8)")

    metrics_job = commands.add_parser("metrics-job", help="calibrate and evaluate one repeat of a dataset")
    metrics_job.add_argument("dataset")
    metrics_job.add_argument("repeat", type=int)

    commands.add_parser("metrics-tables", help="assemble the metric tables and summaries from the files of the repeats")

    figures = commands.add_parser("figures", help="draw the figures of the manuscript from the prediction files")
    figures.add_argument("names", nargs="*", help="figure names (default: all)")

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

        sys.exit(0 if clean_all(args.root, args.datasets, args.check, not args.no_summary) else 1)
    elif args.command == "split":
        from .split import split_all

        sys.exit(0 if split_all(args.root, args.datasets, args.check, not args.no_summary, args.scheme) else 1)
    elif args.command == "summary":
        from .reports import write_summaries

        write_summaries(args.root)
    elif args.command == "train":
        from .train import train_all

        done = train_all(
            args.root, args.datasets, args.repeats, args.gpus.split(","), args.per_gpu, args.dry_run, args.scheme
        )
        sys.exit(0 if done else 1)
    elif args.command == "fold":
        from .train import write_fold

        print(write_fold(args.root, args.dataset, args.repeat, args.scheme).relative_to(args.root))
    elif args.command == "train-job":
        from .train import train_job

        sys.exit(0 if train_job(args.root, args.dataset, args.repeat, args.model, args.scheme) else 1)
    elif args.command == "predict-job":
        from .predict import predict_job

        sys.exit(0 if predict_job(args.root, args.dataset, args.repeat, args.scheme) else 1)
    elif args.command == "manifests":
        from . import predict, train

        print(f"{len(train.write_manifest(args.root, args.scheme))} models in {train.manifest_path(args.scheme)}")
        models = len(predict.write_manifest(args.root, args.scheme))
        print(f"{models} prediction files in {predict.manifest_path(args.scheme)}")
    elif args.command == "predict":
        from .predict import predict_all

        done = predict_all(
            args.root, args.datasets, args.repeats, args.gpus.split(","), args.per_gpu, args.dry_run, args.scheme
        )
        sys.exit(0 if done else 1)
    elif args.command == "metrics":
        from .metrics import metrics_all

        sys.exit(0 if metrics_all(args.root, args.datasets, args.workers, args.scheme) else 1)
    elif args.command == "metrics-job":
        from .metrics import metrics_job

        sys.exit(0 if metrics_job(args.root, args.dataset, args.repeat, args.scheme) else 1)
    elif args.command == "metrics-tables":
        from .metrics import write_tables

        write_tables(args.root, args.scheme)
    elif args.command == "figures":
        from .figures import figures_all

        sys.exit(0 if figures_all(args.root, args.names, args.scheme) else 1)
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
