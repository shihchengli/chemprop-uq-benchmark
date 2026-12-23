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
        help="split scheme of config/splits.yaml, for the stages from `split` on, except `results` (default: cluster)",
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

    commands.add_parser("manifests", help="list the finished models and prediction files in data/reports")

    commands.add_parser(
        "migrate-predictions",
        help="divide prediction files of the previous layout (one per repeat) into one file per model, values unchanged",
    )

    results = commands.add_parser("results", help="pack, pull or verify the prediction files and the trained models")
    actions = results.add_subparsers(dest="action", required=True)
    pack = actions.add_parser("pack", help="write the bundles of the files that are here, after checking them")
    pack.add_argument("directory", type=Path, help="where the bundles are written")
    pull = actions.add_parser("pull", help="install the files of the bundles, each checked against the manifests")
    pull.add_argument("location", nargs="?", help="directory or web address of the bundles (default: config/results.yaml)")
    verify = actions.add_parser("verify", help="compare the files that are here with the manifests")
    for action in (pack, pull, verify):
        action.add_argument("--models", action="store_true", help="the trained models too (default: the predictions only)")

    predict = commands.add_parser("predict", help="predict the held-back molecules with the trained models")
    predict.add_argument("datasets", nargs="*", help="dataset names (default: all partitioned datasets)")
    predict.add_argument("--repeats", type=int, nargs="+", help="repeats to predict (default: all)")
    predict.add_argument("--gpus", default="0", help="comma-separated GPU numbers (default: 0)")
    predict.add_argument("--per-gpu", type=int, default=1, help="repeats predicted at once on each GPU (default: 1)")
    predict.add_argument("--dry-run", action="store_true", help="list the repeats that would be predicted and stop")
    predict.add_argument(
        "--part",
        choices=["validation", "discovery"],
        default="",
        help="predict other molecules instead: the validation molecules (to calibrate on them), or the discovery set of the dataset",
    )

    metrics = commands.add_parser("metrics", help="calibrate and evaluate the uncertainties on the held-back molecules")
    metrics.add_argument("datasets", nargs="*", help="dataset names (default: all partitioned datasets)")
    metrics.add_argument("--workers", type=int, default=8, help="processes to use (default: 8)")

    metrics_job = commands.add_parser("metrics-job", help="calibrate and evaluate one repeat of a dataset")
    metrics_job.add_argument("dataset")
    metrics_job.add_argument("repeat", type=int)

    commands.add_parser("metrics-tables", help="assemble the metric tables and summaries from the files of the repeats")
    scenario_figures = commands.add_parser("scenario-figures", help="draw the figures of the controlled experiments")
    scenario_figures.add_argument("names", nargs="*", help="figure names (default: all)")
    screening = commands.add_parser("screening-figures", help="draw the antibiotic screening figure (Figure 9), calibrated on the held-out set or the validation set")
    screening.add_argument("names", nargs="*", help="figure names: stokes, stokes-validation, stokes-unrelated (default: all)")
    commands.add_parser("scenario-metrics", help="measures of the controlled experiments by group of molecules (scheme `controlled`)")
    procedures = commands.add_parser(
        "calibration-procedures",
        help="compare calibrating on held-back molecules (exchangeable, shift) and on the validation molecules",
    )
    procedures.add_argument("datasets", nargs="*", help="dataset names (default: the 15 datasets of the benchmark)")
    procedures.add_argument("--workers", type=int, default=8, help="processes to use (default: 8)")
    commands.add_parser("calibration-procedures-figure", help="draw the figure of the comparison from the files that calibration-procedures wrote")

    figures = commands.add_parser("figures", help="draw the figures of the manuscript from the prediction files")
    figures.add_argument("names", nargs="*", help="figure names (default: all)")

    table = commands.add_parser("table", help="update the dataset table of the manuscript from the cleaned data")
    table.add_argument("manuscript", type=Path, help="LaTeX file that contains the table")
    table.add_argument("--write", action="store_true", help="modify the file (default: only show the changes)")

    scenario_tables = commands.add_parser("scenario-tables", help="update the systematic-noise tables of the manuscript from the measures of the controlled experiments")
    scenario_tables.add_argument("manuscript", type=Path, help="LaTeX file that contains the tables")
    scenario_tables.add_argument("--write", action="store_true", help="modify the file (default: only show the changes)")

    check = commands.add_parser(
        "verify-chembl", help="check the ChEMBL extracts kept in the repository against ChEMBL itself"
    )
    check.add_argument(
        "--from-dump",
        action="store_true",
        help="use the archived database dump of the pinned release (several GB) instead of the web API",
    )

    commands.add_parser(
        "verify-stokes", help="check the antibiotic data files kept in the repository against the supplementary tables of the paper"
    )
    commands.add_parser(
        "verify-hub", help="check the Broad molecules kept in the repository against the Drug Repurposing Hub file"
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
    elif args.command == "manifests":
        from . import predict, train

        print(f"{len(train.write_manifest(args.root, args.scheme))} models in {train.manifest_path(args.scheme)}")
        models = len(predict.write_manifest(args.root, args.scheme))
        print(f"{models} prediction files in {predict.manifest_path(args.scheme)}")
    elif args.command == "migrate-predictions":
        from .store import PredictionError, manifest_path, migrate

        try:
            count = migrate(args.root, args.scheme)
        except PredictionError as error:
            sys.exit(str(error))
        print(f"{args.scheme}: {count} repeats divided into files per model; see {manifest_path(args.scheme)}")
    elif args.command == "results":
        from . import results

        try:
            if args.action == "pack":
                complete = bool(results.pack(args.root, args.directory, args.models))
            elif args.action == "pull":
                complete = results.pull(args.root, args.location, args.models)
            else:
                complete = results.verify(args.root, args.models)
        except results.ResultsError as error:
            print(error)
            complete = False
        if not complete:
            sys.exit(1)
    elif args.command == "predict":
        from .predict import predict_all

        done = predict_all(
            args.root, args.datasets, args.repeats, args.gpus.split(","), args.per_gpu, args.dry_run, args.scheme, args.part
        )
        sys.exit(0 if done else 1)
    elif args.command == "metrics":
        from .metrics import metrics_all

        sys.exit(0 if metrics_all(args.root, args.datasets, args.workers, args.scheme) else 1)
    elif args.command == "metrics-job":
        from .metrics import metrics_job

        sys.exit(0 if metrics_job(args.root, args.dataset, args.repeat, args.scheme) else 1)
    elif args.command == "scenario-figures":
        from .controlled_figures import controlled_figures_all

        sys.exit(0 if controlled_figures_all(args.root, args.names) else 1)
    elif args.command == "screening-figures":
        from .screening import screening_figures_all

        sys.exit(0 if screening_figures_all(args.root, args.names, args.scheme) else 1)
    elif args.command == "scenario-metrics":
        from .scenario_metrics import scenario_metrics

        sys.exit(0 if scenario_metrics(args.root) else 1)
    elif args.command == "calibration-procedures-figure":
        from .procedures import differences_figure, procedures_figure

        for path in [*procedures_figure(args.root, args.scheme), *differences_figure(args.root, args.scheme)]:
            print(path)
    elif args.command == "calibration-procedures":
        from .procedures import calibration_procedures

        sys.exit(0 if calibration_procedures(args.root, args.datasets, args.workers, args.scheme) else 1)
    elif args.command == "metrics-tables":
        from .metrics import write_tables

        write_tables(args.root, args.scheme)
    elif args.command == "figures":
        from .figures import figures_all

        sys.exit(0 if figures_all(args.root, args.names, args.scheme) else 1)
    elif args.command == "table":
        from .table import update_manuscript

        update_manuscript(args.root, args.manuscript, args.write)
    elif args.command == "scenario-tables":
        from .scenario_tables import update_manuscript as update_noise_tables

        update_noise_tables(args.root, args.manuscript, args.write)
    elif args.command == "verify-chembl":
        sys.exit(verify_chembl(args.root, args.from_dump))
    elif args.command == "verify-stokes":
        from .supplement import verify_stokes

        sys.exit(verify_stokes(args.root))
    elif args.command == "verify-hub":
        from .hub import verify_hub

        sys.exit(verify_hub(args.root))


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
