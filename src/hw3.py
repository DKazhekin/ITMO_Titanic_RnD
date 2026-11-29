"""Reproduce the original model's validation diagnostics and robustness checks."""

import argparse
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from src.data import DEFAULT_DATA_CONFIG, DEFAULT_DATA_DIR, PROJECT_ROOT, load_config, prepare_data
from src.experiment import digest, write_csv, write_json
from src.hw2 import DEFAULT_CONFIG as MODEL_CONFIG, source_hashes, versions
from src.hw3_errors import error_examples
from src.hw3_plots import write_figures
from src.hw3_robustness import read_robustness_settings, run_robustness
from src.hw3_slices import slice_metrics
from src.hw3_validation import reproduce_validation

DEFAULT_RUNS_DIR = PROJECT_ROOT / "artifacts/hw3/runs"
ROBUSTNESS_CONFIG = PROJECT_ROOT / "configs/hw3.yaml"
PROJECT_INPUTS = (
    DEFAULT_DATA_CONFIG,
    MODEL_CONFIG,
    ROBUSTNESS_CONFIG,
    PROJECT_ROOT / "pyproject.toml",
    PROJECT_ROOT / "uv.lock",
    PROJECT_ROOT / "scripts/run_hw3.sh",
    PROJECT_ROOT / "reports/hw1/run_summary.json",
    PROJECT_ROOT / "reports/hw2/experiments.csv",
)


def run(data_dir: Path = DEFAULT_DATA_DIR, runs_dir: Path = DEFAULT_RUNS_DIR) -> Path:
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex
    runs_dir = runs_dir.resolve()
    runs_dir.mkdir(parents=True, exist_ok=True)
    destination = runs_dir / run_id

    with TemporaryDirectory(prefix=".hw3-", dir=runs_dir) as temporary:
        directory = Path(temporary)
        prepare_data(DEFAULT_DATA_CONFIG, data_dir, directory / "data_summary.json")
        baseline = reproduce_validation(data_dir, DEFAULT_DATA_CONFIG, MODEL_CONFIG)
        settings = read_robustness_settings(ROBUSTNESS_CONFIG)
        robustness = run_robustness(baseline, settings)

        tables = {
            "validation_predictions.csv": baseline.predictions,
            "validation_fold_metrics.csv": baseline.fold_metrics,
            "validation_error_examples.csv": error_examples(baseline.predictions, baseline.development),
            "validation_slice_metrics.csv": slice_metrics(baseline.predictions, baseline.development),
            "robustness_metrics.csv": robustness.summary,
            "robustness_fold_metrics.csv": robustness.fold_metrics,
            "robustness_repeat_metrics.csv": robustness.repeat_metrics,
        }
        for name, frame in tables.items():
            write_csv(directory / name, frame)
        write_json(directory / "splits.json", baseline.splits)
        write_json(directory / "robustness_memberships.json", robustness.memberships)
        write_figures(baseline.predictions, robustness, directory / "figures")

        write_json(directory / "manifest.json", {
            "run_id": run_id,
            "config": {
                "data": load_config(DEFAULT_DATA_CONFIG),
                "model": baseline.model_config,
                "robustness": settings,
                "baseline": {"id": "baseline", "C": 1.0, "class_weight": None,
                             "threshold": 0.5, "threshold_comparison": "strict_greater"},
            },
            "validation_balanced_accuracy": baseline.balanced_accuracy,
            "versions": {**versions(), "scipy": version("scipy")},
            "data_sha256": {
                "train.csv": baseline.data_sha256,
                "test.csv": digest((data_dir / "test.csv").read_bytes()),
                "titanic.tgz": digest((data_dir / "titanic.tgz").read_bytes()),
            },
            "inputs_sha256": {
                path.relative_to(PROJECT_ROOT).as_posix(): digest(path.read_bytes())
                for path in PROJECT_INPUTS
            },
            "source_sha256": source_hashes(),
            "files": {
                path.relative_to(directory).as_posix(): digest(path.read_bytes())
                for path in sorted(directory.rglob("*")) if path.is_file()
            },
        })
        directory.rename(destination)

    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    print(f"Completed HW3 diagnostics: {run()}")


if __name__ == "__main__":
    main()
