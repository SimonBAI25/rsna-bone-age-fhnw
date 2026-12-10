"""Analyze the frozen test predictions and render reproducible error figures."""

import argparse
import hashlib
import io
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from PIL import Image

from src.data.archive import archive_session, resolve_archive
from src.data.audit import open_bundle
from src.data.dataset import MODEL_NAMES
from src.data.paths import PROJECT_ROOT
from src.data.split import AGE_EDGES, AUDIT_PATH, load_split_ids, read_audit
from src.evaluation.metrics import regression_metrics
from src.evaluation.selection import SELECTION_PATH


RESULTS = PROJECT_ROOT / "docs/results"
MODEL_LABELS = {"median_baseline": "Trainingsmedian", "cnn": "CNN", "resnet18": "ResNet18"}
MODEL_COLORS = {"median_baseline": "#64748b", "cnn": "#08756c", "resnet18": "#9d4a24"}
AGE_GROUPS = tuple(f"{start}–<{end}" for start, end in zip(AGE_EDGES, AGE_EDGES[1:]))
CASE_LABELS = {"over": "Grösste Überschätzung", "under": "Grösste Unterschätzung", "typical": "Fall am Median des absoluten Fehlers"}


def load_predictions():
    predictions = pd.read_csv(RESULTS / "test_predictions.csv")
    report = json.loads((RESULTS / "test_metrics.json").read_text(encoding="utf-8"))
    if (
        report["split"] != "test"
        or report["selection_sha256"] != hashlib.sha256(SELECTION_PATH.read_bytes()).hexdigest()
        or predictions["id"].tolist() != load_split_ids()["test"]
        or predictions["male"].dtype != bool
    ):
        raise ValueError("The predictions differ from the frozen test split or model selection.")
    ages = predictions["boneage_months"]
    predictions["age_group"] = pd.cut(ages, AGE_EDGES, labels=AGE_GROUPS, right=False)
    if predictions["age_group"].isna().any():
        raise ValueError("A label is outside the pre-established age intervals.")
    run_ids = {}
    for name in MODEL_LABELS:
        logged = report["models"][name]
        actual = regression_metrics(ages, predictions[f"{name}_months"])
        if logged["n"] != len(predictions) or any(not math.isclose(value, logged[key]) for key, value in actual.items()):
            raise ValueError(f"Archived predictions do not reproduce the test metrics for {name}.")
        run_ids[name] = logged.get("run_id", "median_baseline")
        predictions[f"{name}_residual"] = predictions[f"{name}_months"] - ages
    return predictions, run_ids


def summarize_groups(predictions, run_ids):
    groups = [("overall", "alle", predictions)]
    for age_group, frame in predictions.groupby("age_group", observed=True):
        groups.append(("age", str(age_group), frame))
    for male, frame in predictions.groupby("male"):
        groups.append(("male", str(male), frame))
    for (age_group, male), frame in predictions.groupby(["age_group", "male"], observed=True):
        groups.append(("age_by_male", f"{age_group} / {male}", frame))

    rows = []
    for group_type, label, frame in groups:
        for model, run_id in run_ids.items():
            rows.append({
                "group_type": group_type,
                "group": label,
                "model": model,
                "run_id": run_id,
                "n": len(frame),
                **regression_metrics(frame["boneage_months"], frame[f"{model}_months"]),
                "mean_residual_months": frame[f"{model}_residual"].mean(),
            })
    return pd.DataFrame(rows)


def select_examples(predictions, run_ids):
    examples = []
    for name in MODEL_NAMES:
        residual = f"{name}_residual"
        high = predictions.sort_values([residual, "id"], ascending=[False, True]).iloc[0]
        low = predictions.sort_values([residual, "id"]).iloc[0]
        by_absolute_error = predictions.assign(absolute_error=predictions[residual].abs())
        typical = by_absolute_error.sort_values(["absolute_error", "id"]).iloc[(len(predictions) - 1) // 2]
        for label, row in zip(CASE_LABELS, (high, low, typical), strict=True):
            examples.append({
                "model": name, "run_id": run_ids[name], "case": label, "id": int(row["id"]),
                "boneage_months": int(row["boneage_months"]), "prediction_months": float(row[f"{name}_months"]),
                "residual_months": float(row[residual]),
            })
    return pd.DataFrame(examples)


def plot_residuals(predictions, destination):
    figure = Figure(figsize=(11, 6.1), layout="constrained")
    axes = figure.subplots(2, 3, sharex="row", sharey="row")
    limit = 10 * math.ceil(max(predictions[f"{name}_residual"].abs().max() for name in MODEL_LABELS) / 10)
    bins = np.arange(-limit, limit + 10, 10)
    for column, name in enumerate(MODEL_LABELS):
        residuals = predictions[f"{name}_residual"]
        scatter, histogram = axes[:, column]
        color = MODEL_COLORS[name]
        scatter.scatter(predictions["boneage_months"], residuals, s=7, alpha=0.24, color=color, linewidths=0)
        scatter.axhline(0, color="#273248", linewidth=0.8, linestyle="--")
        scatter.set(title=MODEL_LABELS[name], xlabel="Knochenalter laut Label (Monate)", ylim=(-limit, limit))
        histogram.hist(residuals, bins=bins, weights=np.full(len(residuals), 100 / len(residuals)), color=color)
        histogram.axvline(0, color="#273248", linewidth=0.8, linestyle="--")
        histogram.set(xlabel="Residuum (Monate)", xlim=(-limit, limit))
    axes[0, 0].set_ylabel("Residuum (Monate)")
    axes[1, 0].set_ylabel("Anteil der Fälle (%)")
    figure.savefig(destination, dpi=155)


def plot_group_mae(summary, destination):
    figure = Figure(figsize=(10.8, 4.3), layout="constrained")
    axes = figure.subplots(1, 2, sharey=True, width_ratios=(3, 1))
    for axis, group_type, title, xlabel in zip(
        axes, ("age", "male"), ("Knochenalter", "CSV-Variable male"),
        ("Altersband (Monate)", "Erfasster Wert"), strict=True,
    ):
        for name, label in MODEL_LABELS.items():
            rows = summary[(summary["group_type"] == group_type) & (summary["model"] == name)]
            axis.plot(range(len(rows)), rows["mae_months"], marker="o", label=label, color=MODEL_COLORS[name])
        axis.set_xticks(range(len(rows)), [f"{row.group}\nn={row.n}" for row in rows.itertuples()])
        axis.set(title=title, xlabel=xlabel, ylim=(0, None))
        axis.grid(axis="y", alpha=0.2)
    axes[0].set_ylabel("MAE (Monate)")
    axes[0].legend(frameon=False, loc="upper right")
    figure.savefig(destination, dpi=155)


def plot_examples(examples, destination, archive_path):
    if archive_path is None:
        with archive_session() as session:
            archive_path = resolve_archive(session)
    records = {row["id"]: row for row in read_audit(AUDIT_PATH)}
    figure = Figure(figsize=(10.5, 8.6), layout="constrained")
    axes = figure.subplots(len(MODEL_NAMES), len(CASE_LABELS))
    with open_bundle(archive_path, 2 * 1024**2) as archive:
        for axis, row in zip(axes.flat, examples.itertuples(), strict=True):
            record = records[row.id]
            contents = archive.read(record["path"])
            if hashlib.sha256(contents).hexdigest() != record["sha256"]:
                raise ValueError(f"Test PNG {row.id} differs from the audit.")
            with Image.open(io.BytesIO(contents), formats=["PNG"]) as image:
                preview = image.convert("L")
                preview.thumbnail((650, 650))
                axis.imshow(preview, cmap="gray", vmin=0, vmax=255)
            axis.set_title(f"{MODEL_LABELS[row.model]} · {CASE_LABELS[row.case]}", fontsize=8.3)
            axis.set_xlabel(
                f"ID {row.id} · Label {row.boneage_months} · Prognose {row.prediction_months:.1f}\n"
                f"Residuum {row.residual_months:+.1f} Monate", fontsize=8.5,
            )
            axis.set(xticks=[], yticks=[])
    figure.savefig(destination, dpi=175)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "artifacts/error_analysis")
    parser.add_argument("--examples", action="store_true", help="Also render audited X-ray examples locally")
    parser.add_argument("--archive", type=Path, help="Optional local Kaggle ZIP for the X-ray examples")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    predictions, run_ids = load_predictions()
    summary = summarize_groups(predictions, run_ids)
    examples = select_examples(predictions, run_ids)
    summary.to_csv(args.output_dir / "subgroup_metrics.csv", index=False)
    examples.to_csv(args.output_dir / "residual_examples.csv", index=False)
    plot_residuals(predictions, args.output_dir / "test_residuals.png")
    plot_group_mae(summary, args.output_dir / "test_group_mae.png")
    if args.examples:
        plot_examples(examples, args.output_dir / "residual_examples.png", args.archive)
    print(f"Analyzed {len(predictions)} test cases. Results: {args.output_dir}")


if __name__ == "__main__":
    main()
