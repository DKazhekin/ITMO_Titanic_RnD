"""Render diagnostic figures from validation predictions and robustness summaries."""

from pathlib import Path

import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter
from sklearn.metrics import confusion_matrix

from src.hw3_robustness import RobustnessResults
from src.plots import save_figure, plt


POINT_COLOR = "#125D8C"
CONTROL_COLOR = "#404040"
LABEL_BACKGROUND = {"facecolor": "white", "edgecolor": "none", "pad": 1}


def _format_percent(value: float, decimals: int = 2) -> str:
    return f"{value:.{decimals}%}".replace(".", ",")


def _confusion_figure(predictions: pd.DataFrame) -> Figure:
    matrix = confusion_matrix(predictions["Survived"], predictions["prediction"], labels=[0, 1])
    figure, axis = plt.subplots(figsize=(6.2, 5.0), layout="constrained")
    largest = matrix.max()
    picture = axis.imshow(matrix, cmap="Blues", vmin=0, vmax=largest)
    for row, counts in enumerate(matrix):
        for column, count in enumerate(counts):
            axis.text(column, row, str(count), ha="center", va="center", fontsize=19,
                      color="white" if count > 0.65 * largest else "#182B3A")
    axis.set(
        xticks=[0, 1], xticklabels=["Погиб", "Выжил"],
        yticks=[0, 1], yticklabels=["Погиб", "Выжил"],
        xlabel="Предсказанный исход", ylabel="Фактический исход",
        title=f"Матрица ошибок на проверочных частях\nПассажиров: {len(predictions)}",
    )
    figure.colorbar(picture, ax=axis, shrink=0.82, label="Число пассажиров")
    return figure


def _robustness_axes(title: str, xlabel: str, control: float) -> tuple[Figure, Axes]:
    figure, axis = plt.subplots(figsize=(8.0, 4.8), layout="constrained")
    axis.axhline(control, linestyle="--", color=CONTROL_COLOR,
                 label=f"Контроль ({_format_percent(control)})")
    axis.set(title=title, xlabel=xlabel, ylabel="Сбалансированная точность")
    axis.yaxis.set_major_formatter(FuncFormatter(lambda value, _: _format_percent(value, 1)))
    axis.grid(axis="y", color="#D8DEE3")
    axis.set_axisbelow(True)
    axis.margins(x=0.13, y=0.28)
    return figure, axis


def _split_figure(split: pd.DataFrame, control: float) -> Figure:
    figure, axis = _robustness_axes(
        "Устойчивость к смене проверочных частей\nКаждая точка — среднее по пяти частям",
        "Начальное число генератора случайных чисел", control,
    )
    positions = range(len(split))
    values = split["balanced_accuracy_mean"]
    axis.plot(positions, values, "o", color=POINT_COLOR, zorder=3)
    for position, value in zip(positions, values):
        axis.annotate(_format_percent(value), (position, value), xytext=(0, 14),
                      textcoords="offset points", ha="center", bbox=LABEL_BACKGROUND)
    axis.set_xticks(positions, split["seed"].astype(str))
    axis.legend(loc="lower right")
    return figure


def _training_size_figure(training: pd.DataFrame, control: float) -> Figure:
    figure, axis = _robustness_axes(
        "Устойчивость к сокращению обучающей выборки\nОценка каждого отбора — среднее по пяти фиксированным частям",
        "Целевая доля обучающих пассажиров", control,
    )
    positions = range(len(training))
    means = training["balanced_accuracy_mean"]
    lower = (means - training["balanced_accuracy_min"]).clip(lower=0)
    upper = (training["balanced_accuracy_max"] - means).clip(lower=0)
    axis.errorbar(
        positions, means, yerr=[lower, upper], fmt="o", color=POINT_COLOR, capsize=5,
        label="Среднее, минимум и максимум", zorder=3,
    )
    for position, (mean, maximum) in enumerate(zip(means, training["balanced_accuracy_max"])):
        axis.annotate(_format_percent(mean), (position, maximum), xytext=(0, 9),
                      textcoords="offset points", ha="center", bbox=LABEL_BACKGROUND)
    labels = [f"{fraction:.0%}\n(контроль)" if fraction == 1.0 else f"{fraction:.0%}\n(отборов: {repeats})"
              for fraction, repeats in zip(training["training_fraction"], training["n_repeats"])]
    axis.set_xticks(positions, labels)
    axis.legend(loc="lower left")
    return figure


def write_figures(predictions: pd.DataFrame, robustness: RobustnessResults,
                  directory: Path) -> list[Path]:
    """Write the three validation figures directly to the output directory."""
    summary = robustness.summary
    split = summary.loc[summary["check"].eq("split") & summary["seed"].notna()].sort_values("seed")
    training = summary.loc[summary["check"].eq("training_size")].sort_values(
        "training_fraction", ascending=False,
    )
    control = training.loc[training["training_fraction"].eq(1.0), "balanced_accuracy_mean"].item()
    paths = [
        directory / "validation_confusion_matrix.png",
        directory / "split_robustness.png",
        directory / "training_size_robustness.png",
    ]
    save_figure(_confusion_figure(predictions), paths[0])
    save_figure(_split_figure(split, control), paths[1])
    save_figure(_training_size_figure(training, control), paths[2])
    return paths
