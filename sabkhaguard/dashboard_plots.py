"""Render the expanded experiment's training and holdout figures for the dashboard."""

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure


TRAIN = "#a0d5bc"
HOLDOUT = "#22664e"
MUTED = "#53675d"
GRID = "#e2ebe4"
MODELS = {"rf": "Random Forest", "unet": "U-Net"}


def season_labels(report):
    windows = report.get("training_windows", {"single_season": report["imagery"][-1:],
                                              "pooled_seasons": report["imagery"]})
    labels = {}
    for regime, seasons in windows.items():
        first, last = (seasons[index]["start"][:4] for index in (0, -1))
        labels[regime] = f"{last} only" if len(seasons) == 1 else f"{first}–{last}"
    return labels


def figure(width=6.3, height=3.2):
    chart = Figure(figsize=(width, height), layout="constrained")
    FigureCanvasAgg(chart)
    return chart


def style_axis(axis, grid="y"):
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.spines["bottom"].set_color(GRID)
    axis.tick_params(length=0, colors=MUTED, labelsize=9)
    axis.grid(axis=grid, color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)


def performance(report):
    chart = figure()
    axes = chart.subplots(1, 2, sharey=True)
    labels = season_labels(report)
    x = np.arange(len(labels))
    for axis, (key, name) in zip(axes, MODELS.items()):
        for offset, field, label, color in ((-0.17, "train_metrics", "Training", TRAIN),
                                            (0.17, "metrics", "Holdout", HOLDOUT)):
            values = [report[regime][key][field]["macro_f1"] for regime in labels]
            bars = axis.bar(x + offset, values, width=0.32, label=label, color=color)
            axis.bar_label(bars, fmt="%.3f", fontsize=8, padding=3, color=MUTED)
        style_axis(axis)
        axis.set_title(name, fontsize=11, color="#182923")
        axis.set_ylim(0, 1.13)
        axis.set_yticks(np.linspace(0, 1, 6))
        axis.set_xticks(x, list(labels.values()), fontsize=8)
    axes[0].set_ylabel("Macro F1", color=MUTED)
    chart.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncols=2,
                 frameon=False, fontsize=9)
    return chart


def confusion(report):
    chart = figure(height=3.05)
    colors = LinearSegmentedColormap.from_list("salinity", ["#edf4ef", HOLDOUT])
    for axis, (key, name) in zip(chart.subplots(1, 2), MODELS.items()):
        matrix = np.array(report["models"][key]["metrics"]["confusion_matrix"])
        rate = matrix / matrix.sum(axis=1, keepdims=True)
        axis.imshow(rate, cmap=colors, vmin=0, vmax=1)
        for row, col in np.ndindex(matrix.shape):
            axis.text(col, row, f"{matrix[row, col]}\n{rate[row, col]:.0%}", ha="center", va="center",
                      fontsize=10, color="white" if rate[row, col] > 0.78 else "#1d3c30")
        axis.set_title(name, fontsize=11, color="#182923")
        axis.set_xticks([0, 1], ["Low", "High"])
        axis.set_yticks([0, 1], ["Low", "High"])
        axis.set(xlabel="Predicted class", ylabel="EAD class")
        axis.tick_params(length=0, colors=MUTED, labelsize=9)
        for spine in axis.spines.values():
            spine.set_visible(False)
    return chart


def training_loss(report):
    chart = figure()
    axis = chart.add_subplot()
    labels = season_labels(report)
    colors = {"single_season": "#687e73", "benchmark_seasons": "#b26728", "pooled_seasons": HOLDOUT}
    for regime, label in labels.items():
        loss = report[regime]["unet"]["training"]["mean_batch_loss_by_epoch"]
        axis.plot(np.arange(1, len(loss) + 1), loss, marker="o", markersize=3, color=colors[regime], label=label)
    style_axis(axis)
    axis.set(xlabel="Epoch", ylabel="Mean training batch loss")
    axis.legend(frameon=False, fontsize=9)
    return chart


def label_support(report):
    chart = figure()
    axis = chart.add_subplot()
    x = np.arange(2)
    for offset, partition, caption, color in ((-0.18, "train", "Training", TRAIN),
                                              (0.18, "holdout", "Holdout", HOLDOUT)):
        counts = [report["pixel_counts"][partition][name] for name in ("low", "high")]
        polygons = [report["polygon_counts_by_class"][partition][name] for name in ("low", "high")]
        bars = axis.bar(x + offset, counts, width=0.34, color=color, label=caption)
        axis.bar_label(bars, [f"{count:,} px\n{poly} polygons" for count, poly in zip(counts, polygons)],
                       fontsize=8, padding=3, color=MUTED)
    style_axis(axis)
    axis.set_yscale("log")
    largest = max(report["pixel_counts"]["train"].values())
    axis.set_ylim(1, largest * 4)
    axis.set_xticks(x, ["Low", "High"])
    axis.set_ylabel("Unique labeled locations (log scale)")
    axis.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=2, frameon=False, fontsize=9)
    return chart


def save_plots(report, destination):
    for name, render in (("macro-f1", performance), ("holdout-confusion", confusion),
                         ("unet-loss", training_loss), ("label-support", label_support)):
        render(report).savefig(destination / f"{name}.png", dpi=150, facecolor="white")
