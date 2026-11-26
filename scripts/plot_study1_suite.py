#!/usr/bin/env python3
"""Render the Study 1 figure suite from the repository's aggregate archive."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parents[1]
FONT_DIR = Path("/usr/share/fonts/opentype/inter")
DPI = 240

PAPER = "#FAF9F6"
INK = "#1E293B"
MUTED = "#526276"
RULE = "#DEDCD4"
TEAL = "#24786C"
BLUE = "#3267AD"
OCHRE = "#9C6226"
ROSE = "#942349"
FAMILY_COLORS = {
    "claude": OCHRE, "glm": "#B33851", "gemini": BLUE,
    "gpt": TEAL, "kimi": "#75529C", "qwen": "#0A7587",
}
ISLAND_COLORS = (OCHRE, BLUE, TEAL)
STAGE_LABELS = {
    "0b": "0b\nSurface",
    "1A": "1A\nPure syntax",
    "1B": "1B\nFrozen 4B prob.",
    "2": "Stage 2\nFull stack logit",
    "3A": "Stage 3A\nFull residual",
    "3B-1b": "Stage 3B-1b\nQwen4B",
}
PAIR_STAGES = ("2", "3A", "3B-1b")


def set_style():
    family = font_manager.FontProperties(fname=FONT_DIR / "Inter-Regular.otf").get_name()
    for path in sorted(FONT_DIR.glob("Inter-*.otf")):
        font_manager.fontManager.addfont(path)
    mpl.rcParams.update({
        "font.family": family,
        "font.size": 10,
        "text.color": INK,
        "axes.facecolor": PAPER,
        "figure.facecolor": PAPER,
        "savefig.facecolor": PAPER,
    })


def figure(title, subtitle):
    fig = plt.figure(figsize=(19, 11), dpi=DPI)
    fig.text(.032, .948, title, size=26, weight="bold")
    fig.text(.033, .917, subtitle, size=12, color=MUTED)
    figure_rule(fig, .032, .970, .899)
    return fig


def figure_rule(fig, left, right, y):
    fig.add_artist(Line2D([left, right], [y, y], transform=fig.transFigure, color=RULE, lw=1))


def heading(fig, x, y, letter, title):
    fig.text(x, y, letter, size=14, color=TEAL, weight="bold")
    fig.text(x + .020, y, title, size=15, weight="bold")


def chart(fig, bounds, grid):
    ax = fig.add_axes(bounds)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(axis="both", length=0, pad=5, colors=MUTED, labelsize=9)
    ax.set_axisbelow(True)
    ax.grid(axis=grid, color=RULE, lw=.75)
    return ax


def draw_routing(fig, routes):
    heading(fig, .032, .869, "A", "Four-Layer Island Triangulation")
    fig.text(.032, .840, "Share of passages in each source group", color=MUTED, size=10)
    ax = chart(fig, [.070, .550, .427, .239], "y")
    stages = ("0b", "1A", "1B", "2", "3B-1b")
    series = (
        ("gemini_to_gemini", "Gemini retention", BLUE),
        ("glm_to_claude", "GLM → Claude", OCHRE),
        ("gpt_kimi_qwen_to_gemini", "GPT/Kimi/Qwen → Gemini", TEAL),
    )
    handles = []
    for key, name, color in series:
        route = routes[key]
        values = [100 * route["counts"][stage] / route["source_passages"] for stage in stages]
        line, = ax.plot(range(len(stages)), values, "o-", lw=1.65, ms=5.5, color=color,
                        mec=PAPER, mew=.7, label=name)
        handles.append(line)
        for x, value in enumerate(values):
            offset = -8 if key == "glm_to_claude" and stages[x] == "2" else 8
            digits = 2 if value < 1 else 1
            ax.annotate(f"{value:.{digits}f}%", (x, value), xytext=(0, offset),
                        textcoords="offset points", ha="center", va="bottom" if offset > 0 else "top",
                        color=color, size=9.5, weight="semibold")

    route = routes["glm_to_claude"]
    stack = 100 * route["counts"]["2"] / route["source_passages"]
    blend = 100 * route["counts"]["2_neural"] / route["source_passages"]
    ax.plot([3, 3], [stack, blend], color=OCHRE, ls=(0, (2, 2)), lw=1)
    ax.plot(3, blend, "D", ms=5.3, mfc=PAPER, mec=OCHRE, mew=1.15)
    ax.annotate(f"Neural Blend {blend:.1f}%", (3, blend), xytext=(11, 10), textcoords="offset points",
                va="center", color=OCHRE, size=9.3, weight="semibold")

    ax.set(xlim=(-.30, 4.32), ylim=(-8, 111), xticks=range(len(stages)), yticks=[0, 25, 50, 75, 100])
    ax.set_xticklabels([STAGE_LABELS[stage] for stage in stages])
    ax.yaxis.set_major_formatter(PercentFormatter(100))
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(.070, .797), frameon=False,
               ncols=3, fontsize=9.3, labelcolor=MUTED, borderaxespad=0,
               columnspacing=1.65, handlelength=1.8)
    fig.text(.032, .487, "Gemini remains isolated under pure syntax, with directional GLM → Claude routing.",
             color=MUTED, size=9.4)


def draw_ladder(fig, scores, lora):
    heading(fig, .540, .869, "B", "Representation Ladder")
    stages = tuple(STAGE_LABELS)
    steps = range(len(stages))
    ba = chart(fig, [.577, .666, .389, .152], "y")
    loss = chart(fig, [.577, .550, .389, .080], "y")
    fig.text(.577, .833, "OOF balanced accuracy", color=TEAL, size=10, weight="semibold")
    fig.text(.577, .638, "OOF log loss ↓", color=BLUE, size=10, weight="semibold")

    values = [scores[stage]["balanced_accuracy"] for stage in stages]
    ba.bar(steps, values, width=.53, color=["#B2CCC3"] * 3 + ["#77A99B"] * 2 + [TEAL], zorder=3)
    ba.set(ylim=(0, .585), yticks=[0, .25, .50], xticks=[])
    ba.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    for x, value in enumerate(values):
        ba.annotate(f"{value:.2%}", (x, value), xytext=(0, 5), textcoords="offset points",
                    ha="center", va="bottom", size=9.4, color=TEAL, weight="semibold")

    values = [scores[stage]["log_loss"] for stage in stages]
    loss.plot(steps, values, "o-", ms=5.4, lw=1.4, color=BLUE, mec=PAPER, mew=.7)
    loss.set(ylim=(1.23, 2.83), yticks=[1.5, 2.0, 2.5], xticks=steps)
    loss.set_xticklabels([STAGE_LABELS[stage] for stage in stages])
    for x, value in enumerate(values):
        loss.annotate(f"{value:.4f}", (x, value), xytext=(0, 5), textcoords="offset points",
                      ha="center", va="bottom", size=9.1, color=BLUE)
    for ax in (ba, loss):
        ax.set_xlim(-.52, len(stages) - .48)

    fig.text(.540, .487, f"3B-2 · Fold {lora['fold']} LoRA standalone · {lora['balanced_accuracy']:.4f} BA",
             color=MUTED, size=9.4)
    fig.text(.966, .487, f"{lora['scale_up_gate']} gate · five-fold scale-up", ha="right",
             size=9.4, color=ROSE, weight="semibold")


def draw_hard_pairs(fig, pairs, headline):
    figure_rule(fig, .032, .970, .471)
    heading(fig, .032, .440, "C", "Hard-Pair Head-to-Head AUC Stratification")
    fig.text(.032, .413, "AUC on the two true classes in each pair", color=MUTED, size=10)
    ax = chart(fig, [.283, .109, .387, .267], "x")
    ax.set(xlim=(.56, .925), ylim=(len(pairs) - .45, -.55), yticks=[],
           xticks=[.60, .65, .70, .75, .80, .85, .90], xlabel="Two-class AUC")
    ax.xaxis.label.set_color(MUTED)
    ax.set_zorder(2)
    ax.patch.set_visible(False)

    legend = [
        Line2D([], [], marker="o", ms=5.5, mfc=PAPER, mec=MUTED, lw=0, label="Stage 2 logit"),
        Line2D([], [], marker="o", ms=5.5, mfc=MUTED, mec=MUTED, lw=0, label="Stage 3B-1b best BA"),
        Line2D([], [], marker="D", ms=5, mfc=PAPER, mec=MUTED, lw=0, label="Best pair AUC across 3B-1b stacks"),
    ]
    fig.legend(handles=legend, loc="lower left", bbox_to_anchor=(.283, .384), frameon=False,
               ncols=3, fontsize=9, labelcolor=MUTED, borderaxespad=0,
               columnspacing=1.3, handlelength=1.5)

    columns = (.716, .775, .843, .933)
    headers = ("Stage 2", "Stage 3A", "Stage 3B-1b", "Best pair AUC")
    for x, title in zip(columns, headers, strict=True):
        fig.text(x, .389, title, ha="center", size=9.3, color=MUTED, weight="semibold")

    alternatives = {
        best["probability_key"]: best["variant"]
        for pair in pairs
        if (best := pair["best_reported_3b1b"])["probability_key"] != headline["probability_key"]
    }
    superscript = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")
    footnotes = {key: str(i).translate(superscript) for i, key in enumerate(alternatives, 1)}
    accents = (ROSE, ROSE, OCHRE, TEAL, TEAL)
    for i, (pair, color) in enumerate(zip(pairs, accents, strict=True)):
        scores = pair["auc"]
        start, _, end = (scores[stage] for stage in PAIR_STAGES)
        best = pair["best_reported_3b1b"]
        peak = best["auc"]
        offset = (-.13, .04, .26)
        y = fig.transFigure.inverted().transform(ax.transData.transform((0, i)))[1]
        if i % 2 == 0:
            fig.add_artist(Rectangle((.032, y - .023), .938, .046, transform=fig.transFigure,
                                     fc="#F1F0E9", ec="none", zorder=0))
        fig.text(.044, y, " ↔ ".join(pair["models"]), size=10.6, va="center", weight="semibold")
        ax.plot([start, end], [i + offset[0], i + offset[1]], color=color, lw=1.7)
        ax.plot(start, i + offset[0], "o", ms=6.2, mfc=PAPER, mec=color, mew=1.3, zorder=4)
        ax.plot(end, i + offset[1], "o", ms=6.2, mfc=color, mec=PAPER, mew=.7, zorder=4)
        if best["probability_key"] in footnotes:
            ax.plot([end, peak], [i + offset[1], i + offset[2]], color=color, ls=(0, (2, 2)), lw=1.1)
            ax.plot(peak, i + offset[2], "D", ms=5.5, mfc=PAPER, mec=color, mew=1.0, zorder=5)
        indices = footnotes.get(best["probability_key"], "")
        values = [f"{scores[stage]:.3f}".lstrip("0") for stage in PAIR_STAGES]
        values.append(f"{peak:.3f}".lstrip("0") + indices)
        for x, value in zip(columns, values, strict=True):
            is_best = x == columns[-1]
            fig.text(x, y, value, size=10.8, va="center", ha="center",
                     weight="bold" if is_best else "medium", color=color if is_best else INK)

    notes = "     ".join(f"{footnotes[key]} {name}" for key, name in alternatives.items())
    fig.text(.032, .038, notes, size=9.4, color=MUTED)
    fig.text(.970, .038, f"3B-1b best BA · {headline['variant']}",
             size=9.4, color=MUTED, ha="right")


def evolution(archive):
    data = archive["evaluation"]
    fig = figure("How Model Fingerprints Change Across Representations",
                 f"Study 1 · {len(archive['models'])} frontier LLMs · {archive['passages']:,} passages "
                 f"· {archive['folds']} prompt-grouped folds")
    draw_routing(fig, data["island_routing"])
    draw_ladder(fig, data["oof_metrics"], data["fold0_lora"])
    draw_hard_pairs(fig, data["hard_pair_auc"], data["oof_metrics"]["3B-1b"])
    return fig


def family_color(model):
    family = "qwen" if model.startswith("qwen") else model.split("-", 1)[0]
    return FAMILY_COLORS[family]


def draw_matrix(fig, matrix, score):
    counts = np.asarray(matrix["counts"])
    islands = matrix["islands"]
    models = [model for island in islands for model in island["models"]]
    heading(fig, .032, .869, "A",
            f"Island-Ordered {len(models)}×{len(models)} Confusion Matrix · {score['balanced_accuracy']:.4f} BA")
    count_max = counts.max()
    ax = fig.add_axes([.128, .236, .448, .561])
    cmap = mpl.colors.LinearSegmentedColormap.from_list(
        "paper_to_teal", ["#F6F2E9", "#E5E6D6", "#BECFC0", "#85ADA8", "#47888E", "#236170", "#122D43"]
    )
    image = ax.imshow(counts, cmap=cmap, norm=mpl.colors.PowerNorm(.55, vmin=0, vmax=count_max),
                      aspect="auto", interpolation="nearest")
    ax.set_axis_off()
    for boundary in np.arange(.5, len(models) - 1, 1):
        ax.axhline(boundary, color=PAPER, alpha=.66, lw=.45)
        ax.axvline(boundary, color=PAPER, alpha=.66, lw=.45)

    for i, j in zip(*np.nonzero(counts), strict=True):
        value = counts[i, j]
        rgb = np.asarray(cmap(image.norm(value))[:3])
        linear = np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055) ** 2.4)
        luminance = linear @ (.2126, .7152, .0722)
        ax.text(j, i, str(value), ha="center", va="center", size=9.3,
                color="white" if luminance < .21 else INK, weight="bold" if i == j else "regular")

    row_labels = ax.get_yaxis_transform()
    col_labels = ax.get_xaxis_transform()
    for i, model in enumerate(models):
        color = family_color(model)
        ax.plot(-.018, i, "o", ms=3.9, color=color, transform=row_labels, clip_on=False)
        ax.text(-.034, i, model, transform=row_labels, ha="right", va="center", size=9.9,
                color=color, weight="medium")
        ax.plot(i, -.014, "o", ms=3.6, color=color, transform=col_labels, clip_on=False)
        ax.text(i, -.028, model, transform=col_labels, ha="right", va="center", size=9.2,
                rotation=56, rotation_mode="anchor", color=color, weight="medium")

    start, within = 0, 0
    for island, color in zip(islands, ISLAND_COLORS, strict=True):
        end = start + len(island["models"])
        if start:
            ax.axhline(start - .5, color=PAPER, lw=2.8)
            ax.axvline(start - .5, color=PAPER, lw=2.8)
            ax.axhline(start - .5, color=MUTED, lw=.8)
            ax.axvline(start - .5, color=MUTED, lw=.8)
        ax.add_patch(Rectangle((start - .47, start - .47), end - start - .06, end - start - .06,
                               fill=False, ec=color, lw=1.5, zorder=4))
        ax.plot([start - .42, end - .58], [1.014, 1.014], color=color, alpha=.64, lw=1.3,
                transform=col_labels, clip_on=False)
        ax.text((start + end - 1) / 2, 1.026, f"{island['name']} ({end - start})",
                color=color, weight="semibold", size=9.7, ha="center", transform=col_labels)
        within += counts[start:end, start:end].sum()
        start = end

    ax.text(-.034, 1.026, "True model", color=MUTED, size=9, weight="semibold",
            ha="right", transform=ax.transAxes)
    ax.text(1.127, 1.026, "Recall", color=MUTED, size=9, weight="semibold",
            ha="right", transform=ax.transAxes)
    for i, (model, recall) in enumerate(zip(models, counts.diagonal() / counts.sum(axis=1), strict=True)):
        color = family_color(model)
        ax.text(1.127, i, f"{recall:.1%}", color=color, size=9.5, weight="semibold",
                ha="right", va="center", transform=row_labels)
        ax.plot([1.020, 1.020 + .043 * recall], [i, i], color=color, lw=2.5, alpha=.75,
                transform=row_labels, solid_capstyle="round", clip_on=False)

    fig.text(.352, .111, "Predicted model", color=MUTED, size=9.5, weight="semibold", ha="center")
    fig.text(.128, .086, "Passage count · zeros left blank", color=MUTED, size=9, weight="semibold")
    cax = fig.add_axes([.128, .064, .298, .012])
    bar = fig.colorbar(image, cax=cax, orientation="horizontal", ticks=[0, 5, 20, 50, 100, count_max])
    bar.outline.set_visible(False)
    bar.ax.tick_params(labelsize=8.7, length=2, width=.65, colors=MUTED)
    fig.text(.635, .068, f"{within:,}/{counts.sum():,} within island · {within / counts.sum():.1%}",
             color=TEAL, size=9.8, weight="semibold", ha="right")


def draw_oracles(fig, oracles):
    heading(fig, .660, .869, "B", "Within-Family Oracle BA")
    fig.text(.660, .839, "Prediction restricted to the true sibling group", color=MUTED, size=10)
    ax = chart(fig, [.743, .276, .171, .456], "x")
    ax.set(xlim=(.40, .86), ylim=(len(oracles) - .5, -.5), yticks=[],
           xticks=[.40, .50, .60, .70, .80], xlabel="Oracle balanced accuracy")
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.xaxis.label.set_color(MUTED)
    ax.set_zorder(2)
    ax.patch.set_visible(False)

    markers = [
        ("o", PAPER, MUTED, "Stage 2 logit"),
        ("s", "#93ABC2", "#63809B", "Stage 3A-full"),
        ("o", TEAL, TEAL, "Stage 3B-1b"),
    ]
    handles = [Line2D([], [], marker=marker, ms=6, mfc=face, mec=edge, lw=0, label=label)
               for marker, face, edge, label in markers]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(.658, .780), frameon=False,
               ncols=3, fontsize=9.1, labelcolor=MUTED, borderaxespad=0,
               columnspacing=1.1, handletextpad=.35, handlelength=1.4)
    fig.text(.660, .744, "Sibling group", color=MUTED, size=9.4, weight="semibold")
    fig.text(.970, .744, "Net gain", color=MUTED, size=9.4, weight="semibold", ha="right")

    for i, (group, stages) in enumerate(oracles.items()):
        values = [stages[stage] for stage in PAIR_STAGES]
        y = i + np.array([-.12, 0, .12])
        row = fig.transFigure.inverted().transform(ax.transData.transform((0, i)))[1]
        if i % 2 == 0:
            fig.add_artist(Rectangle((.654, row - .030), .316, .060, transform=fig.transFigure,
                                     fc="#F1F0E9", ec="none", zorder=0))
        fig.text(.660, row, group, color=INK, va="center", size=10.6, weight="semibold")
        ax.plot(values[:2], y[:2], color="#9DACBC", lw=1.6)
        ax.plot(values[1:], y[1:], color="#63A397", lw=1.9)
        for x, point, (marker, face, edge, _) in zip(values, y, markers, strict=True):
            ax.plot(x, point, marker=marker, ms=6.5, mfc=face, mec=edge, mew=1.15, zorder=4)
        gain = 100 * (values[-1] - values[0])
        fig.text(.970, row, f"{gain:+.2f} pp", ha="right", va="center",
                 color=TEAL, size=10.6, weight="bold")

    figure_rule(fig, .660, .970, .204)
    fig.text(.660, .173, "Net gain spans Stage 2 logit to the best-BA Stage 3B-1b stack.",
             size=9.4, color=MUTED)
    fig.text(.660, .148, "Oracle BA averages model recalls within each group.",
             size=9.4, color=MUTED)


def atlas(archive):
    data = archive["evaluation"]
    matrix = data["confusion_matrix"]
    score = data["oof_metrics"][matrix["stage"]]
    fig = figure("Where Stage 3B-1b Still Confuses Models",
                 f"{score['variant']} · {archive['passages']:,} out-of-fold predictions "
                 f"· {archive['folds']} prompt-grouped folds")
    fig.add_artist(Line2D([.644, .644], [.064, .875], transform=fig.transFigure, color=RULE, lw=1))
    draw_matrix(fig, matrix, score)
    draw_oracles(fig, data["within_family_oracle_ba"])
    return fig


def main():
    set_style()
    archive = json.loads((ROOT / "data" / "study1_aggregate.json").read_text(encoding="utf-8"))
    for render, name in (
        (evolution, "study1_four_layer_evolution.png"),
        (atlas, "study1_stage3_confusion_atlas.png"),
    ):
        fig = render(archive)
        fig.savefig(ROOT / "figures" / name, dpi=DPI)
        plt.close(fig)


if __name__ == "__main__":
    main()
