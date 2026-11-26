#!/usr/bin/env python3
"""Render Study 2 from frozen results and a compact L42 geometry cache.

Use --refresh-cache with the original feature archive to rebuild that cache.
The default command needs only the two JSON files.
"""

from __future__ import annotations

import argparse
from copy import copy
from itertools import combinations, product
import json
from pathlib import Path
import sys

# Import the Study 1 visual system without creating files in its directory.
sys.dont_write_bytecode = True

from plot_study1_suite import (
    BLUE, DPI, INK, MUTED, OCHRE, PAPER, ROSE, RULE, TEAL,
    chart, figure, figure_rule, heading, set_style,
)

import matplotlib as mpl
import matplotlib.patheffects as effects
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, PathPatch, Rectangle
from matplotlib.path import Path as MplPath
from matplotlib.text import Text
from matplotlib.ticker import PercentFormatter
from matplotlib.transforms import Affine2D, Bbox
from scipy.cluster.hierarchy import cut_tree, leaves_list, linkage
from scipy.spatial import ConvexHull
from scipy.spatial.distance import pdist, squareform

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "data" / "study2_results.json"
CACHE = ROOT / "data" / "study2_plot_cache.json"
FEATURES = ROOT / "data" / "study2_gemma_features.npz"
L42 = "3B_mean_l42"
LAYERS = ("0b", "1A", "1B", L42)
DEPTHS = ("L10", "L21", "L31", "L42")
GEOMETRY = (*LAYERS[:3], *(f"mean_{depth.lower()}" for depth in DEPTHS))
PROBES = (*LAYERS[:3], *(f"3B_{view}" for view in GEOMETRY[3:]))
LANGUAGES = ("en", "zh")
CHANCE = 1 / 16
EN_ZH = (TEAL, BLUE)
STRIPE = "#F1F0E9"
SEA_GLASS = "#B2CCC3"
CARD = "#F7F6F0"
GOLD = "#F59E0B"
CRIMSON = "#E11D48"
FAMILIES = {
    "claude": ("Claude", "#D97706"), "glm": ("GLM", CRIMSON),
    "gpt": ("GPT", "#059669"), "grok": ("Grok", "#2563EB"),
    "kimi": ("Kimi", "#7C3AED"), "qwen": ("Qwen", "#0891B2"),
    "deepseek": ("DeepSeek", "#475569"),
}
KEY_MODELS = (
    "glm-5.3", "kimi-k3", "kimi-k3.1-pro", "deepseek-v4.1-flash",
    "qwen3.8-max-0902", "qwen3.8-2.4t-a95b", "qwen4-max", "grok-4.7",
)
# Badge offsets in points from each highlighted link's midpoint.
HIGHLIGHT_OFFSETS = {
    "en": {
        ("claude-haiku-5-5", "glm-5.3"): (20, -4),
        ("kimi-k3.1-pro", "gpt-5.6-sol"): (16, 0),
        ("qwen4-max", "glm-5.3"): (13, -12),
        ("kimi-k3", "qwen3.8-flash"): (-8, 12),
    },
    "zh": {
        ("kimi-k3.1-pro", "gpt-5.6-sol"): (-16, 12),
        ("grok-4.7", "gpt-6-sol"): (-2, -18),
        ("qwen3.8-2.4t-a95b", "grok-4.7"): (16, 4),
        ("kimi-k3", "qwen3.8-27b"): (-8, 12),
    },
}
MODEL_CASE = {
    "claude": "Claude", "deepseek": "DeepSeek", "glm": "GLM", "gpt": "GPT",
    "grok": "Grok", "kimi": "Kimi",
    "haiku": "Haiku", "flash": "Flash", "sol": "Sol", "terra": "Terra", "astra": "Astra",
    "k3": "K3", "k3.1": "K3.1", "pro": "Pro", "2.4t": "2.4T", "a95b": "A95B", "27b": "27B",
}


def rebuild_cache(results):
    from scipy.linalg import orthogonal_procrustes

    sys.path.insert(0, str(ROOT / "src"))
    from osteology.analysis import distance_geometry, metric_mds

    models = results["validation"]["models"]
    matrices, coordinates, stress = {}, {}, {}
    seed = results["validation"]["folds"]["seed"]
    with np.load(FEATURES, allow_pickle=False) as archive:
        for lang in LANGUAGES:
            geometry = distance_geometry(
                archive[f"{lang}_mean_l42"], archive[f"{lang}_model"], archive[f"{lang}_prompt_id"]
            )
            if list(geometry.models) != models:
                raise ValueError(f"{lang.upper()} feature archive model order differs from the results")
            matrices[lang] = geometry.prompt_centered
            coordinates[lang], stress[lang] = metric_mds(matrices[lang], seed=seed)
            frozen_mds = results["pairwise"][lang][L42]["mds"]
            if not np.isclose(stress[lang], frozen_mds["stress"], rtol=0, atol=1e-8):
                raise ValueError(f"{lang.upper()} L42 MDS stress differs from the frozen results")

    rotation, _ = orthogonal_procrustes(coordinates["zh"], coordinates["en"])
    coordinates["zh"] = coordinates["zh"] @ rotation
    cache = {
        "representation": "mean_l42",
        "models": models,
        "prompt_centered_cosine_distances": {lang: matrices[lang].tolist() for lang in LANGUAGES},
        "metric_mds": {
            "zh_alignment": "orthogonal Procrustes to EN (no scaling)",
            "stress_1": stress,
            "coordinates": {lang: coordinates[lang].tolist() for lang in LANGUAGES},
        },
    }
    validate_cache(cache, results)
    CACHE.write_text(json.dumps(cache, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def validate_cache(cache, results):
    models = results["validation"]["models"]
    if cache["models"] != models or cache["representation"] != "mean_l42":
        raise ValueError("The plot cache must match the frozen L42 model panel")
    distances = cache["prompt_centered_cosine_distances"]
    upper = np.triu_indices(len(models), k=1)
    matrices = [np.asarray(distances[lang]) for lang in LANGUAGES]
    for matrix in matrices:
        if (matrix.shape != (len(models), len(models)) or not np.isfinite(matrix).all()
                or not np.allclose(matrix, matrix.T) or np.any(matrix.diagonal())
                or np.any((matrix < 0) | (matrix > 2))):
            raise ValueError("Invalid prompt-centered cosine distance matrix in the plot cache")
    correlation = np.corrcoef(*(matrix[upper] for matrix in matrices))[0, 1]
    if not np.isclose(correlation, results["cross_lingual_geometry"]["mean_l42"]["r"],
                      rtol=0, atol=1e-10):
        raise ValueError("Cached distances do not reproduce the frozen bilingual Mantel r")
    mds = cache["metric_mds"]
    for lang, matrix in zip(LANGUAGES, matrices, strict=True):
        points = np.asarray(mds["coordinates"][lang])
        if points.shape != (len(models), 2) or not np.isfinite(points).all():
            raise ValueError(f"Invalid {lang.upper()} MDS coordinates")
        distances_2d = pdist(points)
        stress = np.linalg.norm(distances_2d - matrix[upper]) / np.linalg.norm(distances_2d)
        if not np.isclose(stress, mds["stress_1"][lang], rtol=0, atol=1e-10):
            raise ValueError(f"Cached {lang.upper()} MDS coordinates do not reproduce Stress-1")
    return matrices


def model_name(model):
    if model == "claude-haiku-5-5":
        return "Claude-Haiku-5.5"
    prefix, *parts = model.split("-")
    name = f"Qwen{prefix[4:]}" if prefix.startswith("qwen") else MODEL_CASE[prefix]
    return "-".join([name, *(MODEL_CASE.get(part, part) for part in parts)])


def family(model):
    return "qwen" if model.startswith("qwen") else model.split("-", 1)[0]


def family_color(model):
    return FAMILIES[family(model)][1]


def vertical_rule(fig, x, bottom, top):
    fig.add_artist(Line2D([x, x], [bottom, top], transform=fig.transFigure, color=RULE, lw=1))


def note(fig, x, y, text, **kwargs):
    return fig.text(x, y, text, size=9.4, color=MUTED, **kwargs)


def footer(fig, left, right):
    figure_rule(fig, .032, .970, .060)
    note(fig, .032, .036, left)
    note(fig, .970, .036, right, ha="right")


def legend(fig, x, y, handles, columns):
    return fig.legend(
        handles=handles, loc="lower left", bbox_to_anchor=(x, y), frameon=False, ncols=columns,
        fontsize=9, labelcolor=MUTED, borderaxespad=0, columnspacing=1.35, handlelength=1.55,
        handletextpad=.50,
    )


def key(label, color, marker="o", line="None", face=None):
    return Line2D([], [], label=label, color=color, marker=marker, ls=line,
                  lw=1.45, ms=5.7, mfc=face or color, mec=color, mew=.9)


def language_keys():
    return [key("EN", TEAL, line="-"), key("ZH", BLUE, "D", line="-")]


def series(ax, values, color, marker="o", *, line="-", hollow=False, marker_size=5.7):
    ax.plot(np.arange(len(values)), values, marker=marker, color=color, ls=line, lw=1.65, ms=marker_size,
            mfc=PAPER if hollow else color, mec=color if hollow else PAPER, mew=.8, zorder=3)


def value_label(ax, x, y, label, color, offset=(0, 6), *, size=9, ha="center"):
    ax.annotate(label, (x, y), xytext=offset, textcoords="offset points", ha=ha,
                va="bottom" if offset[1] >= 0 else "top", color=color, size=size, weight="semibold")


def percentage_axis(ax, limits, ticks):
    ax.set(ylim=limits, yticks=ticks)
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))


def chance_line(ax, x=None, *, align="left", offset=4):
    ax.axhline(CHANCE, color=MUTED, ls=(0, (3, 3)), lw=.85, zorder=4)
    if x is not None:
        value_label(ax, x, CHANCE, "6.25% chance", MUTED, (0, offset), size=8.3, ha=align)


def split_matrix(ax, english, chinese, *, limits, numbers=False):
    n = len(english)
    split = np.triu(english, 1) + np.tril(chinese, -1)
    split = np.ma.array(split, mask=np.eye(n, dtype=bool))
    colors = ("#F6F2E9", "#E5E6D6", "#BECFC0", "#85ADA8", "#47888E", "#236170", "#122D43")
    cmap = mpl.colors.LinearSegmentedColormap.from_list("paper_to_teal", colors).with_extremes(bad=PAPER)
    image = ax.imshow(split, cmap=cmap, vmin=limits[0], vmax=limits[1],
                      aspect="auto", interpolation="nearest")
    ax.set_axis_off()
    for boundary in np.arange(.5, n - 1, 1):
        ax.axhline(boundary, color=PAPER, alpha=.69, lw=.48)
        ax.axvline(boundary, color=PAPER, alpha=.69, lw=.48)
    ax.plot([-.5, n - .5], [-.5, n - .5], color=MUTED, lw=1, zorder=3)
    ax.add_patch(Rectangle((-.5, -.5), n, n, fill=False, ec=MUTED, lw=.9, clip_on=False))
    if numbers:
        for row, col in zip(*np.where(~split.mask), strict=True):
            value = split[row, col]
            ax.text(col, row, f"{value:.2f}", ha="center", va="center", size=10.5,
                    weight="semibold", color=PAPER if value > .71 else INK)
    return image


def panel(fig, bounds):
    ax = fig.add_axes(bounds, xlim=(0, 1), ylim=(0, 1))
    ax.set_axis_off()
    return ax


def luminance(rgb):
    rgb = np.asarray(rgb[:3])
    linear = np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055) ** 2.4)
    return linear @ (.2126, .7152, .0722)


def atlas_model_name(model):
    return model_name(model).replace("-max", "-Max")


def atlas_weight(model):
    return "bold" if model in KEY_MODELS else "medium"


def cluster_name(models):
    families = {family(model) for model in models}
    names = {key: name for key, (name, _) in FAMILIES.items() if key in families}
    if "qwen4-max" in models and not any(model.startswith("qwen3") for model in models):
        names["qwen"] = "Qwen4"
    return " × ".join(names.values())


def atlas_matrix(fig, models, distance, neighbors, clusters):
    ax = fig.add_axes([.127, .241, .431, .571])
    cmap = mpl.colors.LinearSegmentedColormap.from_list(
        "study1_teal_to_cream",
        [(d / 2, color) for d, color in (
            (0, "#122D43"), (.24, "#17475B"), (.42, "#236170"), (.62, "#47888E"),
            (.85, "#85ADA8"), (1.09, "#BECFC0"), (1.30, "#E5E6D6"), (1.65, "#F2EEDF"),
            (2, "#F6F2E9"),
        )],
        N=512,
    )
    image = ax.imshow(distance, cmap=cmap, vmin=0, vmax=2, aspect="auto", interpolation="nearest")
    ax.set_axis_off()
    for boundary in np.arange(.5, len(models) - 1, 1):
        ax.axhline(boundary, color=PAPER, alpha=.21, lw=.48)
        ax.axvline(boundary, color=PAPER, alpha=.21, lw=.48)

    contrast_cutoff = np.sqrt(1.05 * (luminance(mpl.colors.to_rgb(INK)) + .05)) - .05
    for i, j in np.ndindex(distance.shape):
        value = distance[i, j]
        first = j == neighbors[i, 0]
        color = "#A5B8C1" if i == j else (
            "#FFFFFF" if luminance(cmap(image.norm(value))) < contrast_cutoff else INK
        )
        ax.text(j, i, "—" if i == j else f"{value:.2f}".lstrip("0"), ha="center", va="center",
                size=9.5, color=color, weight="bold" if first else "regular", zorder=5)
        if first:
            cross = family(models[i]) != family(models[j])
            ax.add_patch(Rectangle((j - .440, i - .423), .880, .846, fill=False,
                                   ec=CRIMSON if cross else GOLD, lw=2.3 if cross else 1.6, zorder=6))
            if cross:
                ax.text(j + .395, i - .388, "★", color="#FF9BB0", size=6.4,
                        ha="right", va="top", zorder=7)

    row_labels = ax.get_yaxis_transform()
    col_labels = ax.get_xaxis_transform()
    for i, model in enumerate(models):
        color, name, weight = family_color(model), atlas_model_name(model), atlas_weight(model)
        ax.plot(-.024, i, "o", ms=4.0, color=color, transform=row_labels, clip_on=False)
        ax.text(-.043, i, name, transform=row_labels, ha="right", va="center", size=10,
                color=color, weight=weight)
        ax.plot(i, -.014, "o", ms=3.7, color=color, transform=col_labels, clip_on=False)
        ax.text(i, -.027, name, transform=col_labels, ha="right", va="center",
                rotation=56, rotation_mode="anchor", size=9.1, color=color, weight=weight)

    for number, (members, color) in enumerate(zip(clusters, (OCHRE, BLUE, TEAL), strict=True), 1):
        start, end = members[0], members[-1] + 1
        width = len(members) - .05
        frame = Rectangle((start - .475, start - .475), width, width, fill=False,
                          ec="#BAE5DC", lw=1.15, ls=(0, (4, 3)), zorder=4)
        frame.set_path_effects([effects.withStroke(linewidth=2, foreground="#254D54"), effects.Normal()])
        ax.add_patch(frame)
        ax.plot([start - .43, end - .57], [1.011, 1.011], color=color,
                alpha=.6, lw=1.3, transform=col_labels, clip_on=False)
        name = cluster_name([models[i] for i in members])
        label = (f"Cluster {number} ({len(members)})\n{name}" if len(members) == 2
                 else f"Cluster {number} · {name} ({len(members)})")
        ax.text((start + end - 1) / 2, 1.025, label, color=color, weight="semibold",
                size=9.2, ha="center", transform=col_labels)

    cax = fig.add_axes([.127, .090, .431, .012])
    scale = fig.colorbar(image, cax=cax, orientation="horizontal",
                         ticks=[0, .4, .8, 1.2, 1.6, 2], format="%g")
    scale.ax.tick_params(labelsize=8.3, length=2, width=.65, colors=MUTED)
    scale.outline.set_visible(False)
    fig.text(.127, .111, "Cosine distance", size=8.6, weight="semibold", color=MUTED)
    fig.text(.558, .111, "Weighted linkage · Three-cluster cut", size=8.6, ha="right", color=MUTED)

    legend_ax = panel(fig, [.127, .029, .431, .027])
    for x, color, star, label in (
        (0, GOLD, "", "Same-family #1 neighbor"),
        (.49, CRIMSON, "★", "Cross-family #1 neighbor"),
    ):
        legend_ax.add_patch(Rectangle((x, .20), .040, .60, fc="#17475B", ec=color,
                                      lw=2.3 if star else 1.6, clip_on=False))
        legend_ax.text(x + .020, .50, star, color="#FF9BB0", ha="center", va="center", size=7.2)
        legend_ax.text(x + .057, .50, label, color=MUTED, va="center", size=9.3)


def cluster_hull(ax, points, color):
    # The convex hull of the points expanded by a disk rounds every corner.
    angles = np.linspace(0, 2 * np.pi, 36, endpoint=False)
    offsets = .092 * np.column_stack((np.cos(angles), np.sin(angles)))
    cloud = (points[:, None, :] + offsets).reshape(-1, 2)
    vertices = cloud[ConvexHull(cloud).vertices]
    outline = MplPath(np.vstack([vertices, vertices[0]]), closed=True)
    ax.add_patch(PathPatch(outline, fc=mpl.colors.to_rgba(color, .08),
                           ec=mpl.colors.to_rgba(color, .31), lw=.85, zorder=1))


def atlas_arrows(ax, models, distance, positions, neighbors, lang):
    offsets = {frozenset(pair): offset for pair, offset in HIGHLIGHT_OFFSETS[lang].items()}
    arrows, pills = [], []
    for i, j in enumerate(neighbors[:, 0]):
        mutual = neighbors[j, 0] == i
        if mutual and j < i:
            continue
        cross = family(models[i]) != family(models[j])
        offset = offsets.get(frozenset((models[i], models[j])))
        highlighted = cross and offset is not None
        separation = np.linalg.norm(positions[i] - positions[j])
        curve = 1.05 if mutual and separation < .10 else (.36 if mutual and cross else 0)
        arrow = FancyArrowPatch(
            positions[i], positions[j], arrowstyle="<|-|>" if mutual else "-|>",
            shrinkA=3.7, shrinkB=3.7, mutation_scale=8 if highlighted else 7,
            color=CRIMSON if cross else "#6D7F8F", alpha=1 if highlighted else .70,
            lw=1.8 if highlighted else 1.05, linestyle=(0, (4, 3)) if cross else "solid",
            connectionstyle=f"arc3,rad={curve}", zorder=4 if highlighted else 3,
        )
        ax.add_patch(arrow)
        arrows.append(arrow)
        if highlighted:
            pills.append(ax.annotate(
                f"{distance[i, j]:.2f}", (positions[i] + positions[j]) / 2,
                xytext=offset, textcoords="offset points", ha="center", va="center",
                color="#A5163B", size=8, weight="bold", zorder=7,
                bbox=dict(boxstyle="round,pad=.26,rounding_size=.5", fc="#FFF1F2", ec="#F3ADB9", lw=.65),
            ))
    if len(pills) != len(offsets):
        raise ValueError(f"{lang.upper()} highlight links must be cross-family first neighbors")
    return arrows, pills


def arrow_outline(arrow):
    path = arrow.get_path().transformed(arrow.get_transform())
    vertices = path.vertices.copy()
    for i, code in enumerate(path.codes):
        if code == MplPath.MOVETO:
            start = vertices[i]
        elif code == MplPath.CLOSEPOLY:
            # Replace the dummy vertex so intersection tests follow the drawn arrowhead.
            vertices[i] = start
    return MplPath(vertices, path.codes)


def place_atlas_labels(ax, models, positions, arrows, pills):
    """Fit labels and leaders around the rendered points, link paths, and pills."""
    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    px = renderer.points_to_pixels(1)
    plot = ax.bbox
    margins = plot.padded(-5 * px)
    display = ax.transData.transform(positions)
    markers = [Bbox.from_bounds(x - 5 * px, y - 5 * px, 10 * px, 10 * px) for x, y in display]
    badges = [pill.get_bbox_patch().get_window_extent(renderer) for pill in pills]
    edges = [arrow_outline(arrow) for arrow in arrows]
    for pill, badge in zip(pills, badges, strict=True):
        if (any(badge.overlaps(marker) for marker in markers)
                or any(edge.intersects_bbox(badge, filled=False) for edge in edges)):
            raise RuntimeError(f"MDS distance badge collision for {pill.get_text()}")
    fixed = markers + [badge.padded(1.5 * px) for badge in badges]
    leader_obstacles = [box.padded(-1.1 * px) for box in fixed]
    labels = [
        ax.text(0, 0, atlas_model_name(model), transform=ax.transAxes, ha="center", va="center",
                size=9.4, weight=atlas_weight(model), color=INK, zorder=8)
        for model in models
    ]

    offsets = (0, 4, -4, 8, -8, 12, -12, 18, -18, 26, -26, 38, -38, 50, -50)
    candidates = {}
    for i, (label, point) in enumerate(zip(labels, display, strict=True)):
        base = label.get_window_extent(renderer).translated(-plot.x0, -plot.y0)
        choices = []
        for dx, dy in product(offsets, repeat=2):
            x, y = point + px * np.array([dx, dy])
            x += np.sign(dx) * base.width / 2
            y += np.sign(dy) * base.height / 2
            box = base.translated(x, y).padded(2 * px)
            if not (margins.contains(*box.min) and margins.contains(*box.max)):
                continue
            if any(box.overlaps(obstacle) for obstacle in fixed):
                continue
            if any(edge.intersects_bbox(box, filled=False) for edge in edges):
                continue

            target = np.clip(point, box.min, box.max)
            gap = np.linalg.norm(target - point)
            leader = None
            if gap > 8 * px:
                tail = point + (target - point) * (4.4 * px / gap)
                leader = MplPath([tail, target])
                # The two near-coincident Qwen markers share a footprint.
                if any(leader.intersects_bbox(obstacle, filled=False)
                       for obstacle in leader_obstacles if not obstacle.contains(*point)):
                    continue
            choices.append((gap + .15 * px * np.hypot(dx, dy), x, y, box, leader))
        candidates[i] = sorted(choices, key=lambda choice: choice[0])

    def compatible(choice, other):
        _, _, _, box, leader = choice
        _, _, _, other_box, other_leader = other
        return (
            not box.overlaps(other_box)
            and (leader is None or not leader.intersects_bbox(other_box, filled=False))
            and (other_leader is None or not other_leader.intersects_bbox(box, filled=False))
        )

    def solve(available):
        if not available:
            return {}
        i = min(available, key=lambda index: len(available[index]))
        for choice in available[i]:
            remaining = {
                j: [option for option in options if compatible(choice, option)]
                for j, options in available.items() if j != i
            }
            if all(remaining.values()) and (solution := solve(remaining)) is not None:
                return {i: choice, **solution}
        return None

    selected = solve(candidates)
    if selected is None:
        raise RuntimeError("Could not place every atlas label clear of the MDS topology")
    for i, (_, x, y, _, leader) in selected.items():
        labels[i].set_position(ax.transAxes.inverted().transform((x, y)))
        if leader is not None:
            ax.plot(*ax.transData.inverted().transform(leader.vertices).T,
                    color="#7A8B99", lw=.65, alpha=.75, zorder=2)

    fig.canvas.draw()
    boxes = [label.get_window_extent(renderer).padded(px) for label in labels]
    for i, box in enumerate(boxes):
        if (not (margins.contains(*box.min) and margins.contains(*box.max))
                or any(box.overlaps(other) for other in boxes[:i] + fixed)
                or any(edge.intersects_bbox(box, filled=False) for edge in edges)):
            raise RuntimeError(f"MDS label collision for {models[i]}")


def atlas_mds(fig, models, distance, positions, neighbors, clusters, stress, lang):
    key_ax = panel(fig, [.584, .827, .387, .027])
    for x, (name, color) in zip((.031, .153, .239, .326, .425, .525, .635), FAMILIES.values(), strict=True):
        key_ax.plot(x, .5, "o", color=color, ms=5.6)
        key_ax.text(x + .018, .5, name, va="center", size=9.3, color=MUTED)
    key_ax.text(.978, .5, f"Stress-1  {stress:.3f}", ha="right", va="center", size=8.6, color=MUTED,
                bbox=dict(boxstyle="round,pad=.35", fc="#F0EEE7", ec="none"))

    ax = fig.add_axes([.584, .426, .387, .396], facecolor=CARD)
    # Use the same limits and the same metric scale on both axes in both figures.
    y_limits = (-1.04, 1.23)
    width, height = ax.get_position().size * fig.get_size_inches()
    half_span = np.ptp(y_limits) * width / height / 2
    ax.set(xlim=(-half_span, half_span), ylim=y_limits, xticks=[], yticks=[])
    for spine in ax.spines.values():
        spine.set_color(RULE)
        spine.set_linewidth(.75)
    for members, color in zip(clusters, (OCHRE, BLUE, TEAL), strict=True):
        cluster_hull(ax, positions[members], color)

    arrows, pills = atlas_arrows(ax, models, distance, positions, neighbors, lang)
    for model, (x, y) in zip(models, positions, strict=True):
        ax.plot(x, y, "o", color=family_color(model), ms=7.1 if model in KEY_MODELS else 6.0,
                mec=PAPER, mew=.9, zorder=6)
    place_atlas_labels(ax, models, positions, arrows, pills)


def atlas_summary(fig, models, distance, neighbors, results, lang):
    ax = panel(fig, [.584, .044, .387, .342])
    ax.add_patch(FancyBboxPatch((.001, .001), .998, .998,
                                boxstyle="round,pad=0,rounding_size=.018",
                                fc=CARD, ec=RULE, lw=.8, clip_on=False))
    ax.text(.025, .901, "Key Models · Top-3 Nearest Neighbors", size=15, weight="bold", va="center")
    columns = (.050, .285, .519, .752)
    for x, title in zip(columns, ("Model", "#1 nearest", "#2 nearest", "#3 nearest"), strict=True):
        ax.text(x, .797, title, size=9, weight="bold", color=MUTED, va="center")
    ax.hlines(.750, .025, .975, color=RULE, lw=.9)
    index = {model: i for i, model in enumerate(models)}
    for row, model in enumerate(KEY_MODELS):
        y = .722 - row * .075
        i = index[model]
        if row % 2 == 0:
            ax.add_patch(Rectangle((.025, y - .052), .950, .072, fc="#F0EFE9", ec="none"))
        ax.plot(.034, y, "o", color=family_color(model), ms=4.8)
        ax.text(columns[0], y, atlas_model_name(model), size=9.2, weight="bold", va="center")
        for rank, j in enumerate(neighbors[i]):
            x = columns[rank + 1]
            target = models[j]
            cross = rank == 0 and family(model) != family(target)
            color = "#BE1642" if cross else INK
            ax.text(x, y, atlas_model_name(target), size=8.6, color=color, va="center",
                    weight="bold" if cross else "medium")
            ax.text(x, y - .038, f"{distance[i, j]:.3f}", size=7.9, va="center",
                    color=color if cross else MUTED, weight="bold" if cross else "regular")
    ax.hlines(.132, .025, .975, color=RULE, lw=.85)
    if lang == "zh":
        # Recomputed on the 119 complete-prose prompts with the original L42 geometry procedure.
        prompts = results["masks"]["zh"]["usable_prose"]
        line1 = f"Usable-prose {prompts} · Kimi-K3.1-Pro → GPT-6-Astra (.303) / GPT-5.6-Sol (.348)"
        line2 = "Qwen4-Max retains Qwen3.8-Max-0902 as its #1 neighbor (.364)."
    else:
        def pair(label, left, right):
            return f"{label} ({distance[index[left], index[right]]:.3f})"

        line1 = "   ·   ".join((
            pair("GLM-5.3 ↔ Claude-Haiku-5.5", "glm-5.3", "claude-haiku-5-5"),
            pair("Qwen4-Max → GLM-5.3", "qwen4-max", "glm-5.3"),
        ))
        line2 = "   ·   ".join((
            pair("Kimi-K3 → Qwen3.8-Flash", "kimi-k3", "qwen3.8-flash"),
            pair("Kimi-K3.1-Pro → GPT-5.6-Sol", "kimi-k3.1-pro", "gpt-5.6-sol"),
        ))
    ax.text(.025, .090, line1, size=8.7, color=MUTED, va="center")
    ax.text(.025, .045, line2, size=8.7, color=MUTED, va="center")


def language_atlas(results, cache, distance, lang):
    tree = linkage(squareform(distance, checks=False), method="weighted", optimal_ordering=True)
    order = leaves_list(tree)[::-1]
    membership = cut_tree(tree, n_clusters=3).ravel()[order]
    clusters = np.split(np.arange(len(order)), np.flatnonzero(np.diff(membership)) + 1)
    models = [cache["models"][i] for i in order]
    distance = distance[np.ix_(order, order)]
    candidates = distance.copy()
    np.fill_diagonal(candidates, np.inf)
    neighbors = np.argsort(candidates, axis=1, kind="stable")[:, :3]
    mds = cache["metric_mds"]
    positions = np.asarray(mds["coordinates"][lang])[order]
    mantel = results["cross_lingual_geometry"]["mean_l42"]
    validation = results["validation"]
    language = {"en": "English", "zh": "Chinese"}[lang]
    fig = figure(
        f"Stylistic Geometry of 16 Frontier LLMs in {language} (Gemma-4-E4B L42)",
        f"Prompt-centered cosine distance (1 − cos) · {validation['rows'][lang]:,} {language} passages · "
        f"{validation['prompt_count']} four-genre prompts · EN ↔ ZH Mantel r = {mantel['r']:+.3f} "
        f"(p = {mantel['p']:.4f})",
    )
    heading(fig, .032, .869, "A", "Cluster-ordered centroid distances")
    heading(fig, .584, .869, "B", "Metric MDS & nearest-neighbor topology")
    atlas_matrix(fig, models, distance, neighbors, clusters)
    atlas_mds(fig, models, distance, positions, neighbors, clusters, mds["stress_1"][lang], lang)
    atlas_summary(fig, models, distance, neighbors, results, lang)
    return fig


def depth_curves(fig, results):
    heading(fig, .032, .869, "A", "Depth Dissociation")
    fig.text(.071, .825, "Monolingual 16-way balanced accuracy", color=MUTED, size=10, weight="semibold")
    legend(fig, .394, .817, language_keys(), 2)
    ba = chart(fig, [.071, .649, .411, .145], "y")
    ba.set(xlim=(-.30, 6.43), xticks=[])
    percentage_axis(ba, (0, .66), [0, .20, .40, .60])
    ba.axvspan(3.81, 4.19, color=STRIPE, zorder=0)
    chance_line(ba, -.23)
    for lang, color, marker in zip(LANGUAGES, EN_ZH, ("o", "D"), strict=True):
        values = [results["probes"][lang][key]["full"]["balanced_accuracy"] for key in PROBES]
        series(ba, values, color, marker)
        offset = 5 if lang == "en" else -5
        for x in (4, 6):
            value_label(ba, x, values[x], f"{values[x]:.1%}", color, (0, offset))

    fig.text(.071, .617, "EN ↔ ZH geometry conservation · Mantel r", color=MUTED, size=10, weight="semibold")
    geometry = chart(fig, [.071, .488, .411, .108], "y")
    r = [results["cross_lingual_geometry"][view]["r"] for view in GEOMETRY]
    series(geometry, r, OCHRE)
    geometry.set(xlim=(-.30, 6.43), ylim=(.34, 1.01), yticks=[.4, .6, .8, 1],
                 xticks=range(len(r)), xticklabels=(*LAYERS[:3], *DEPTHS))
    for x, value in enumerate(r):
        value_label(geometry, x, value, f"{value:+.2f}", OCHRE, (0, 5))


def transfer_curves(fig, results):
    heading(fig, .518, .869, "B", "Zero-Shot Cross-Lingual Transfer")
    note(fig, .518, .836, "16-way balanced accuracy on held-out target prompts")
    modes = ("Strict source-only", "Unlabeled target Z-score")
    directions = ("EN → ZH", "ZH → EN")
    handles = [
        key(f"{mode} · {direction}", color, marker, line, face)
        for mode, line, face in zip(modes, ((0, (3, 2)), "-"), (PAPER, None), strict=True)
        for direction, color, marker in zip(directions, EN_ZH, ("o", "D"), strict=True)
    ]
    legend(fig, .542, .778, handles, 2)
    ax = chart(fig, [.557, .488, .409, .267], "y")
    ax.set(xlim=(-.28, 4.30), xticks=range(5), xticklabels=("RADAR", *DEPTHS))
    percentage_axis(ax, (0, .49), [0, .10, .20, .30, .40])
    ax.axvspan(1.86, 2.14, color=STRIPE, zorder=0)
    chance_line(ax, 4.23, align="right", offset=-4)
    for direction, color, marker in zip(directions, EN_ZH, ("o", "D"), strict=True):
        table = results["transfer"][direction.replace("→", "->")]
        scores = ("radar", *GEOMETRY[3:])
        for entries, hollow in ((table["strict"], True), (table["unsupervised_adapt"]["zscore"], False)):
            values = [entries[score]["balanced_accuracy"] for score in scores]
            marker_size = {"o": 6.9, "D": 4.7}[marker] if hollow else 5.7
            series(ax, values, color, marker, line=(0, (3, 2)) if hollow else "-", hollow=hollow,
                   marker_size=marker_size)
            peak = int(np.argmax(values))
            offset = (0, 7) if color == BLUE or hollow else (0, -7)
            if hollow and marker == "D":
                offset = (0, -8)
            value_label(ax, peak, values[peak], f"{values[peak]:.1%}", color, offset)
    note(fig, .966, .445, "Permutation p = 0.0001 for all four peaks and all target Z-score points.",
         ha="right")


def genre_panels(fig, results):
    figure_rule(fig, .032, .970, .425)
    heading(fig, .032, .396, "C", "Generalization Across Genres")
    vertical_rule(fig, .503, .095, .365)
    fig.text(.032, .365, "Cross-Genre Geometry · L42 Mantel r", size=11, weight="semibold")
    fig.text(.527, .365, "Leave-One-Genre-Out Zero-Shot BA", size=11, weight="semibold")

    genres = ("argumentative", "expository", "literary", "narrative")
    matrices = []
    for lang in LANGUAGES:
        matrix = np.zeros((4, 4))
        for i, j in combinations(range(4), 2):
            value = results["cross_genre"][lang][L42][f"{genres[i]} :: {genres[j]}"][0]
            matrix[i, j] = matrix[j, i] = value
        matrices.append(matrix)
    ax = fig.add_axes([.125, .121, .351, .202])
    split_matrix(ax, *matrices, limits=(.32, .95), numbers=True)
    ax.text(.99, 1.060, "EN  /  Upper", transform=ax.transAxes, ha="right",
            va="bottom", color=TEAL, size=8.8, weight="semibold")
    ax.text(.01, 1.060, "ZH  /  Lower", transform=ax.transAxes,
            va="bottom", color=BLUE, size=8.8, weight="semibold")
    for i, genre in enumerate(genres):
        ax.text(-.026, i, genre.title(), transform=ax.get_yaxis_transform(),
                ha="right", va="center", color=MUTED, size=9.3)
        ax.text(i, -.065, genre[:3].title() + ".", transform=ax.get_xaxis_transform(),
                ha="center", va="top", color=MUTED, size=9.3)

    note(fig, .527, .338, "Equal-genre mean balanced accuracy")
    legend(fig, .785, .328, [
        key("EN", TEAL, "s"), key("ZH", BLUE, "s"),
        key("6.25% chance", MUTED, marker="None", line=(0, (3, 3))),
    ], 3)
    logo = chart(fig, [.559, .122, .406, .193], "y")
    positions = np.arange(len(LAYERS))
    for lang, color, shift in zip(LANGUAGES, EN_ZH, (-.17, .17), strict=True):
        values = [results["logo"][lang][layer]["equal_genre_ba"] for layer in LAYERS]
        logo.bar(positions + shift, values, width=.28, color=color, alpha=.89, zorder=3)
        for x, value in zip(positions + shift, values, strict=True):
            value_label(logo, x, value, f"{value:.1%}", color, (0, 4))
    logo.set(xlim=(-.52, 3.52), xticks=positions, xticklabels=(*LAYERS[:3], "3B L42"))
    percentage_axis(logo, (0, .43), [0, .10, .20, .30, .40])
    chance_line(logo)


def depth_and_transfer(results):
    fig = figure("Where Identity Peaks and Where Languages Converge",
                 "Study 2 · Four representation layers & four Gemma-4-E4B depths · 5 stratified prompt-grouped folds")
    vertical_rule(fig, .503, .468, .880)
    depth_curves(fig, results)
    transfer_curves(fig, results)
    genre_panels(fig, results)
    pairs = [pair for language in results["cross_genre"].values()
             for layer in language.values() for pair in layer.values()]
    significant = sum(pair[1] < .05 for pair in pairs)
    footer(fig, f"{significant}/{len(pairs)} genre-pair tests significant after Holm correction across both languages and four layers.",
           "BA = balanced accuracy · Chance = 1 in 16.")
    return fig


def channel_panel(fig, results):
    heading(fig, .032, .869, "A", "Channel Penetration & Stability")
    note(fig, .032, .836, "gpt-5.6-terra · hi/lo channel AUC")
    legend(fig, .240, .805, language_keys(), 2)
    ax = chart(fig, [.066, .627, .259, .166], "y")
    auc = results["terra"]
    for lang, color, marker in zip(LANGUAGES, EN_ZH, ("o", "D"), strict=True):
        values = [auc[lang][layer]["auc"] for layer in LAYERS]
        series(ax, values, color, marker)
        for x, value in enumerate(values):
            above = (lang == "zh") == (x < 2)
            offset = (-4, -6) if lang == "en" and x == 0 else (0, 5 if above else -5)
            value_label(ax, x, value, f"{value:.3f}", color, offset)
    ax.set(xlim=(-.30, 3.30), ylim=(.49, .88), yticks=[.50, .60, .70, .80],
           xticks=range(4), xticklabels=(*LAYERS[:3], "L42"))

    figure_rule(fig, .032, .329, .569)
    fig.text(.032, .539, "Terra ↔ Sol Cosine Distance", size=11, weight="semibold")
    legend(fig, .032, .494, [
        key("Full", INK, face=PAPER), key("Bare channel", TEAL, "D"),
        key("Size-matched mean", MUTED, marker="None", line=(0, (3, 2))),
    ], 3)
    note(fig, .032, .475, "Shaded bands show 95% intervals from 1,000 matched draws.")

    for lang, left, color in zip(LANGUAGES, (.067, .207), EN_ZH, strict=True):
        distance = chart(fig, [left, .173, .117, .238], "y")
        distance.set(xlim=(-.45, 1.45), ylim=(.045, .435), xticks=(0, 1),
                     yticks=[.10, .20, .30, .40], xticklabels=("0b", "3B L42"))
        if lang == "zh":
            distance.tick_params(labelleft=False)
        fig.text(left, .434, lang.upper(), color=color, size=9.4, weight="semibold")
        for x, layer in enumerate(("0b", L42)):
            scores = auc[lang][layer]
            full, bare = (scores[mode]["terra_sol"] for mode in ("full", "bare"))
            matched = scores["size_matched"]
            low, mean, high = (matched[f"terra_sol_{field}"] for field in ("q025", "mean", "q975"))
            distance.add_patch(Rectangle((x - .35, low), .70, high - low, fc=SEA_GLASS,
                                         ec="none", alpha=.55, zorder=1))
            distance.hlines(mean, x - .35, x + .35, color=MUTED, lw=.8, ls=(0, (3, 2)), zorder=3)
            distance.plot([x - .11, x + .11], [full, bare], color=color, lw=1.1, alpha=.72)
            distance.plot(x - .11, full, "o", mfc=PAPER, mec=INK, ms=5.4, mew=.95, zorder=4)
            distance.plot(x + .11, bare, "D", mfc=TEAL, mec=PAPER, mew=.65, ms=5.5, zorder=4)
            full_offset, bare_offset = {
                ("en", "0b"): ((-8, -5), (0, -5)),
                ("en", L42): ((0, -5), (0, 11)),
                ("zh", "0b"): ((0, 8), (0, -5)),
                ("zh", L42): ((0, -7), (0, 5)),
            }[lang, layer]
            value_label(distance, x - .11, full, f"{full:.3f}", INK, full_offset, size=8.3)
            value_label(distance, x + .11, bare, f"{bare:.3f}", TEAL, bare_offset, size=8.3)
    matched_en = auc["en"][L42]["size_matched"]["terra_sol_mean"]
    note(fig, .032, .112, f"EN bare L42 stays inside the band (control mean {matched_en:.3f}).")
    bare_zh = auc["zh"][L42]["bare"]["terra_sol"]
    upper_zh = auc["zh"][L42]["size_matched"]["terra_sol_q975"]
    note(fig, .032, .086, f"ZH bare L42 is above the band ({bare_zh:.3f} vs upper bound {upper_zh:.3f}).")


def recall_panel(fig, results):
    heading(fig, .353, .869, "B", "Chinese Usable-Prose Recall Rescue")
    prompts = results["masks"]["zh"]["usable_prose"]
    note(fig, .353, .836, f"{prompts} complete ZH prompts · 16-way out-of-fold recall")

    probes = results["probes"]["zh"]
    surface, hidden = (probes[layer]["usable_prose"]["per_class_recall"] for layer in ("0b", L42))
    models = sorted(surface, key=lambda model: (surface[model] - hidden[model], model))
    highlights = {"grok-4.7": TEAL, "glm-5.3": TEAL, "gpt-6.2-sol": TEAL, "kimi-k3": ROSE}
    legend(fig, .353, .791, [key("0b Surface", MUTED, face=PAPER), key("Gemma L42", TEAL)], 2)
    fig.text(.680, .770, "Gain", color=MUTED, size=9.4, weight="semibold", ha="right")
    ax = chart(fig, [.448, .158, .185, .594], "x")
    ax.set(xlim=(-.022, 1.02), ylim=(len(models) - .45, -.55),
           xticks=np.linspace(0, 1, 5), yticks=[])
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_zorder(2)
    ax.patch.set_visible(False)
    for row, model in enumerate(models):
        start, end = surface[model], hidden[model]
        color = highlights.get(model, MUTED)
        y = fig.transFigure.inverted().transform(ax.transData.transform((0, row)))[1]
        if row % 2 == 0:
            fig.add_artist(Rectangle((.350, y - .0181), .334, .0362, transform=fig.transFigure,
                                     fc=STRIPE, ec="none", zorder=0))
        fig.text(.436, y, model_name(model), ha="right", va="center", size=9.1,
                 color=color if model in highlights else INK,
                 weight="semibold" if model in highlights else "medium")
        ax.plot([start, end], [row, row], color=color, lw=1.4, alpha=.69, zorder=3)
        ax.plot(start, row, "o", ms=5.2, mfc=PAPER, mec=color, mew=.95, zorder=4)
        ax.plot(end, row, "o", ms=5, mfc=color, mec=PAPER, mew=.6, zorder=5)
        if model in highlights:
            ax.annotate(f"{end:.1%}", (end, row), xytext=(6, 0), textcoords="offset points",
                        va="center", color=color, size=8.6, weight="semibold", zorder=6)
        fig.text(.680, y, f"{(end - start) * 100:+.1f} pp", ha="right", va="center", size=9,
                 color=color, weight="semibold" if model in highlights else "regular")

    note(fig, .353, .116, "Kimi-K3 has the lowest L42 recall.")
    note(fig, .353, .090, "Complete-prose filtering excludes 30 capped GLM fragments.")


def boundary_panel(fig, results):
    heading(fig, .704, .869, "C", "The Cross-Corpus Boundary")
    note(fig, .704, .836, "Mantel r · The cross-genre p-value uses Holm correction")
    arg_exp = results["cross_genre"]["en"][L42]["argumentative :: expository"]
    bilingual = results["cross_lingual_geometry"]["mean_l42"]
    controls = results["anchor_subsets"]["EN 1B bare-size controls"]
    interval = (controls["r_q025"], controls["r_q975"])
    anchors = results["anchors"]
    rows = [
        ("EN L42 · Argumentative ↔ Expository", arg_exp[0], arg_exp[1]),
        ("L42 · 16 models, EN ↔ ZH", bilingual["r"], bilingual["p"]),
        *[(label, anchors[name]["r"], anchors[name]["p"]) for label, name in (
            ("EN 1B · Full", "EN 1B full 150"),
            ("EN 1B · Bare Terra", "EN 1B bare Terra"),
            ("EN L42 · Full", "EN 3B mean_l42 full"),
        )],
    ]

    ax = chart(fig, [.711, .188, .180, .592], "x")
    ax.set(xlim=(0, 1), ylim=(7.87, -.35), yticks=[], xlabel="Mantel r",
           xticks=np.linspace(0, 1, 5), xticklabels=("0", ".25", ".50", ".75", "1"))
    ax.xaxis.label.set_color(MUTED)
    fig.text(.704, .786, "Within Study 2", size=10.6, color=TEAL, weight="bold")
    fig.text(.704, .554, "Room A ↔ Room B · 6 anchors", size=10.6, color=OCHRE, weight="bold")
    figure_rule(fig, .704, .969, .582)
    for i, ((label, r, p), y) in enumerate(zip(rows, (.75, 2.03, 4.05, 5.43, 6.81), strict=True)):
        color = TEAL if i < 2 else OCHRE
        ax.hlines(y, 0, r, color=color, alpha=.45, lw=4.2, zorder=3)
        if i == 3:
            ax.hlines(y, *interval, color=OCHRE, alpha=.32, lw=9, zorder=3)
            ax.vlines(interval, y - .11, y + .11, color=OCHRE, lw=.85, zorder=4)
        ax.plot(r, y, "o", color=color, mec=PAPER, mew=.65, ms=6.3, zorder=5)
        ax.text(0, y - .29, label, size=9.1, color=INK, weight="medium", va="bottom")
        y_fig = fig.transFigure.inverted().transform(ax.transData.transform((r, y)))[1]
        precision = 4 if i < 2 else 3
        fig.text(.969, y_fig, f"{r:+.3f}  ·  p = {p:.{precision}f}", ha="right", va="center",
                 size=9, color=color, weight="semibold")
    note(fig, .704, .112, f"Bare-size control interval [{interval[0]:.3f}, {interval[1]:.3f}]")
    note(fig, .704, .086, f"95% interval over {controls['draws']:,} matched draws")


def forensics_controls(results):
    fig = figure("Controls, Gateway Perturbations, and the Cross-Corpus Boundary",
                 "Study 2 · Usable-prose, bare-channel, and 6-anchor Room A ↔ Room B sensitivity audits")
    vertical_rule(fig, .338, .078, .878)
    vertical_rule(fig, .694, .078, .878)
    channel_panel(fig, results)
    recall_panel(fig, results)
    boundary_panel(fig, results)
    footer(fig, "Full and bare distances use matched model panels. Controls match prompt count by genre.",
           "Room A ↔ Room B p-values use all 720 anchor permutations.")
    return fig


def verify_text_layout(fig):
    """Check rendered text boxes including ticks, legends and annotation labels."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    artists = [*fig.texts]
    legends = [*fig.legends]
    for ax in fig.axes:
        if not ax.get_visible():
            continue
        artists.extend([*ax.texts, ax.title])
        if ax.axison:
            for axis in (ax.xaxis, ax.yaxis):
                if axis.get_visible():
                    artists.extend([axis.label, axis.get_offset_text(), *axis.get_ticklabels()])
        if ax.get_legend() is not None:
            legends.append(ax.get_legend())
    for legend_artist in legends:
        artists.extend([legend_artist.get_title(), *legend_artist.get_texts()])

    boxes = []
    problems = []
    for artist in artists:
        label = artist.get_text()
        if not artist.get_visible() or not label.strip():
            continue
        # Annotation.get_window_extent includes the leader. Use the rendered text alone.
        patch = artist.get_bbox_patch()
        box = (patch.get_window_extent(renderer) if patch is not None
               else Text.get_window_extent(artist, renderer))
        bounds = fig.bbox
        if patch is not None and artist.axes is not None:
            bounds = Bbox.intersection(bounds, artist.axes.bbox)
        if artist.get_clip_on() and artist.get_clip_box() is not None:
            bounds = None if bounds is None else Bbox.intersection(bounds, artist.get_clip_box())
        if (bounds is None or box.x0 < bounds.x0 or box.y0 < bounds.y0
                or box.x1 > bounds.x1 or box.y1 > bounds.y1):
            problems.append(f"clipped {label!r}")
        outline = None
        rotation = artist.get_rotation()
        if patch is None and rotation % 90:
            # Rotated ticks can have intersecting axis-aligned boxes while their text clears.
            unrotated = copy(artist)
            unrotated.set_rotation(0)
            plain = Text.get_window_extent(unrotated, renderer)
            transform = (Affine2D().scale(plain.width, plain.height)
                         .translate(-plain.width / 2, -plain.height / 2)
                         .rotate_deg(rotation).translate(*box.get_points().mean(axis=0)))
            outline = MplPath.unit_rectangle().transformed(transform)
        boxes.append((label, box, outline))
    for (first, a, rotated_a), (second, b, rotated_b) in combinations(boxes, 2):
        if not a.overlaps(b):
            continue
        if rotated_a is not None or rotated_b is not None:
            outline_a = rotated_a if rotated_a is not None else MplPath.unit_rectangle().transformed(
                mpl.transforms.BboxTransformTo(a))
            outline_b = rotated_b if rotated_b is not None else MplPath.unit_rectangle().transformed(
                mpl.transforms.BboxTransformTo(b))
            if not outline_a.intersects_path(outline_b, filled=True):
                continue
        problems.append(f"{first!r} overlaps {second!r}")
    if problems:
        raise ValueError("Text layout violations:\n" + "\n".join(problems))
    return len(boxes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh-cache", action="store_true", help="recompute L42 geometry from the NPZ")
    args = parser.parse_args()
    set_style()
    results = json.loads(RESULTS.read_text(encoding="utf-8"))
    if args.refresh_cache:
        rebuild_cache(results)
    cache = json.loads(CACHE.read_text(encoding="utf-8"))
    matrices = validate_cache(cache, results)
    figures = (
        *((f"study2_{lang}_atlas.png", language_atlas(results, cache, matrix, lang))
          for lang, matrix in zip(LANGUAGES, matrices, strict=True)),
        ("study2_depth_and_transfer.png", depth_and_transfer(results)),
        ("study2_forensics_controls.png", forensics_controls(results)),
    )
    text_counts = [verify_text_layout(fig) for _, fig in figures]
    for (name, fig), count in zip(figures, text_counts, strict=True):
        fig.savefig(ROOT / "figures" / name, dpi=DPI)
        plt.close(fig)
        print(f"{name} · {count} text boxes checked")


if __name__ == "__main__":
    main()
