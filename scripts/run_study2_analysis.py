#!/usr/bin/env python3
"""Frozen Study 2 analysis: four probe families, LOGO, transfer and six anchors.

The runner validates the complete bilingual passage panel against the archived
Schema v2 feature file, freezes the stratified five-fold map and sensitivity
masks, then emits machine-readable results and a compact human report. It never
calls a commercial API; every input is local and every split is deterministic.
"""

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from osteology import analysis, syntax, typography  # noqa: E402

ALIASES = {"qwen3.8-max-0902": "qwen3.8-max"}
TERRA = "gpt-5.6-terra"
SOL = "gpt-5.6-sol"
ASTRA = "gpt-6-astra"
PRIMARY_LAYERS = ("0b", "1A", "1B", "3B_mean_l42")
DEPTHS = (10, 21, 31, 42)
HIDDEN_VIEWS = ("mean_l10", "mean_l21", "mean_l31", "mean_l42",
                "high_l21", "high_l42", "low_l21")
HEADLINE_PAIRS = (
    ("claude-haiku-5-5", "glm-5.3"),
    ("deepseek-v4.1-flash", "claude-haiku-5-5"),
    ("deepseek-v4.1-flash", "glm-5.3"),
    ("qwen3.8-27b", "qwen3.8-flash"),
    ("qwen3.8-max-0902", "qwen4-max"),
    ("gpt-5.6-sol", "gpt-5.6-terra"),
    ("gpt-6-astra", "gpt-6-sol"),
    ("gpt-6-sol", "gpt-6.2-sol"),
    ("kimi-k3", "kimi-k3.1-pro"),
    ("kimi-k3", "qwen3.8-2.4t-a95b"),
)
PANEL_NAMES = ("full", "usable_prose", "bare_terra", "fresh_only")
TERRA_CHANNEL_TOKENS = 200


# --------------------------------------------------------------------------- IO

def _sha256(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _read_jsonl(path):
    rows = []
    with Path(path).open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            try:
                row = json.loads(line)
            except ValueError as error:
                raise ValueError(f"Invalid JSON at {path}:{number}") from error
            rows.append(row)
    return rows


def _load_prompts(path):
    prompts = json.loads(Path(path).read_text(encoding="utf-8"))
    manifest = {}
    for row in prompts:
        prompt = row["prompt_id"]
        if prompt in manifest:
            raise ValueError("Prompt manifest contains a duplicate ID")
        manifest[prompt] = {"genre": row["genre"], "prompt_en": row.get("prompt_en"),
                            "prompt_zh": row.get("prompt_zh")}
    return manifest


def _index_rows(rows, lang):
    indexed = {}
    for row in rows:
        if row.get("lang") != lang:
            raise ValueError(f"Expected only {lang} rows in the {lang} file")
        key = (row["prompt_id"], row["model"])
        if key in indexed:
            raise ValueError(f"Duplicate passage row for {key}")
        indexed[key] = row
    return indexed


def _load_gemma(path, row_index, lang, fast):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing Schema v2 feature archive: {path}")
    with np.load(path, allow_pickle=False) as archive:
        metadata = json.loads(archive["metadata"].item())
        if metadata.get("schema") != 2:
            raise ValueError("Feature archive must use Schema v2")
        prompts = archive[f"{lang}_prompt_id"].astype(str).tolist()
        models = archive[f"{lang}_model"].astype(str).tolist()
        digests = archive[f"{lang}_text_sha256"].astype(str).tolist()
        keys = list(zip(prompts, models, strict=True))
        if len(keys) != len(set(keys)):
            raise ValueError("Feature archive repeats a passage key")
        if set(keys) != set(row_index):
            raise ValueError(f"Feature archive {lang} keys differ from the passage panel")
        for (prompt, model), digest in zip(keys, digests, strict=True):
            if digest != _sha256(row_index[prompt, model]["text"]):
                raise ValueError("Feature archive text digest differs from the passage")
        order = [keys.index((prompt, model)) for prompt, model in sorted(row_index)]
        blocks = {}
        for name in ("radar", "extra_scalars", "role_scalars", "opp_z", "opp_o", "opp_e",
                     "opp_v", *HIDDEN_VIEWS):
            key = f"{lang}_{name}"
            if key not in archive.files:
                raise ValueError(f"Feature archive is missing {key}")
            values = archive[key]
            if len(values) != len(keys):
                raise ValueError(f"Feature archive {key} has the wrong row count")
            values = np.asarray(values, dtype=float)[order]
            if not np.isfinite(values).all():
                raise ValueError(f"Feature archive {key} contains nonfinite values")
            blocks[name] = values
    if not fast:
        if len(keys) != 2400:
            raise ValueError("Full analysis requires 2,400 rows per language")
    metadata["candidate_widths"] = {}
    return metadata, blocks


def _load_panel(lang, path, prompts, gemma_path, folds, fast, nlp):
    row_index = _index_rows(_read_jsonl(path), lang)
    metadata, gemma = _load_gemma(gemma_path, row_index, lang, fast)
    prompt_ids = sorted({prompt for prompt, _ in row_index})
    if set(prompt_ids) != set(prompts):
        raise ValueError("Passage prompts differ from the prompt manifest")
    models = sorted({model for _, model in row_index})
    if not models:
        raise ValueError("No passage models were found")
    if set(row_index) != {(p, m) for p in prompt_ids for m in models}:
        raise ValueError("The passage panel is not a complete model x prompt cross-product")
    if not fast and len(models) != 16:
        raise ValueError("Full analysis requires all sixteen endpoints")
    order = [(p, m) for p in prompt_ids for m in models]
    rows = [row_index[key] for key in order]
    texts = [row["text"] for row in rows]
    if any(not isinstance(text, str) or not text.strip() for text in texts):
        raise ValueError("Every passage must contain nonempty text")
    for row in rows:
        expected = prompts[row["prompt_id"]]["genre"]
        if row.get("genre", expected) != expected:
            raise ValueError("Passage genre differs from the prompt manifest")

    columns = _typography_columns(lang)
    typo = np.asarray([_typography_vector(text, lang, columns) for text in texts])
    if lang == "en":
        syntax_rows = [syntax.extract_en_syntax_v2(text, nlp) for text in texts]
        rhythm = np.asarray([[features[name] for name in syntax.RHYTHM_COLUMNS]
                             for features in syntax_rows])
    else:
        syntax_rows = [syntax.extract_zh_boundary_rhythm(text) for text in texts]
        rhythm = np.asarray([[features[name] for name in syntax.BOUNDARY_COLUMNS]
                             for features in syntax_rows])
    units = np.asarray([_visible_units(text, lang) for text in texts], dtype=float)
    labels = np.asarray([model for _, model in order])
    pids = np.asarray([prompt for prompt, _ in order])
    fold_ids = np.asarray([folds[prompt] for prompt in pids], dtype=int)
    genres = np.asarray([prompts[prompt]["genre"] for prompt in pids])
    return {
        "lang": lang, "models": models, "prompts": prompt_ids, "rows": rows,
        "order": order, "row_index": row_index, "texts": texts, "typo": typo,
        "syntax": syntax_rows, "rhythm": rhythm, "units": units, "labels": labels,
        "pids": pids, "folds": fold_ids, "genres": genres, "gemma": gemma,
        "columns": columns,
    }


def _typography_columns(lang):
    marks = typography.EN_PUNCTUATION if lang == "en" else typography.ZH_PUNCTUATION
    return ("word_count", "han_char_count", "sentence_count", "sentence_length_mean",
            "sentence_length_std", "lexical_diversity",
            *(f"punct:{mark}" for mark in marks))


def _typography_vector(text, lang, columns):
    values = typography.extract_typography(text, lang)
    marks = values["punctuation_per_1000"]
    output = []
    for name in columns:
        if name.startswith("punct:"):
            output.append(marks.get(name.split("punct:", 1)[1], 0.0))
        else:
            output.append(values.get(name, 0.0))
    return output


def _visible_units(text, lang):
    if lang == "en":
        return len(typography.WORD.findall(text))
    return sum(typography.is_han(char) for char in text)


# ------------------------------------------------------------------ panel masks

def _prompt_masks(panel, prompts):
    models = panel["models"]
    available = set(panel["prompts"])
    units = {(row["prompt_id"], row["model"]): panel["units"][index]
             for index, row in enumerate(panel["rows"])}
    seeded = Counter(row["prompt_id"] for row in panel["rows"] if row.get("seeded"))
    usable = {prompt for prompt in available
              if all(units.get((prompt, model), 0) > 30 for model in models)}
    terra_rows = [row for row in panel["rows"] if row["model"] == TERRA]
    bare = {row["prompt_id"] for row in terra_rows
            if row.get("prompt_tokens") is not None
            and row["prompt_tokens"] <= TERRA_CHANNEL_TOKENS}
    fresh = {prompt for prompt in available if seeded[prompt] == 0}
    return {
        "full": available,
        "usable_prose": usable,
        "bare_terra": bare,
        "fresh_only": fresh,
    }


def _subset(panel, index):
    index = np.asarray(index, dtype=int)
    return {
        "lang": panel["lang"], "models": panel["models"],
        "prompts": sorted({panel["pids"][i] for i in index}),
        "rows": [panel["rows"][i] for i in index],
        "texts": [panel["texts"][i] for i in index],
        "typo": panel["typo"][index], "rhythm": panel["rhythm"][index],
        "syntax": [panel["syntax"][i] for i in index],
        "units": panel["units"][index], "labels": panel["labels"][index],
        "pids": panel["pids"][index], "folds": panel["folds"][index],
        "genres": panel["genres"][index],
        "gemma": {name: values[index] for name, values in panel["gemma"].items()},
    }


def _indices(panel, prompt_ids):
    return np.asarray([i for i, prompt in enumerate(panel["pids"])
                       if prompt in prompt_ids], dtype=int)


def _blocks(panel, spec):
    if spec == "0b":
        return [("dense", panel["typo"]), ("char_tfidf", panel["texts"])]
    if spec == "0b_typography":
        return [("dense", panel["typo"])]
    if spec == "0b_char":
        return [("char_tfidf", panel["texts"])]
    if spec == "1A":
        return [("dict", panel["syntax"])]
    if spec == "1A_rhythm":
        return [("dense", panel["rhythm"])]
    if spec == "1A_parser":
        rhythm = set(syntax.RHYTHM_COLUMNS)
        return [("dict", [{key: value for key, value in row.items()
                           if key not in rhythm} for row in panel["syntax"]])]
    if spec == "1B":
        return [("dense", panel["gemma"]["radar"]), ("dense", panel["gemma"]["opp_z"])]
    if spec == "1B_radar":
        return [("dense", panel["gemma"]["radar"])]
    if spec == "1B_opp_z":
        return [("dense", panel["gemma"]["opp_z"])]
    if spec == "1B_extended":
        return [("dense", panel["gemma"]["radar"]), ("dense", panel["gemma"]["opp_z"]),
                ("dense", panel["gemma"]["extra_scalars"]),
                ("dense", panel["gemma"]["role_scalars"])]
    if spec == "3B_fused":
        return [("dense", panel["gemma"]["mean_l42"]),
                ("dense", panel["gemma"]["high_l42"]),
                ("dense", panel["gemma"]["low_l21"])]
    if spec == "full_stack":
        return ([("dense", panel["typo"]), ("char_tfidf", panel["texts"]),
                 ("dict", panel["syntax"]), ("dense", panel["gemma"]["radar"]),
                 ("dense", panel["gemma"]["opp_z"]),
                 ("dense", panel["gemma"]["mean_l42"])])
    if spec.startswith("3B_"):
        return [("dense", panel["gemma"][spec[3:]])]
    raise KeyError(spec)


def _geometry_features(panel, spec):
    if spec == "0b":
        return panel["typo"]
    if spec == "1A":
        return panel["rhythm"]
    if spec == "1B":
        return np.column_stack((panel["gemma"]["radar"], panel["gemma"]["opp_z"]))
    if spec.startswith("3B_"):
        return panel["gemma"][spec[3:]]
    if spec in panel["gemma"]:
        return panel["gemma"][spec]
    raise KeyError(spec)


def _probe(panel, spec, mask_ids, *, genres=True):
    index = _indices(panel, mask_ids)
    subset = _subset(panel, index)
    return analysis.evaluate_linear_probe(
        _blocks(subset, spec), subset["labels"], subset["pids"], subset["folds"],
        genres=subset["genres"] if genres else None)


def _summary(result):
    return {
        "balanced_accuracy": result.balanced_accuracy,
        "equal_genre_ba": result.equal_genre_ba,
        "per_genre_ba": result.per_genre_ba,
        "per_class_recall": result.per_class_recall,
        "confusion_matrix": result.confusion_matrix.tolist(),
        "n_rows": int(result.labels.size),
        "classes": list(result.classes),
    }


def _residualized_probe(panel, spec, mask_ids):
    index = _indices(panel, mask_ids)
    subset = _subset(panel, index)
    blocks = _blocks(subset, spec)
    labels, pids, folds = subset["labels"], subset["pids"], subset["folds"]
    units = subset["units"]
    classes = tuple(np.unique(labels))
    predictions = np.empty(len(labels), dtype=object)
    margins = np.full((len(labels), len(classes)), np.nan)
    for fold in np.unique(folds):
        train, test = folds != fold, folds == fold
        fold_blocks = []
        for kind, values in blocks:
            if kind == "dense":
                left, right = analysis.length_residualize_block(
                    values[train], units[train], values[test], units[test])
                rebuilt = np.array(values, copy=True)
                rebuilt[train], rebuilt[test] = left, right
                fold_blocks.append((kind, rebuilt))
            else:
                fold_blocks.append((kind, values))
        predicted, scored = analysis._fit_predict(
            fold_blocks, labels, train, test, C=1.0, seed=42, classes=classes)
        predictions[test], margins[test] = predicted, scored
    predictions = predictions.astype(str)
    return {
        "balanced_accuracy": analysis._balanced_accuracy(labels, predictions, classes),
        "per_genre_ba": {str(name): analysis._balanced_accuracy(
            labels[subset["genres"] == name], predictions[subset["genres"] == name], classes)
            for name in np.unique(subset["genres"])},
    }


# ----------------------------------------------------------------- anodes

def _room_b(panel, spec, prompt_ids, exclude=()):
    index = _indices(panel, prompt_ids)
    subset = _subset(panel, index)
    keep = np.asarray([model not in exclude for model in subset["labels"]])
    subset = _subset(subset, np.flatnonzero(keep))
    features = _geometry_features(subset, spec)
    geometry = analysis.distance_geometry(
        features, subset["labels"], subset["pids"], standardize=True)
    return geometry.models, geometry.prompt_centered


def _anchor(panel, spec, prompt_ids, archive, *, aliases, required, exclude=()):
    models, matrix = _room_b(panel, spec, prompt_ids, exclude=exclude)
    result = analysis.shared_anchor_mantel(
        models, matrix, archive, aliases=aliases, required_anchors=required)
    return {"models": list(result.models), "r": result.mantel.correlation,
            "p": result.mantel.pvalue, "permutations": result.mantel.permutations,
            "exact": result.mantel.exact}


def _sample_matched(rng, available, target, genre_of):
    target_counts = Counter(genre_of[prompt] for prompt in target)
    chosen = []
    for genre in sorted(target_counts):
        pool = sorted(prompt for prompt in available if genre_of[prompt] == genre)
        count = min(target_counts[genre], len(pool))
        if count:
            selected = rng.choice(len(pool), size=count, replace=False)
            chosen.extend(pool[index] for index in selected)
    return set(chosen)


def _anchor_subsets(panel, spec, full_ids, bare_ids, archive, genre_of, draws, seed=16150):
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(draws):
        sample = _sample_matched(rng, full_ids, bare_ids, genre_of)
        values.append(_anchor(panel, spec, sample, archive, aliases=ALIASES,
                              required=6))
    correlations = np.asarray([value["r"] for value in values], dtype=float)
    return {
        "draws": draws,
        "r_mean": float(correlations.mean()),
        "r_std": float(correlations.std()),
        "r_min": float(correlations.min()),
        "r_max": float(correlations.max()),
        "r_q025": float(np.quantile(correlations, .025)),
        "r_q975": float(np.quantile(correlations, .975)),
        "permutations": values[0]["permutations"] if values else None,
    }


# ------------------------------------------------------------- terra and pairs

def _terra(panel, spec, masks, controls, seed=16150):
    index = np.flatnonzero(panel["labels"] == TERRA)
    if not index.size:
        return {"available": False}
    features = _geometry_features(panel, spec)
    tokens = np.asarray([panel["rows"][i].get("prompt_tokens") or 0 for i in index])
    labels = np.where(tokens > TERRA_CHANNEL_TOKENS, "hi", "lo")
    out = {"available": True, "hi_rows": int((labels == "hi").sum()),
           "lo_rows": int((labels == "lo").sum()), "auc": None}
    if len(set(labels)) > 1:
        try:
            result = analysis.evaluate_linear_probe(
                [("dense", features[index])], labels, panel["pids"][index],
                panel["folds"][index])
            out["auc"] = analysis.pair_margin_auc(
                result.margins, result.labels, result.classes, "hi", "lo")
        except ValueError as error:
            out["auc_error"] = str(error)

    full_geometry = analysis.distance_geometry(
        features, panel["labels"], panel["pids"], standardize=True)
    names = list(full_geometry.models)
    if SOL not in names or ASTRA not in names:
        out["distances"] = None
        return out
    terra_index, sol_index, astra_index = (names.index(TERRA), names.index(SOL),
                                          names.index(ASTRA))

    def distances(prompt_ids):
        models, matrix = _room_b(panel, spec, prompt_ids)
        order = {model: position for position, model in enumerate(models)}
        return (float(matrix[order[TERRA], order[SOL]]),
                float(matrix[order[TERRA], order[ASTRA]]))

    out["full"] = dict(zip(("terra_sol", "terra_astra"), distances(masks["full"])))
    if masks["bare_terra"]:
        out["bare"] = dict(zip(("terra_sol", "terra_astra"),
                               distances(masks["bare_terra"])))
        rng = np.random.default_rng(seed)
        genre_of = {prompt: panel["genres"][np.flatnonzero(panel["pids"] == prompt)[0]]
                    for prompt in panel["prompts"]}
        samples = []
        for _ in range(controls):
            sample = _sample_matched(rng, masks["full"], masks["bare_terra"], genre_of)
            samples.append(distances(sample))
        samples = np.asarray(samples, dtype=float)
        out["size_matched"] = {
            "draws": controls,
            "terra_sol_mean": float(samples[:, 0].mean()),
            "terra_sol_q025": float(np.quantile(samples[:, 0], .025)),
            "terra_sol_q975": float(np.quantile(samples[:, 0], .975)),
            "terra_astra_mean": float(samples[:, 1].mean()),
            "terra_astra_q025": float(np.quantile(samples[:, 1], .025)),
            "terra_astra_q975": float(np.quantile(samples[:, 1], .975)),
        }
    return out


def _pair_summary(panel, spec, margins, cache):
    if (panel["lang"], spec) not in cache:
        return None
    result = cache[panel["lang"], spec]
    features = _geometry_features(panel, spec)
    geometry = analysis.distance_geometry(
        features, panel["labels"], panel["pids"], standardize=True)
    names = list(geometry.models)
    distances = geometry.prompt_centered
    pairs = {}
    for first, second in HEADLINE_PAIRS:
        if first not in names or second not in names:
            continue
        first_index, second_index = names.index(first), names.index(second)
        row = distances[first_index]
        other = np.argsort(row)
        rank_first = int(np.flatnonzero(other == second_index)[0])
        rank_second = int(np.flatnonzero(np.argsort(distances[second_index]) == first_index)[0])
        pairs[f"{first} :: {second}"] = {
            "auc": analysis.pair_margin_auc(
                margins, result.labels, result.classes, first, second),
            "centroid_distance": float(row[second_index]),
            "rank_first_to_second": rank_first,
            "rank_second_to_first": rank_second,
        }
    neighbours = {}
    for model in ("grok-4.7", "claude-haiku-5-5", "deepseek-v4.1-flash"):
        if model in names:
            index = names.index(model)
            order = [position for position in np.argsort(distances[index])
                     if position != index][:5]
            neighbours[model] = [names[position] for position in order]
    embedding, stress = analysis.metric_mds(distances, seed=16150)
    return {"pairs": pairs, "neighbours": neighbours,
            "mds": {"models": names, "coordinates": embedding.tolist(), "stress": stress}}


# ------------------------------------------------------------------- transfer

def _transfer(panel_src, panel_tgt, spec, *, mode, adapt_method, draws, seed=42):
    X_src = _geometry_features(panel_src, spec)
    X_tgt = _geometry_features(panel_tgt, spec)
    kwargs = {"mode": mode, "adapt_method": adapt_method, "perm_draws": draws, "seed": seed}
    result = analysis.cross_lingual_transfer(
        X_src, panel_src["labels"], panel_src["pids"], panel_src["folds"],
        X_tgt, panel_tgt["labels"], panel_tgt["pids"], panel_tgt["folds"], **kwargs)
    return {
        "mode": result.mode, "adapt_method": result.adapt_method,
        "balanced_accuracy": result.balanced_accuracy,
        "per_fold_ba": {str(key): value for key, value in result.per_fold_ba.items()},
        "per_class_recall": result.per_class_recall,
        "pvalue": result.pvalue, "null_count": result.null_count,
        "permutations": result.permutations,
        "baseline_balanced_accuracy": result.baseline_balanced_accuracy,
        "baseline_pvalue": result.baseline_pvalue,
        "baseline_null_count": result.baseline_null_count,
    }


def _cross_geometry(panel_en, panel_zh, spec, draws):
    geometry_en = analysis.distance_geometry(
        _geometry_features(panel_en, spec), panel_en["labels"], panel_en["pids"])
    geometry_zh = analysis.distance_geometry(
        _geometry_features(panel_zh, spec), panel_zh["labels"], panel_zh["pids"])
    left = analysis._reorder(geometry_en.prompt_centered, geometry_en.models,
                             geometry_en.models)
    right = analysis._reorder(geometry_zh.prompt_centered, geometry_zh.models,
                              geometry_en.models)
    result = analysis.mantel_test(left, right, draws=draws, seed=16150)
    return {"r": result.correlation, "p": result.pvalue,
            "permutations": result.permutations, "exact": result.exact}


# --------------------------------------------------------------------- report

def _fmt(value, digits=3):
    if value is None:
        return "—"
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.{digits}f}"
    return str(value)


def _table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |",
             "| " + " | ".join("---" for _ in headers) + " |"]
    lines.extend("| " + " | ".join(_fmt(cell) for cell in row) + " |" for row in rows)
    return "\n".join(lines)


def _write_report(path, results):
    lines = ["# Study 2 Analysis Report", "",
             "All figures below are frozen, prompt-blocked and deterministic. "
             "The sampling unit is the bilingual prompt ID.", ""]
    validation = results["validation"]
    lines += ["## Panel validation and frozen masks", "",
              f"Schema v2 archive rows: EN {validation['rows']['en']}, "
              f"ZH {validation['rows']['zh']}.",
              f"Frozen folds (seed 16150): {validation['folds']['per_genre']}.", ""]
    for lang in ("en", "zh"):
        counts = results["masks"][lang]
        lines.append(f"- **{lang.upper()}** full {counts['full']}, usable prose "
                     f"{counts['usable_prose']}, bare Terra {counts['bare_terra']}, "
                     f"fresh-only {counts['fresh_only']}.")
    lines += ["", "## Standalone probes (full panel)", ""]
    rows = []
    for lang in ("en", "zh"):
        for layer in PRIMARY_LAYERS:
            value = results["probes"][lang][layer]["full"]
            rows.append([lang.upper(), layer, _fmt(value["balanced_accuracy"], 4),
                         _fmt(value["equal_genre_ba"], 4)])
    lines += [_table(["Lang", "Layer", "16-way BA", "Equal-genre BA"], rows), ""]
    lines += ["## Panel sensitivity", ""]
    for lang in ("en", "zh"):
        rows = []
        for layer in PRIMARY_LAYERS:
            for panel in PANEL_NAMES[1:]:
                value = results["probes"][lang][layer].get(panel)
                rows.append([layer, panel,
                             _fmt(value["balanced_accuracy"], 4) if value else "—"])
        lines += [f"**{lang.upper()}**", _table(["Layer", "Panel", "16-way BA"], rows), ""]
    lines += ["## Leave-one-genre-out", ""]
    rows = []
    for lang in ("en", "zh"):
        for layer in PRIMARY_LAYERS:
            value = results["logo"][lang][layer]
            rows.append([lang.upper(), layer, _fmt(value["equal_genre_ba"], 4),
                         _fmt(value["deployment_mix_ba"], 4)])
    lines += [_table(["Lang", "Layer", "Equal-genre BA", "Deployment-mix BA"], rows), ""]
    lines += ["## Six-pair cross-genre geometry", ""]
    rows = []
    for lang in ("en", "zh"):
        for layer in PRIMARY_LAYERS:
            for pair, value in results["cross_genre"][lang][layer].items():
                rows.append([lang.upper(), layer, pair, _fmt(value[0], 3),
                             _fmt(value[1], 4)])
    lines += [_table(["Lang", "Layer", "Genre pair", "Mantel r", "Holm p"], rows), ""]
    lines += ["## Cross-lingual transfer (strict, depth 42)", ""]
    rows = []
    for direction, entry in results["transfer"].items():
        value = entry["strict"]["mean_l42"]
        rows.append([direction, _fmt(value["balanced_accuracy"], 4),
                     _fmt(value["pvalue"], 4),
                     _fmt(results["transfer_holm"].get(direction), 4)])
    lines += [_table(["Direction", "BA", "Permutation p", "Holm p"], rows), ""]
    lines += ["## Cross-lingual adaptation (depth 42)", ""]
    rows = []
    for direction, entry in results["transfer"].items():
        for method in ("zscore", "coral"):
            value = entry["unsupervised_adapt"][method]["mean_l42"]
            rows.append([direction, f"unlabeled {method}", _fmt(value["balanced_accuracy"], 4),
                         _fmt(value["baseline_balanced_accuracy"], 4),
                         _fmt(value["pvalue"], 4)])
        value = entry["transductive"]["zscore"]["mean_l42"]
        rows.append([direction, "transductive", _fmt(value["balanced_accuracy"], 4),
                     _fmt(value["baseline_balanced_accuracy"], 4), _fmt(value["pvalue"], 4)])
    lines += [_table(["Direction", "Mode", "BA", "Matched strict BA", "p"], rows), ""]
    lines += ["## Room A ↔ Room B anchors", ""]
    rows = []
    for name, value in results["anchors"].items():
        if not isinstance(value, dict) or "r" not in value:
            continue
        rows.append([name, value["r"], value["p"], value["permutations"],
                     value.get("delta_r_vs_full")])
    lines += [_table(["Comparison", "Mantel r", "p", "Permutations", "Delta r"], rows), ""]
    controls = results["anchor_subsets"].get("EN 1B bare-size controls")
    if controls:
        lines += [f"Matched bare-size control subsets: r mean {_fmt(controls['r_mean'])}, "
                  f"95% range [{_fmt(controls['r_q025'])}, {_fmt(controls['r_q975'])}] "
                  f"over {controls['draws']} draws.", ""]
    lines += ["## Terra channel audit", ""]
    rows = []
    for lang in ("en", "zh"):
        for layer in PRIMARY_LAYERS:
            value = results["terra"][lang][layer]
            controls = value.get("size_matched") or {}
            rows.append([lang.upper(), layer, _fmt(value.get("auc"), 3),
                         _fmt(value.get("full", {}).get("terra_sol"), 3),
                         _fmt(value.get("bare", {}).get("terra_sol"), 3),
                         _fmt(value.get("bare", {}).get("terra_astra"), 3),
                         _fmt(controls.get("terra_sol_mean"), 3)])
    lines += [_table(["Lang", "Layer", "hi/lo AUC", "Terra-Sol full",
                      "Terra-Sol bare", "Terra-Astra bare",
                      "Terra-Sol control"], rows), ""]
    lines += ["## Headline pair AUCs", ""]
    rows = []
    for lang in ("en", "zh"):
        for layer in PRIMARY_LAYERS:
            for pair, value in results["pairwise"][lang][layer]["pairs"].items():
                rows.append([lang.upper(), layer, pair, _fmt(value["auc"], 3)])
    lines += [_table(["Lang", "Layer", "Pair", "Margin AUC"], rows), ""]
    lines += ["## Notes", "",
              "- Strict transfer never reads target statistics; adaptation reads only "
              "the independent unlabeled target fold.",
              "- Every reported distance is prompt-centered; every classifier is fitted "
              "inside its training split.",
              "- Permutation p-values are add-one upper-tail draws over frozen OOF scores.",
              ""]
    Path(path).write_text("\n".join(lines), encoding="utf-8")


# ------------------------------------------------------------------------ run

def _jsonable(value):
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return [_jsonable(item) for item in value.tolist()]
    if isinstance(value, np.generic):
        return _jsonable(value.item())
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    return str(value)


def run(args):
    fast = args.fast
    draws = 199 if fast else 9999
    anchor_subsets = 15 if fast else 1000
    controls = 15 if fast else 1000
    prompts = _load_prompts(args.prompts)
    genre_of = {prompt: row["genre"] for prompt, row in prompts.items()}
    fold_map, _ = analysis.stratified_prompt_folds(
        sorted(prompts), [genre_of[p] for p in sorted(prompts)], n_splits=5, seed=16150)
    fold_counts = {genre: Counter() for genre in sorted(set(genre_of.values()))}
    for prompt, genre in genre_of.items():
        fold_counts[genre][fold_map[prompt]] += 1

    nlp = None
    if any(row["genre"] for row in prompts.values()):
        import spacy

        nlp = spacy.load("en_core_web_sm")
    panels = {
        "en": _load_panel("en", args.en_jsonl, prompts, args.gemma_npz,
                          fold_map, fast, nlp),
        "zh": _load_panel("zh", args.zh_jsonl, prompts, args.gemma_npz,
                          fold_map, fast, nlp),
    }
    if panels["en"]["models"] != panels["zh"]["models"]:
        raise ValueError("The two language panels must share the same model set")
    masks = {lang: _prompt_masks(panels[lang], prompts) for lang in ("en", "zh")}
    common = {name: masks["en"][name] & masks["zh"][name] for name in PANEL_NAMES}

    results = {
        "validation": {
            "rows": {lang: len(panels[lang]["rows"]) for lang in ("en", "zh")},
            "models": panels["en"]["models"],
            "prompt_count": len(prompts),
            "folds": {"seed": 16150, "map": fold_map,
                      "per_genre": {genre: dict(sorted(counts.items()))
                                    for genre, counts in fold_counts.items()}},
        },
        "masks": {lang: {name: len(values) for name, values in masks[lang].items()}
                  for lang in ("en", "zh")},
        "mask_common": {name: len(values) for name, values in common.items()},
        "probes": {}, "logo": {}, "cross_genre": {}, "transfer": {},
        "transfer_holm": {}, "cross_lingual_geometry": {}, "anchors": {},
        "anchor_subsets": {}, "terra": {}, "pairwise": {},
        "length_only": {}, "length_residualized": {},
    }
    cache = {}
    extra_specs = {
        "0b": ("0b_typography", "0b_char"),
        "1A": ("1A_rhythm", "1A_parser"),
        "1B": ("1B_radar", "1B_opp_z", "1B_extended"),
        "3B_mean_l42": (*(f"3B_{view}" for view in HIDDEN_VIEWS), "3B_fused"),
    }

    print("[study2] Panels loaded and validated.", flush=True)
    for lang in ("en", "zh"):
        panel = panels[lang]
        results["probes"][lang] = {}
        for layer in PRIMARY_LAYERS:
            entries = {}
            for panel_name in PANEL_NAMES:
                if fast and panel_name not in ("full", "usable_prose"):
                    continue
                if len(masks[lang][panel_name]) < 2:
                    continue
                result = _probe(panel, layer, masks[lang][panel_name])
                entries[panel_name] = _summary(result)
                if panel_name == "full":
                    cache[lang, layer] = result
            results["probes"][lang][layer] = entries
        if not fast:
            for layer, specs in extra_specs.items():
                for spec in specs:
                    if spec == layer:
                        continue
                    result = _probe(panel, spec, masks[lang]["full"])
                    results["probes"][lang][spec] = {"full": _summary(result)}
        length_only = _probe_dense_length(panel)
        results["length_only"][lang] = {
            "balanced_accuracy": length_only.balanced_accuracy,
            "equal_genre_ba": length_only.equal_genre_ba,
        }
        results["length_residualized"][lang] = {}
        for spec in ("0b_typography", "1A_rhythm", "1B", "3B_mean_l42"):
            results["length_residualized"][lang][spec] = _residualized_probe(
                panel, spec, masks[lang]["full"])
        print(f"[study2] Standalone probes done for {lang.upper()}.", flush=True)

    for lang in ("en", "zh"):
        panel = panels[lang]
        results["logo"][lang] = {}
        for layer in PRIMARY_LAYERS:
            logo = analysis.leave_one_genre_out(
                _blocks(panel, layer), panel["labels"], panel["pids"], panel["genres"])
            results["logo"][lang][layer] = {
                "held_out_ba": logo.held_out_ba,
                "equal_genre_ba": logo.equal_genre_ba,
                "deployment_mix_ba": logo.deployment_mix_ba,
                "per_class_recall": logo.per_class_recall,
                "weighting": logo.weighting,
            }
        results["cross_genre"][lang] = {}
        for layer in PRIMARY_LAYERS:
            geoms = {}
            for genre in sorted(set(panel["genres"])):
                index = np.flatnonzero(panel["genres"] == genre)
                geoms[genre] = analysis.distance_geometry(
                    _geometry_features(panel, layer)[index],
                    panel["labels"][index], panel["pids"][index])
            comparisons = analysis.cross_genre_invariance(
                geoms, draws=draws, seed=16150)
            results["cross_genre"][lang][layer] = {
                f"{pair[0]} :: {pair[1]}": [value[0].correlation, value[1],
                                            value[0].pvalue, value[0].permutations]
                for pair, value in comparisons.items()}
        print(f"[study2] LOGO & cross-genre geometry done for {lang.upper()}.", flush=True)

    transfer_specs = ("radar", *[f"mean_l{depth}" for depth in DEPTHS])
    for direction, (src, tgt) in {"EN -> ZH": ("en", "zh"),
                                  "ZH -> EN": ("zh", "en")}.items():
        results["transfer"][direction] = {
            "strict": {}, "unsupervised_adapt": {}, "transductive": {}}
        for spec in transfer_specs:
            results["transfer"][direction]["strict"][spec] = _transfer(
                panels[src], panels[tgt], spec, mode="strict", adapt_method="zscore",
                draws=draws)
        for method in ("zscore", "coral"):
            results["transfer"][direction]["unsupervised_adapt"][method] = {
                spec: _transfer(panels[src], panels[tgt], spec,
                                mode="unsupervised_adapt", adapt_method=method,
                                draws=draws)
                for spec in transfer_specs}
        results["transfer"][direction]["transductive"]["zscore"] = {
            spec: _transfer(panels[src], panels[tgt], spec, mode="transductive",
                            adapt_method="zscore", draws=draws)
            for spec in transfer_specs}
        print(f"[study2] Cross-lingual transfer done for {direction}.", flush=True)
    primary = [results["transfer"][direction]["strict"]["mean_l42"]["pvalue"]
               for direction in ("EN -> ZH", "ZH -> EN")]
    adjusted = analysis.holm_bonferroni(primary)
    results["transfer_holm"] = dict(zip(("EN -> ZH", "ZH -> EN"),
                                        (float(value) for value in adjusted), strict=True))

    geometry_specs = ("0b", "1A", "1B", *[f"mean_l{depth}" for depth in DEPTHS])
    for spec in geometry_specs:
        results["cross_lingual_geometry"][spec] = _cross_geometry(
            panels["en"], panels["zh"], spec, draws)

    archive = args.study1_agg
    anchor_results = results["anchors"]
    en, zh = panels["en"], panels["zh"]
    anchor_results["EN 1B full 150"] = _anchor(
        en, "1B", masks["en"]["full"], archive, aliases=ALIASES, required=6)
    if masks["en"]["bare_terra"]:
        anchor_results["EN 1B bare Terra"] = _anchor(
            en, "1B", masks["en"]["bare_terra"], archive, aliases=ALIASES, required=6)
    expository = {prompt for prompt in masks["en"]["full"]
                  if genre_of[prompt] == "expository"}
    if expository:
        anchor_results["EN 1B expository"] = _anchor(
            en, "1B", expository, archive, aliases=ALIASES, required=6)
    anchor_results["EN 3B mean_l42 full"] = _anchor(
        en, "3B_mean_l42", masks["en"]["full"], archive, aliases=ALIASES, required=6)
    anchor_results["EN 1B five anchors (Qwen proxy omitted)"] = _anchor(
        en, "1B", masks["en"]["full"], archive, aliases={}, required=5,
        exclude=("qwen3.8-max-0902",))
    anchor_results["ZH 1B full"] = _anchor(
        zh, "1B", masks["zh"]["full"], archive, aliases=ALIASES, required=6)
    anchor_results["ZH 3B mean_l42 full"] = _anchor(
        zh, "3B_mean_l42", masks["zh"]["full"], archive, aliases=ALIASES, required=6)
    if masks["en"]["bare_terra"]:
        results["anchor_subsets"]["EN 1B bare-size controls"] = _anchor_subsets(
            en, "1B", masks["en"]["full"], masks["en"]["bare_terra"], archive,
            genre_of, anchor_subsets)
    primary_r = anchor_results["EN 1B full 150"]["r"]
    for name in ("EN 1B bare Terra", "EN 1B expository"):
        if name in anchor_results:
            anchor_results[name]["delta_r_vs_full"] = anchor_results[name]["r"] - primary_r
    if "EN 1B bare Terra" in anchor_results:
        results["anchor_subsets"]["EN 1B bare-size controls"]["delta_r_vs_full"] = (
            results["anchor_subsets"]["EN 1B bare-size controls"]["r_mean"] - primary_r)
    expected = {
        "usable_prose": {"en": 147, "zh": 119, "common": 117},
        "bare_terra": {"en": 91, "zh": 87, "common": 52},
        "fresh_only": {"en": 90, "zh": 100, "common": 90},
    }
    results["validation"]["expected_masks"] = expected
    results["validation"]["mask_matches_expected"] = {
        name: all(len(masks[lang][name]) == values[lang] for lang in ("en", "zh"))
        and len(common[name]) == values["common"]
        for name, values in expected.items()
    }
    print("[study2] Anchors done. Running Terra & pairwise audits...", flush=True)

    for lang in ("en", "zh"):
        panel = panels[lang]
        results["terra"][lang] = {}
        for layer in PRIMARY_LAYERS:
            results["terra"][lang][layer] = _terra(
                panel, layer, masks[lang], controls)
        results["pairwise"][lang] = {}
        for layer in PRIMARY_LAYERS:
            value = _pair_summary(panel, layer, cache[lang, layer].margins, cache)
            if value is not None:
                results["pairwise"][lang][layer] = value

    payload = _jsonable(results)
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False,
                   allow_nan=False) + "\n", encoding="utf-8")
    Path(args.out_md).parent.mkdir(parents=True, exist_ok=True)
    _write_report(args.out_md, payload)
    return payload


def _probe_dense_length(panel):
    return analysis.evaluate_linear_probe(
        [("dense", panel["units"][:, None])], panel["labels"], panel["pids"],
        panel["folds"], genres=panel["genres"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--en-jsonl", type=Path, default=ROOT / "data/study2_en.jsonl")
    parser.add_argument("--zh-jsonl", type=Path, default=ROOT / "data/study2_zh.jsonl")
    parser.add_argument("--prompts", type=Path,
                        default=ROOT / "data/study2_prompts_150.json")
    parser.add_argument("--study1-agg", type=Path,
                        default=ROOT / "data/study1_aggregate.json")
    parser.add_argument("--gemma-npz", type=Path,
                        default=ROOT / "data/study2_gemma_features.npz")
    parser.add_argument("--out-json", type=Path,
                        default=ROOT / "data/study2_results.json")
    parser.add_argument("--out-md", type=Path, default=ROOT / "docs/STUDY2_REPORT.md")
    parser.add_argument("--fast", action="store_true",
                        help="tiny deterministic smoke mode for synthetic fixtures")
    args = parser.parse_args(argv)
    run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())