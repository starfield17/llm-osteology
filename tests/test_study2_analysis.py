import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import spacy
from spacy.tokens import Doc

from osteology import analysis, syntax

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "data/study1_aggregate.json"
MODELS = (
    "qwen3.8-max-0902", "qwen3.8-27b", "qwen3.8-flash", "qwen4-max",
    "kimi-k3.1-pro", "deepseek-v4.1-flash", "kimi-k3", "qwen3.8-2.4t-a95b",
    "glm-5.3", "gpt-5.6-sol", "gpt-6-sol", "gpt-6.2-sol", "gpt-5.6-terra",
    "gpt-6-astra", "grok-4.7", "claude-haiku-5-5",
)
GENRES = (["expository"] * 8 + ["literary"] * 4 + ["argumentative"] * 4
          + ["narrative"] * 4)


def _anchor_fixture():
    room_a = json.loads(ARCHIVE.read_text(encoding="utf-8"))["shared_anchors"]
    names = list(room_a["models"])
    matrix = np.asarray(room_a["cosine_distances"], dtype=float)
    aliased = ["qwen3.8-max-0902" if name == "qwen3.8-max" else name for name in names]
    return names, aliased, matrix


def test_six_anchor_aliasing_and_missing_anchor_regression():
    names, aliased, matrix = _anchor_fixture()
    result = analysis.shared_anchor_mantel(
        aliased, 2 * matrix, ARCHIVE,
        aliases={"qwen3.8-max-0902": "qwen3.8-max"}, required_anchors=6)
    assert result.models == tuple(names)
    assert result.mantel.correlation == pytest.approx(1)
    assert result.mantel.exact and result.mantel.permutations == 720

    five_models = aliased[:-1]
    five = analysis.shared_anchor_mantel(
        five_models, 2 * matrix[:-1, :-1], ARCHIVE,
        aliases={"qwen3.8-max-0902": "qwen3.8-max"})
    assert len(five.models) == 5 and five.mantel.permutations == 120
    with pytest.raises(ValueError, match="at least 6"):
        analysis.shared_anchor_mantel(
            five_models, 2 * matrix[:-1, :-1], ARCHIVE,
            aliases={"qwen3.8-max-0902": "qwen3.8-max"}, required_anchors=6)
    with pytest.raises(ValueError, match="bijective"):
        analysis.shared_anchor_mantel(
            aliased, 2 * matrix, ARCHIVE,
            aliases={"qwen3.8-max-0902": "qwen3.8-max", "kimi-k3": "qwen3.8-max"},
            required_anchors=6)


def test_stratified_folds_are_balanced_and_deterministic():
    prompts = [f"p{index:03d}" for index in range(150)]
    genres = (["expository"] * 60 + ["literary"] * 30
              + ["argumentative"] * 30 + ["narrative"] * 30)
    order = np.random.default_rng(4).permutation(150)
    shuffled_prompts = [prompts[index] for index in order]
    shuffled_genres = [genres[index] for index in order]
    mapping, fold_ids = analysis.stratified_prompt_folds(shuffled_prompts, shuffled_genres)
    again, again_ids = analysis.stratified_prompt_folds(shuffled_prompts, shuffled_genres)
    assert mapping == again
    np.testing.assert_array_equal(fold_ids, again_ids)
    for genre in set(genres):
        held = [mapping[prompt] for prompt, value in zip(shuffled_prompts, shuffled_genres,
                                                        strict=True) if value == genre]
        counts = [held.count(fold) for fold in range(5)]
        assert counts == ([12] * 5 if genre == "expository" else [6] * 5)
    np.testing.assert_array_equal(
        fold_ids, [mapping[prompt] for prompt in shuffled_prompts])


def test_en_syntax_v2_is_sentence_bounded_and_lexical_free():
    nlp = spacy.blank("en")
    words = ["Owls", "watch", "mice", ".", "Bees", "visit", "flowers", "!"]
    doc = Doc(
        nlp.vocab, words=words, heads=[1, 1, 1, 1, 5, 5, 5, 5],
        deps=["nsubj", "ROOT", "dobj", "punct", "nsubj", "ROOT", "dobj", "punct"],
        pos=["NOUN", "VERB", "NOUN", "PUNCT", "NOUN", "VERB", "NOUN", "PUNCT"],
        sent_starts=[True, False, False, False, True, False, False, False])
    features = syntax.extract_en_syntax_v2("ignored", lambda _: doc)
    assert features["pos2:NOUN|VERB"] == pytest.approx(2 / 6)
    assert "pos2:PUNCT|NOUN" not in features
    assert features["dep:ROOT"] == pytest.approx(2 / 8)
    assert set(syntax.RHYTHM_COLUMNS).issubset(features)
    assert features["root_position_ratio"] == pytest.approx(1 / 3)
    assert all(word not in feature for word in ("Owls", "watch", "mice", ".")
               for feature in features)
    assert all(feature.startswith(("pos", "dep", "pos_dep_head"))
               or feature in syntax.RHYTHM_COLUMNS for feature in features)


def test_zh_boundary_rhythm_is_lexical_free_and_safe():
    first = syntax.extract_zh_boundary_rhythm("天、天，地。山！")
    second = syntax.extract_zh_boundary_rhythm("水、火，风。雨！")
    assert first == second
    assert tuple(first) == syntax.BOUNDARY_COLUMNS
    assert first["sentence_count"] == 2 and first["clause_count"] == 3
    assert syntax.extract_zh_boundary_rhythm("") == dict.fromkeys(
        syntax.BOUNDARY_COLUMNS, 0.0)
    assert syntax.extract_zh_boundary_rhythm("？！") == dict.fromkeys(
        syntax.BOUNDARY_COLUMNS, 0.0)
    assert syntax.extract_zh_boundary_rhythm(
        "A 3.14 ratio is useful. Next!")["sentence_count"] == 2
    assert syntax.extract_zh_boundary_rhythm("好！？")["sentence_count"] == 1
    assert all(np.isfinite(value) for value in first.values())


def _clustered_panel(prompts=20, models=("a", "b", "c", "d"), width=6, seed=0):
    rng = np.random.default_rng(seed)
    prompt_ids = [f"p{index}" for index in range(prompts)]
    genres = ["expository"] * (prompts // 2) + ["literary"] * (prompts - prompts // 2)
    centers = {model: rng.normal(size=width) for model in models}
    features, labels, prompt_rows, genre_rows = [], [], [], []
    for prompt, genre in zip(prompt_ids, genres, strict=True):
        for model in models:
            features.append(centers[model] + rng.normal(scale=.15, size=width))
            labels.append(model)
            prompt_rows.append(prompt)
            genre_rows.append(genre)
    mapping, _ = analysis.stratified_prompt_folds(prompt_ids, genres)
    folds = np.asarray([mapping[prompt] for prompt in prompt_rows])
    return (np.asarray(features), np.asarray(labels), np.asarray(prompt_rows),
            np.asarray(genre_rows), folds)


def test_leave_one_genre_out_uses_equal_training_genre_mass(monkeypatch):
    features, labels, prompts, genres, _ = _clustered_panel()
    observed = []
    original = analysis._fit_predict

    def recorder(blocks, labels, train, test, *, sample_weights=None, **kwargs):
        observed.append((train.copy(), sample_weights.copy()))
        return original(blocks, labels, train, test,
                        sample_weights=sample_weights, **kwargs)

    monkeypatch.setattr(analysis, "_fit_predict", recorder)
    result = analysis.leave_one_genre_out([("dense", features)], labels, prompts, genres)
    assert set(result.held_out_ba) == {"expository", "literary"}
    assert len(observed) == 2
    for train, weights in observed:
        training = weights[train]
        assert np.mean(training) == pytest.approx(1.0)
        masses = {genre: training[genres[train] == genre].sum()
                  for genre in set(genres[train])}
        assert len(set(np.round(list(masses.values()), 12))) == 1


def test_cross_lingual_strict_never_fits_target_statistics(monkeypatch):
    features, labels, prompts, _, folds = _clustered_panel(prompts=25)
    target = features * 1.7 + 9
    seen = []
    original = analysis.StandardScaler

    class Recorder(original):
        def fit(self, X, y=None, sample_weight=None):
            seen.append(np.array(X, copy=True))
            return super().fit(X, y, sample_weight)

    monkeypatch.setattr(analysis, "StandardScaler", Recorder)
    result = analysis.cross_lingual_transfer(
        features, labels, prompts, folds, target, labels, prompts, folds,
        mode="strict", perm_draws=19)
    assert result.mode == "strict" and result.permutations == 19
    assert len(seen) == len(np.unique(folds))
    for fold, fitted in zip(sorted(np.unique(folds)), seen, strict=True):
        np.testing.assert_array_equal(fitted, features[folds != fold])


def test_unsupervised_adaptation_formulas_and_modes():
    rng = np.random.default_rng(3)
    source = rng.normal(size=(40, 4))
    calibration = source[:15] * np.array([2.0, 3.0, .5, 1.5]) + np.array([1, -2, 4, 0])
    evaluate = source[15:25] * np.array([2.0, 3.0, .5, 1.5]) + np.array([1, -2, 4, 0])
    observed = analysis._adapt_features(source, calibration, evaluate, "zscore")
    expected = ((evaluate - calibration.mean(axis=0))
                / np.maximum(calibration.std(axis=0), 1e-6)
                * source.std(axis=0) + source.mean(axis=0))
    np.testing.assert_allclose(observed, expected)

    def covariance(values):
        centered = values - values.mean(axis=0)
        matrix = centered.T @ centered / max(len(values) - 1, 1)
        trace = np.trace(matrix)
        return .9 * matrix + .1 * trace / matrix.shape[0] * np.eye(matrix.shape[0])

    def power(matrix, exponent):
        values, vectors = np.linalg.eigh(matrix)
        return (vectors * np.maximum(values, 1e-6) ** exponent) @ vectors.T

    observed = analysis._adapt_features(source, calibration, evaluate, "coral")
    expected = ((evaluate - calibration.mean(axis=0))
                @ power(covariance(calibration), -.5)
                @ power(covariance(source), .5) + source.mean(axis=0))
    np.testing.assert_allclose(observed, expected)

    features, labels, prompts, _, folds = _clustered_panel(prompts=25)
    target = features * [1.6, .7, 2.1, 1.2, .9, 1.4] + [3, -4, 2, 1, 0, 5]
    zscore = analysis.cross_lingual_transfer(
        features, labels, prompts, folds, target, labels, prompts, folds,
        mode="unsupervised_adapt", adapt_method="zscore", perm_draws=19)
    coral = analysis.cross_lingual_transfer(
        features, labels, prompts, folds, target, labels, prompts, folds,
        mode="unsupervised_adapt", adapt_method="coral", perm_draws=19)
    for result in (zscore, coral):
        assert result.mode == "unsupervised_adapt"
        assert result.baseline_balanced_accuracy is not None
        assert result.baseline_pvalue is not None
    assert zscore.balanced_accuracy >= zscore.baseline_balanced_accuracy - 1e-12
    transductive = analysis.cross_lingual_transfer(
        features, labels, prompts, folds, target, labels, prompts, folds,
        mode="transductive", perm_draws=19)
    assert transductive.mode == "transductive"


def test_length_residualization_is_fitted_on_training_rows_only():
    rng = np.random.default_rng(11)
    units_train = rng.uniform(1, 100, size=30)
    units_test = rng.uniform(1, 100, size=8)
    length_train = np.log1p(units_train)
    length_test = np.log1p(units_test)
    design_train = np.column_stack((np.ones(30), length_train, length_train ** 2))
    design_test = np.column_stack((np.ones(8), length_test, length_test ** 2))
    coefficients = np.array([[2.0, -1.0], [3.0, .5], [-.7, 2.0]])
    train = design_train @ coefficients + rng.normal(scale=.01, size=(30, 2))
    test = design_test @ coefficients + rng.normal(scale=.01, size=(8, 2))

    left, right = analysis.length_residualize_block(train, units_train, test, units_test)
    expected_train = train - design_train @ np.linalg.lstsq(
        design_train, train, rcond=None)[0]
    expected_test = test - design_test @ np.linalg.lstsq(
        design_train, train, rcond=None)[0]
    np.testing.assert_allclose(left, expected_train)
    np.testing.assert_allclose(right, expected_test)
    changed_left, _ = analysis.length_residualize_block(
        train, units_train, test + 1000, units_test * 3)
    np.testing.assert_allclose(left, changed_left)


def test_probe_blocks_expose_margins_and_pair_auc():
    features, labels, prompts, genres, folds = _clustered_panel()
    rows = [{"model": model, "length": int(unit)}
            for model, unit in zip(labels, np.linspace(1, 8, len(labels)), strict=True)]
    texts = [f"{model} passage {index % 7}" for index, model in enumerate(labels)]
    blocks = [("dense", features), ("dict", rows), ("char_tfidf", texts)]
    result = analysis.evaluate_linear_probe(blocks, labels, prompts, folds, genres=genres)
    assert result.predictions.shape == labels.shape
    assert result.margins.shape == (len(labels), 4)
    assert np.isfinite(result.margins).all()
    assert set(result.fold_ids) == set(folds)
    assert result.balanced_accuracy > .5
    assert 0 <= result.pair_margin_auc("a", "b") <= 1
    assert result.equal_genre_ba == pytest.approx(
        np.mean(list(result.per_genre_ba.values())))
    observed, low, high = analysis.stratified_paired_prompt_bootstrap(
        prompts, genres, result.predictions == labels,
        result.predictions == labels, draws=40)
    assert observed == 0 and low <= observed <= high


def _write_fixture(root):
    prompts = []
    for index, genre in enumerate(GENRES):
        prompt_id = f"p{index:03d}"
        prompts.append({
            "prompt_id": prompt_id, "genre": genre,
            "topic_en": f"topic {index}", "topic_zh": f"主题 {index}",
            "prompt_en": f"Write about topic {index}.",
            "prompt_zh": f"写关于主题 {index}。",
        })
    (root / "prompts.json").write_text(json.dumps(prompts, ensure_ascii=False))
    rows = {"en": [], "zh": []}
    for lang in ("en", "zh"):
        for index, prompt in enumerate(prompts):
            for model in MODELS:
                if lang == "en":
                    text = (f"Model {model} answers topic {index} with a clear and "
                            "moderately long English paragraph about the subject, "
                            "its history, its consequences and several examples. "
                            "It also discusses causes, evidence, and competing "
                            "interpretations in careful detail for the reader.")
                else:
                    text = (f"模型{model}回答主题{index}，这是一段自然流畅的中文段落，"
                            "讨论主题的历史、影响以及若干具体例子，并给出清晰的总结。")
                rows[lang].append({
                    "prompt_id": prompt["prompt_id"], "genre": prompt["genre"],
                    "lang": lang, "model": model, "endpoint_type": "local",
                    "api_protocol": "local", "returned_model": model, "text": text,
                    "prompt_tokens": 100 + 20 * index, "completion_tokens": 30,
                    "reasoning_chars": 0, "latency_s": 0.0,
                    "enable_thinking": False, "seeded": index < 3,
                })
    for lang in ("en", "zh"):
        (root / f"{lang}.jsonl").write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows[lang]))
    rng = np.random.default_rng(13)
    payload = {"metadata": json.dumps({
        "schema": 2, "hidden_layers": [10, 21, 31, 42],
        "hidden_views": ["mean_l10", "mean_l21", "mean_l31", "mean_l42",
                         "high_l21", "high_l42", "low_l21"],
        "total_passages": len(rows["en"]) + len(rows["zh"]),
    })}
    for lang in ("en", "zh"):
        subset = rows[lang]
        payload[f"{lang}_prompt_id"] = np.asarray([row["prompt_id"] for row in subset])
        payload[f"{lang}_model"] = np.asarray([row["model"] for row in subset])
        payload[f"{lang}_genre"] = np.asarray([row["genre"] for row in subset])
        payload[f"{lang}_text_sha256"] = np.asarray([
            hashlib.sha256(row["text"].encode()).hexdigest() for row in subset])
        count = len(subset)
        payload[f"{lang}_radar"] = rng.normal(size=(count, 24)).astype(np.float32)
        payload[f"{lang}_extra_scalars"] = rng.normal(size=(count, 13)).astype(np.float32)
        payload[f"{lang}_role_scalars"] = rng.normal(size=(count, 20)).astype(np.float32)
        payload[f"{lang}_opp_z"] = rng.normal(size=(count, 5)).astype(np.float32)
        for name in ("opp_o", "opp_e", "opp_v"):
            payload[f"{lang}_{name}"] = rng.random((count, 5)).astype(np.float32)
        for view in ("mean_l10", "mean_l21", "mean_l31", "mean_l42",
                     "high_l21", "high_l42", "low_l21"):
            values = np.zeros((count, 6), dtype=np.float16)
            for row_index, row in enumerate(subset):
                values[row_index] = (MODELS.index(row["model"]) % 5) + rng.normal(
                    scale=.3, size=6)
            payload[f"{lang}_{view}"] = values
    np.savez_compressed(root / "features.npz", **payload)
    (root / "out.json").unlink(missing_ok=True)
    (root / "report.md").unlink(missing_ok=True)


def test_runner_fast_synthetic_end_to_end(tmp_path):
    _write_fixture(tmp_path)
    command = [
        sys.executable, str(ROOT / "scripts/run_study2_analysis.py"),
        "--en-jsonl", str(tmp_path / "en.jsonl"),
        "--zh-jsonl", str(tmp_path / "zh.jsonl"),
        "--prompts", str(tmp_path / "prompts.json"),
        "--study1-agg", str(ARCHIVE),
        "--gemma-npz", str(tmp_path / "features.npz"),
        "--out-json", str(tmp_path / "out.json"),
        "--out-md", str(tmp_path / "report.md"),
        "--fast",
    ]
    completed = subprocess.run(command, cwd=ROOT, check=True, capture_output=True, text=True)
    assert completed.returncode == 0, completed.stderr
    results = json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))
    assert results["validation"]["rows"] == {"en": 320, "zh": 320}
    assert results["masks"]["en"]["full"] == 20
    assert results["masks"]["en"]["usable_prose"] > 0
    assert results["anchors"]["EN 1B full 150"]["permutations"] == 720
    assert results["anchors"]["EN 1B five anchors (Qwen proxy omitted)"][
        "permutations"] == 120
    assert set(results["transfer"]) == {"EN -> ZH", "ZH -> EN"}
    assert results["transfer"]["EN -> ZH"]["strict"]["mean_l42"]["permutations"] == 199
    assert set(results["pairwise"]["en"]) == set(("0b", "1A", "1B", "3B_mean_l42"))
    report = (tmp_path / "report.md").read_text(encoding="utf-8")
    for forbidden in ("third_party_relay", "cloud_api", "dashscope", "bailian", "relay"):
        assert forbidden.lower() not in report.lower()
    assert "Room A" in report and "Cross-lingual transfer" in report