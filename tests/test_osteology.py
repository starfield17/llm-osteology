import json
from itertools import permutations
import hashlib
import math
from pathlib import Path
import signal
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.distance import squareform
import spacy
from spacy.tokens import Doc
import torch

from osteology import analysis, gemma_probe, syntax, typography
from scripts import colab_extract_gemma, run_colab_extract, sample_api, smoke_test_api

ROOT = Path(__file__).resolve().parents[1]


def test_english_typography_is_deterministic_and_passage_local():
    text = 'It’s fine, fine. Wait; really? "Go—now!"'
    first = typography.extract_typography(text, "en")
    typography.extract_typography("Another passage.", "en")
    assert typography.extract_typography(text, "en") == first
    assert first["word_count"] == 7
    assert first["han_char_count"] == 0
    assert first["sentence_count"] == 3
    assert first["sentence_length_mean"] == pytest.approx(7 / 3)
    assert first["sentence_length_std"] == pytest.approx(np.std([3, 2, 2]))
    assert first["lexical_diversity"] == pytest.approx(6 / 7)
    assert first["punctuation_per_1000"]["—"] == pytest.approx(1000 / 7)
    assert first["punctuation_per_1000"]['"'] == pytest.approx(2000 / 7)
    assert set(first["punctuation_per_1000"]) == set(typography.EN_PUNCTUATION)


def test_chinese_typography_and_empty_denominators():
    text = "“天、天”，地。𠀀——山！（山）"
    first = typography.extract_typography(text, "zh")
    typography.extract_typography("苹果？", "zh")
    assert typography.extract_typography(text, "zh") == first
    assert first["word_count"] == 0
    assert first["han_char_count"] == 6
    assert first["sentence_length_mean"] == 2
    assert first["sentence_length_std"] == pytest.approx(np.std([3, 2, 1]))
    assert first["lexical_diversity"] == pytest.approx(4 / 6)
    assert first["punctuation_per_1000"]["——"] == pytest.approx(1000 / 6)
    assert set(first["punctuation_per_1000"]) == set(typography.ZH_PUNCTUATION)
    assert not any(typography.extract_typography("？！", "zh")["punctuation_per_1000"].values())
    assert typography.extract_typography("A 3.14 ratio is useful.", "en")["sentence_count"] == 1
    with pytest.raises(ValueError, match="Language"):
        typography.extract_typography("text", "fr")


def test_syntax_uses_parse_structure_without_words_or_mark_identity():
    vocab = spacy.blank("en").vocab
    args = {"heads": [1, 1, 1, 1], "deps": ["nsubj", "ROOT", "dobj", "punct"],
            "pos": ["NOUN", "VERB", "NOUN", "PUNCT"]}
    first = Doc(vocab, words=["Owls", "watch", "mice", "."], **args)
    second = Doc(vocab, words=["Bees", "visit", "flowers", "!"], **args)
    full, positional, rhythm = syntax.extract_syntax("arbitrary", lambda _: first)
    assert (full, positional, rhythm) == syntax.extract_doc(second)
    assert full["dep_head:nsubj|VERB"] == 1
    assert full["pos2:NOUN|VERB"] == 1
    assert rhythm["sentence_length_mean"] == 4
    assert rhythm["arc_distance_mean"] == pytest.approx(4 / 3)
    assert rhythm["root_position_ratio"] == pytest.approx(1 / 3)
    assert all(not any(word in feature for word in ("Owls", "watch", "mice", ".", "!"))
               for feature in [*full, *positional])
    with pytest.raises(ValueError, match="dependency"):
        syntax.extract_syntax("an unparsed passage", spacy.blank("en"))


class TinyTokenizer:
    bos_token_id = 0
    eos_token_id = 3
    all_special_ids = [0, 3]

    def encode(self, text, *, add_special_tokens, truncation):
        assert add_special_tokens is False and truncation is False
        if text == ",":
            return [1]
        if text in ("synthetic", "中文"):
            return [1, 2]
        return [1, 2, 1]

    def decode(self, ids, *, clean_up_tokenization_spaces):
        assert clean_up_tokenization_spaces is False
        if len(ids) != 1:
            return "x" * len(ids)
        return {1: ",", 2: "word"}.get(ids[0], "x")


class ToyTokenizer:
    """Configurable tokenizer for controlled single-token and special-ID cases."""

    def __init__(self, tokens, forms=None, pieces=None, *, bos_token_id=0,
                 eos_token_id=9, fallback=(5, 6)):
        self.tokens = list(tokens)
        self.forms = dict(forms or {})
        self.pieces = dict(pieces or {})
        self.bos_token_id = bos_token_id
        self.eos_token_id = eos_token_id
        self.all_special_ids = [tid for tid in (bos_token_id, eos_token_id) if tid is not None]
        self.fallback = list(fallback)

    def encode(self, text, *, add_special_tokens, truncation):
        assert add_special_tokens is False and truncation is False
        if text == "__passage__":
            return list(self.tokens)
        if text in self.forms:
            return list(self.forms[text])
        return list(self.fallback)

    def decode(self, ids, *, clean_up_tokenization_spaces):
        assert clean_up_tokenization_spaces is False
        return "".join(self.pieces.get(tid, "x") for tid in ids)


class TinyModel(torch.nn.Module):
    device = torch.device("cpu")
    config = SimpleNamespace(text_config=SimpleNamespace(num_hidden_layers=4, max_position_embeddings=4))

    def forward(self, *, input_ids, attention_mask, use_cache, output_hidden_states, return_dict):
        assert input_ids.tolist() == [[0, 1, 2]]
        assert attention_mask.tolist() == [[1, 1, 1]]
        assert not use_cache and output_hidden_states and return_dict
        logits = torch.tensor([[[0, 2, 1, -1], [0, 1, 0, 2], [4, 2, 1, 0]]], dtype=torch.float32)
        base = torch.tensor([[[100.0, 100.0], [1.0, 5.0], [3.0, 9.0]]])
        return SimpleNamespace(logits=logits, hidden_states=tuple(base + n for n in range(5)))


class ToyModel(torch.nn.Module):
    """Toy causal model with explicit logits and optional hidden-state tensors."""

    device = torch.device("cpu")

    def __init__(self, layers, width, logits, states=None):
        super().__init__()
        self.config = SimpleNamespace(text_config=SimpleNamespace(
            num_hidden_layers=layers, max_position_embeddings=64))
        self.logits = logits
        self.states = states
        self.layers = layers
        self.width = width

    def forward(self, *, input_ids, attention_mask, use_cache, output_hidden_states, return_dict):
        assert not use_cache and output_hidden_states and return_dict
        n = input_ids.shape[1]
        states = self.states
        if states is None:
            states = tuple(torch.zeros(1, n, self.width) + layer
                           for layer in range(self.layers + 1))
        return SimpleNamespace(logits=self.logits, hidden_states=states)


def test_extractor_radar_trajectory_roles_and_hidden_pooling():
    assert gemma_probe.MODEL_ID == "google/gemma-4-E4B"
    assert gemma_probe.KAGGLE_ABLATION_EXCLUDED == (" only", " itself", " —")
    assert set(gemma_probe.UNIVERSAL_CANDIDATES).isdisjoint(gemma_probe.KAGGLE_ABLATION_EXCLUDED)
    assert {"only", "itself"}.isdisjoint(form.strip() for form in gemma_probe.UNIVERSAL_CANDIDATES)
    assert set(",;:—.?(").issubset(gemma_probe.UNIVERSAL_CANDIDATES)
    assert len(gemma_probe.RADAR) == len(set(gemma_probe.RADAR)) == 24
    assert gemma_probe.HIDDEN_DEPTHS == (10, 21, 31, 42)
    assert gemma_probe.HIDDEN_VIEWS == (
        "mean_l10", "mean_l21", "mean_l31", "mean_l42", "high_l21", "high_l42", "low_l21")
    assert len(gemma_probe.EXTRA_SCALARS) == 13
    assert len(gemma_probe.ROLE_SCALARS) == 20
    assert len(gemma_probe.ZH_UNIVERSAL_CANDIDATES) == 26
    assert gemma_probe.ZH_UNIVERSAL_CANDIDATES[:3] == ("，", "。", "；")
    tokenizer, model = TinyTokenizer(), TinyModel()
    en = gemma_probe.extract_passage_features("synthetic", tokenizer, model)
    zh = gemma_probe.extract_passage_features("中文", tokenizer, model, lang="zh")
    expected = {"radar", "extra_scalars", "role_scalars", *gemma_probe.HIDDEN_VIEWS,
                "opp_o", "opp_e", "opp_v", "opp_z", "candidate_forms", "candidate_ids",
                "candidate_dropped"}
    assert set(zh) == expected
    assert en["candidate_forms"] == (",",) and en["candidate_ids"] == (1,)
    assert zh["candidate_forms"] == () and zh["opp_z"].numel() == 0
    scores = np.array([[0, 2, 1, -1], [0, 1, 0, 2]], dtype=float)
    probs = np.exp(scores) / np.exp(scores).sum(axis=1, keepdims=True)
    actual_logp = np.log(probs[[0, 1], [1, 2]])
    entropy = -(probs * np.log(probs)).sum(axis=1)
    expected_z = (1 - probs[:, 1].sum()) / np.sqrt((probs[:, 1] * (1 - probs[:, 1])).sum() + 1e-6)
    radar = dict(zip(gemma_probe.RADAR, en["radar"].tolist(), strict=True))
    assert radar["n_tok"] == 2
    assert radar["bpc"] == pytest.approx(-actual_logp.sum() / (len("synthetic") * math.log(2)))
    assert radar["lp_mean"] == pytest.approx(actual_logp.mean())
    assert radar["lp_std"] == pytest.approx(actual_logp.std())
    assert radar["ent_mean"] == pytest.approx(entropy.mean())
    assert radar["logrank_mean"] == pytest.approx(math.log(3) / 2)
    assert radar["top1_rate"] == .5
    assert radar["lp_slope"] == pytest.approx(actual_logp[1] - actual_logp[0])
    np.testing.assert_allclose(en["opp_z"], [expected_z], rtol=1e-6)
    surprise = -actual_logp
    extra = dict(zip(gemma_probe.EXTRA_SCALARS, en["extra_scalars"].tolist(), strict=True))
    assert extra["ols_surprisal_slope"] == pytest.approx(surprise[1] - surprise[0])
    assert extra["ols_slope_valid"] == 1
    assert [extra["bin0_surp"], extra["bin1_surp"]] == pytest.approx(surprise.tolist())
    assert [extra["bin0_n"], extra["bin1_n"], extra["bin2_n"], extra["bin3_n"]] == [1, 1, 0, 0]
    assert extra["pool_k"] == 1 and extra["tie_count"] == 1 and extra["zero_var_count"] == 0
    roles = dict(zip(gemma_probe.ROLE_SCALARS, en["role_scalars"].tolist(), strict=True))
    assert roles["punct_count"] == roles["remainder_count"] == 1
    assert roles["punct_surp_mean"] == pytest.approx(surprise[0])
    assert roles["remainder_surp_mean"] == pytest.approx(surprise[1])
    assert roles["punct_low_overlap"] == 1 and roles["remainder_high_overlap"] == 1
    assert roles["function_count"] == roles["other_count"] == 0
    torch.testing.assert_close(en["mean_l10"], torch.tensor([3, 8], dtype=torch.float16))
    torch.testing.assert_close(en["mean_l21"], torch.tensor([4, 9], dtype=torch.float16))
    torch.testing.assert_close(en["mean_l31"], torch.tensor([5, 10], dtype=torch.float16))
    torch.testing.assert_close(en["mean_l42"], torch.tensor([6, 11], dtype=torch.float16))
    torch.testing.assert_close(en["low_l21"], torch.tensor([3, 7], dtype=torch.float16))
    torch.testing.assert_close(en["high_l21"], torch.tensor([5, 11], dtype=torch.float16))
    torch.testing.assert_close(en["high_l42"], torch.tensor([7, 13], dtype=torch.float16))
    for view in gemma_probe.HIDDEN_VIEWS:
        torch.testing.assert_close(en[view], zh[view])
    model.config.text_config.max_position_embeddings = 2
    with pytest.raises(ValueError, match="context window"):
        gemma_probe.extract_passage_features("synthetic", tokenizer, model)
    model.config.text_config.max_position_embeddings = 4


def test_seven_hidden_views_use_stable_rank_and_fp32_pools():
    n = 8
    states = tuple((torch.arange(n + 1, dtype=torch.float32) * .37 + layer * 1000).reshape(1, n + 1, 1)
                   for layer in range(43))
    logits = torch.zeros(1, n + 1, 3)
    logits[0, :n, 2] = torch.tensor([3, 3, 3, 2, 2, 1, 1, 1], dtype=torch.float32)
    tokenizer = ToyTokenizer([2] * n, forms={",": [1]}, pieces={1: ",", 2: "word"})
    model = ToyModel(42, 1, logits, states)
    features = gemma_probe.extract_passage_features("__passage__", tokenizer, model)
    passages = torch.arange(1, n + 1, dtype=torch.float32) * .37
    reference = {
        "mean_l10": 1000 * 10 + passages.mean(),
        "mean_l21": 1000 * 21 + passages.mean(),
        "mean_l31": 1000 * 31 + passages.mean(),
        "mean_l42": 1000 * 42 + passages.mean(),
        "high_l21": 1000 * 21 + torch.tensor([6, 7], dtype=torch.float32).mul(.37).mean(),
        "high_l42": 1000 * 42 + torch.tensor([6, 7], dtype=torch.float32).mul(.37).mean(),
        "low_l21": 1000 * 21 + torch.tensor([1, 2], dtype=torch.float32).mul(.37).mean(),
    }
    for view, expected in reference.items():
        torch.testing.assert_close(features[view], expected.to(torch.float16).reshape(1))
    flat = ToyModel(42, 1, torch.zeros(1, n + 1, 3), states)
    tied = gemma_probe.extract_passage_features("__passage__", tokenizer, flat)
    assert torch.equal(tied["high_l21"], tied["low_l21"])
    first = (1000 * 21 + torch.tensor([1, 2], dtype=torch.float32).mul(.37).mean()).to(torch.float16)
    torch.testing.assert_close(tied["high_l21"], first.reshape(1))


def test_singleton_passage_has_undefined_slope_and_coincident_pools():
    tokenizer = ToyTokenizer([2], forms={",": [1]}, pieces={1: ",", 2: "word"})
    logits = torch.tensor([[[0.0, 1.0, 0.0], [0.0, 0.0, 0.0]]], dtype=torch.float32)
    states = tuple(torch.full((1, 2, 1), float(layer)) for layer in range(5))
    model = ToyModel(4, 1, logits, states)
    features = gemma_probe.extract_passage_features("__passage__", tokenizer, model)
    extra = dict(zip(gemma_probe.EXTRA_SCALARS, features["extra_scalars"].tolist(), strict=True))
    assert extra["ols_surprisal_slope"] == 0 and extra["ols_slope_valid"] == 0
    assert [extra["bin0_n"], extra["bin1_n"], extra["bin2_n"], extra["bin3_n"]] == [1, 0, 0, 0]
    assert extra["pool_k"] == 1
    value = torch.tensor([2.0], dtype=torch.float16)
    torch.testing.assert_close(features["mean_l21"], value)
    torch.testing.assert_close(features["high_l21"], value)
    torch.testing.assert_close(features["low_l21"], value)


def test_token_statistics_counts_ties_and_zero_variance():
    stats, ties, zero = gemma_probe.token_statistics(
        torch.zeros(4, 5), torch.tensor([0, 1, 2, 3]), torch.tensor([0, 1]))
    assert ties == 4 and zero == 4
    np.testing.assert_allclose(stats[:, 1], math.log(5), rtol=1e-6)
    np.testing.assert_allclose(stats[:, 2], 0, atol=1e-12)
    scores = torch.tensor([[0.0, 1.0, 2.0], [3.0, 2.0, 1.0]])
    mixed, ties, zero = gemma_probe.token_statistics(scores, torch.tensor([2, 0]), torch.tensor([0]))
    assert ties == 0 and zero == 0
    assert mixed.shape == (2, 5)


def test_token_statistics_matches_distribution_and_handles_masked_logits():
    scores = torch.tensor([[0.0, 0.0, -torch.inf], [0.0, math.log(3.0), -torch.inf]])
    counts, ties, zero = gemma_probe.token_statistics(
        scores, torch.tensor([1, 0]), torch.tensor([1]))
    p = np.array([.25, .75])
    log_p = np.log(p)
    entropy = -p @ log_p
    expected = [[-math.log(2), math.log(2), 0, 1, .5],
                [math.log(.25), entropy, p @ (log_p + entropy)**2, 2, .75]]
    np.testing.assert_allclose(counts, expected, atol=1e-7)
    assert ties == 1 and zero == 1


def test_bilingual_opportunity_moments_are_float64_and_manifest_drops_are_reported():
    en_tokenizer = ToyTokenizer(
        [1, 2, 1],
        forms={" and": [1], " also": [5, 6], " or": [0], " but": [1], " yet": [3], ";": [2]},
        pieces={1: " and", 2: ";", 3: "!", 5: "a", 6: "n"})
    zh_tokenizer = ToyTokenizer(
        [7, 8, 7],
        forms={"，": [7], "。": [8], "；": [7], "：": [0], "、": [5, 6], "？": [3]},
        pieces={7: "，", 8: "。", 3: "?"})
    en_forms, en_ids, en_dropped = gemma_probe.candidate_manifest(en_tokenizer, "en")
    zh_forms, zh_ids, zh_dropped = gemma_probe.candidate_manifest(zh_tokenizer, "zh")
    assert (en_forms, en_ids) == ((" and", ";"), (1, 2))
    assert (zh_forms, zh_ids) == (("，", "。"), (7, 8))
    dropped = dict(en_dropped)
    assert dropped[" also"] == "non-single-token" and dropped[" or"] == "special-token"
    assert dropped[" but"] == "duplicate-id" and dropped[" yet"] == "non-reversible"
    assert dict(zh_dropped)["；"] == "duplicate-id"
    logits = torch.tensor([[[0.0, 1.0, 2.0, 0.0, -1.0, 0.5, 0.0, 1.5, -0.5, 0.0],
                            [1.0, 0.0, 0.0, 2.0, 0.0, -1.0, 0.5, 0.0, 1.0, 0.0],
                            [0.0, 0.0, 1.0, 0.0, 2.0, 0.0, -1.0, 0.0, 0.5, 1.0],
                            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]]],
                           dtype=torch.float32)
    model = ToyModel(4, 2, logits)
    for lang, tokenizer, targets, ids in (
            ("en", en_tokenizer, [1, 2, 1], en_ids),
            ("zh", zh_tokenizer, [7, 8, 7], zh_ids)):
        features = gemma_probe.extract_passage_features("__passage__", tokenizer, model, lang=lang)
        probabilities = torch.softmax(logits[0, :-1].double(), dim=1).numpy()
        observed = (np.asarray(targets)[:, None] == np.asarray(ids)).sum(axis=0).astype(float)
        expected = probabilities[:, ids].sum(axis=0)
        variance = (probabilities[:, ids] * (1 - probabilities[:, ids])).sum(axis=0)
        z = (observed - expected) / np.sqrt(variance + 1e-6)
        np.testing.assert_allclose(features["opp_o"], observed, rtol=1e-6)
        np.testing.assert_allclose(features["opp_e"], expected, rtol=1e-6)
        np.testing.assert_allclose(features["opp_v"], variance, rtol=1e-6)
        np.testing.assert_allclose(features["opp_z"], z, rtol=1e-6)
        assert features["candidate_forms"] == (en_forms if lang == "en" else zh_forms)


def test_extractor_rejects_interior_specials_and_missing_bos():
    model = ToyModel(4, 1, torch.zeros(1, 2, 3))
    interior = ToyTokenizer([1, 0], forms={",": [1]}, pieces={1: ","})
    with pytest.raises(ValueError, match="interior special"):
        gemma_probe.extract_passage_features("__passage__", interior, model)
    missing = ToyTokenizer([1], forms={",": [1]}, pieces={1: ","}, bos_token_id=None)
    with pytest.raises(ValueError, match="BOS"):
        gemma_probe.extract_passage_features("__passage__", missing, model)


def test_within_study_scaler_and_row_order_invariance():
    styles = np.array([[2, 0, 1], [0, 2, 2], [-2, -1, 4]], dtype=float)
    topics = np.array([[9, 6, -2], [6, 3, 10], [4, 1, 2], [-2, 0, -3]])
    values = (topics[:, None, :] + styles[None, :, :]).reshape(-1, 3)
    prompts = np.repeat(["p0", "p1", "p2", "p3"], 3)
    models = np.tile(["a", "b", "c"], 4)
    raw = analysis.distance_geometry(values, models, prompts)
    order = np.random.default_rng(8).permutation(len(values))
    changed = analysis.distance_geometry((values * [2, 8, 3] + [39, -80, 2])[order],
                                         models[order], prompts[order])
    assert raw.models == changed.models == ("a", "b", "c")
    np.testing.assert_allclose(raw.prompt_centered, changed.prompt_centered, atol=1e-12)
    assert not np.allclose(raw.raw, changed.raw)
    assert not np.allclose(raw.raw, raw.prompt_centered)
    with pytest.raises(ValueError, match="one feature row"):
        analysis.distance_geometry(values[:-1], models[:-1], prompts[:-1])


def test_metric_mds_and_stress():
    distances = np.array([[0, 3, 4], [3, 0, 5], [4, 5, 0]], dtype=float)
    coordinates, stress = analysis.metric_mds(distances)
    reconstructed = np.linalg.norm(coordinates[:, None] - coordinates[None, :], axis=2)
    np.testing.assert_allclose(reconstructed, distances, atol=.001)
    assert 0 <= stress < .0001


def test_exact_mantel_matches_enumeration_and_holm():
    first = squareform([1., 3., 4., 2., 8., 7.])
    second = squareform([3., 4., 1., 2., 7., 8.])
    result = analysis.mantel_test(first, second)
    i, j = np.triu_indices(4, 1)
    observed = np.corrcoef(first[i, j], second[i, j])[0, 1]
    null = [np.corrcoef(first[i, j], second[list(p)][:, list(p)][i, j])[0, 1]
            for p in permutations(range(4))]
    assert result.exact and result.permutations == 24
    assert result.correlation == pytest.approx(observed)
    assert result.pvalue == pytest.approx(np.mean(np.abs(null) >= abs(observed) - 1e-12))
    assert analysis.mantel_test(first, 3 * second).correlation == pytest.approx(result.correlation)
    np.testing.assert_allclose(analysis.holm_bonferroni([.04, .01, .03]), [.06, .03, .06])
    rng = np.random.default_rng(8)
    ten = squareform(rng.uniform(size=45))
    with pytest.raises(ValueError, match="Monte Carlo"):
        analysis.mantel_test(ten, ten)
    sample = analysis.mantel_test(ten, ten, draws=49)
    assert not sample.exact and sample.permutations == 49 and sample.pvalue >= 1 / 50


def test_shared_anchor_and_cross_genre_mantel():
    archive = ROOT / "data/study1_aggregate.json"
    room_a = json.loads(archive.read_text())["shared_anchors"]
    order = [4, 2, 1, 0, 5, 3]
    matrix = np.array(room_a["cosine_distances"])
    models = tuple(room_a["models"][i] for i in order)
    room_b = 2 * matrix[np.ix_(order, order)]
    result = analysis.shared_anchor_mantel(models, room_b, archive)
    assert result.models == tuple(room_a["models"])
    assert result.mantel.correlation == pytest.approx(1)
    assert result.mantel.exact and result.mantel.permutations == 720
    five = analysis.shared_anchor_mantel(models[:-1], room_b[:-1, :-1], archive)
    assert five.mantel.permutations == 120
    geography = {
        "one": analysis.DistanceGeometry(tuple(room_a["models"]), matrix, matrix),
        "two": analysis.DistanceGeometry(models, room_b, room_b),
    }
    comparisons = analysis.cross_genre_invariance(geography)
    assert comparisons["one", "two"] == (result.mantel, result.mantel.pvalue)


def test_paired_prompt_bootstrap_preserves_both_sides_and_all_models():
    first = np.arange(15).reshape(5, 3)
    second = first + 2
    observed = analysis.paired_prompt_bootstrap(first, second, lambda a, b: (b - a).mean(), draws=40)
    assert observed == (2, 2, 2)


@pytest.mark.parametrize("method", ["ridge", "logistic"])
def test_group_folds_fit_scalers_on_training_rows_only(monkeypatch, method):
    prompts = np.repeat([f"prompt{i}" for i in range(10)], 3)
    models = np.tile(["a", "b", "c"], 10)
    values = np.column_stack((np.tile(np.eye(3), (10, 1)), np.arange(30)**2))
    seen = []

    class TrainOnlyScaler(analysis.StandardScaler):
        def fit(self, X, y=None, sample_weight=None):
            seen.append(np.array(X))
            return super().fit(X, y, sample_weight)

    monkeypatch.setattr(analysis, "StandardScaler", TrainOnlyScaler)
    folds = analysis.grouped_separability(values, models, prompts, method=method)
    assert len(seen) == 5 and set(folds.fold_ids) == set(range(5))
    for fold, inputs in enumerate(seen):
        training = folds.fold_ids != fold
        assert set(prompts[training]).isdisjoint(prompts[~training])
        np.testing.assert_array_equal(inputs, values[training])
    assert folds.balanced_accuracy == 1


def test_sparse_syntax_vocabulary_excludes_validation_prompt(monkeypatch):
    prompts = np.repeat([f"p{i}" for i in range(5)], 2)
    models = np.tile(["a", "b"], 5)
    rows = [{f"prompt_{p}": 1, f"model_{m}": 1} for m, p in zip(models, prompts, strict=True)]
    seen = []

    class TrainOnlyVectorizer(analysis.DictVectorizer):
        def fit_transform(self, X, y=None):
            result = super().fit_transform(X, y)
            seen.append(set(self.feature_names_))
            return result

    monkeypatch.setattr(analysis, "DictVectorizer", TrainOnlyVectorizer)
    folds = analysis.grouped_separability(rows, models, prompts)
    for fold, names in enumerate(seen):
        assert names.isdisjoint(f"prompt_{p}" for p in prompts[folds.fold_ids == fold])
    assert folds.balanced_accuracy == 1


@pytest.fixture
def staged_colab(tmp_path, monkeypatch):
    monkeypatch.setattr(run_colab_extract, "WORK", tmp_path / "work")
    path = tmp_path / "records.jsonl"
    row = {"prompt_id": "p1", "model": "model-a", "lang": "en", "text": "Custom synthetic text."}
    path.write_text(json.dumps(row) + "\n")
    monkeypatch.setattr(run_colab_extract.time, "sleep", lambda _: None)
    return path, tmp_path / "features.npz"


@pytest.mark.parametrize("mode", ["success", "transfer_failure", "allocate_failure", "interrupt", "fallback"])
def test_colab_releases_on_all_allocation_paths(monkeypatch, staged_colab, mode):
    incoming, output = staged_colab
    calls = []
    active = False

    def invoke(*args, **kwargs):
        nonlocal active
        calls.append(args)
        match args[0]:
            case "new":
                active = True
                if mode == "allocate_failure":
                    raise run_colab_extract.ColabError("lost allocation response")
                if mode == "fallback" and args[2] == "A100":
                    raise run_colab_extract.ColabError("Colab new exited 1 HTTP 503")
            case "stop":
                assert signal.getsignal(signal.SIGINT) == signal.SIG_IGN
                assert signal.getsignal(signal.SIGTERM) == signal.SIG_IGN
                active = False
            case "sessions":
                return "active" if active else run_colab_extract.NO_SESSIONS
            case "usage":
                return "\n".join((f"Active assignments: {int(active)}",
                                  "Current balance: 5.00 compute units", "Usage rate: 10.00/hr"))
        return ""

    def transfer(input_path, partial, rows, digest, gpu, deadline):
        assert input_path == incoming and active
        partial.write_bytes(b"verified fixture")
        if mode == "transfer_failure":
            raise ValueError("broken download")
        if mode == "interrupt":
            raise KeyboardInterrupt

    monkeypatch.setattr(run_colab_extract, "colab", invoke)
    monkeypatch.setattr(run_colab_extract, "transfer", transfer)
    failure = {"transfer_failure": ValueError, "allocate_failure": run_colab_extract.ColabError,
               "interrupt": KeyboardInterrupt}.get(mode)
    if failure:
        with pytest.raises(failure):
            run_colab_extract.run(incoming, output)
        assert not output.exists()
    else:
        run_colab_extract.run(incoming, output)
        assert output.read_bytes() == b"verified fixture"
    assert not active and not output.with_name(output.name + ".download").exists()
    assert [call[0] for call in calls[-3:]] == ["stop", "sessions", "usage"]
    allocations = [call[2] for call in calls if call[0] == "new"]
    assert allocations == (["A100", "L4"] if mode == "fallback" else ["A100"])
    state = json.loads((run_colab_extract.WORK / "budget.json").read_text())
    assert state == {"spent": "0", "active": None}


def test_colab_release_requires_both_checks_and_four_attempts(staged_colab, monkeypatch):
    calls = []

    def invoke(command, *args, **kwargs):
        calls.append(command)
        if command == "sessions":
            return run_colab_extract.NO_SESSIONS
        if command == "usage":
            return "Active assignments: 1\nCurrent balance: 2.00 compute units"
        return ""

    monkeypatch.setattr(run_colab_extract, "colab", invoke)
    with pytest.raises(run_colab_extract.ColabError, match="four attempts"):
        run_colab_extract.release(("some-owned-id", "A100"))
    assert calls.count("stop") == calls.count("reconcile-owned-allocation") == 4


def test_colab_budget_blocks_allocation(staged_colab, monkeypatch):
    incoming, output = staged_colab
    run_colab_extract.WORK.mkdir()
    run_colab_extract.save_state({"spent": "2.90", "active": None})
    calls = []
    monkeypatch.setattr(run_colab_extract, "account", lambda: (True, run_colab_extract.Decimal("20")))
    monkeypatch.setattr(run_colab_extract, "colab", lambda *args, **kwargs: calls.append(args))
    with pytest.raises(run_colab_extract.ColabError, match="Insufficient CU"):
        run_colab_extract.run(incoming, output)
    assert not calls


def test_worker_mixed_languages_validate_archive_and_crc(tmp_path, monkeypatch):
    path = tmp_path / "bilingual.jsonl"
    rows = [
        dict(prompt_id="p", model="test-author", lang="en", genre="narrative", text="synthetic"),
        dict(prompt_id="p", model="test-author", lang="zh", text="中文"),
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    monkeypatch.setattr(colab_extract_gemma, "verify_gpu", lambda gpu: None)
    config = SimpleNamespace(num_hidden_layers=42, hidden_size=2560)
    model = SimpleNamespace(config=SimpleNamespace(text_config=config))
    tokenizer = TinyTokenizer()
    monkeypatch.setattr(colab_extract_gemma, "load_reference", lambda: (tokenizer, model))
    seen = []

    def fake_extract(text, tokenizer, model, *, lang, candidates=None):
        seen.append((lang, text))
        if candidates is None:
            candidates = gemma_probe.candidate_manifest(tokenizer, lang)
        forms, ids, dropped = candidates
        result = {
            "radar": torch.ones(len(gemma_probe.RADAR)),
            "extra_scalars": torch.ones(len(gemma_probe.EXTRA_SCALARS)),
            "role_scalars": torch.ones(len(gemma_probe.ROLE_SCALARS)),
            **{view: torch.ones(2560, dtype=torch.float16) for view in gemma_probe.HIDDEN_VIEWS},
            **{name: torch.zeros(len(forms)) for name in ("opp_z", "opp_o", "opp_e", "opp_v")},
            "candidate_forms": forms, "candidate_ids": ids, "candidate_dropped": dropped,
        }
        return result

    monkeypatch.setattr(colab_extract_gemma, "extract_passage_features", fake_extract)
    archive = tmp_path / "features.npz"
    colab_extract_gemma.extract(path, archive, "L4")
    parsed, digest = colab_extract_gemma.read_input(path)
    colab_extract_gemma.validate_archive(archive, parsed, digest, "L4")
    assert seen == [("en", "synthetic"), ("zh", "中文")]
    with np.load(archive, allow_pickle=False) as data:
        metadata = json.loads(data["metadata"].item())
        assert metadata["schema"] == 2
        assert metadata["hidden_layers"] == [10, 21, 31, 42]
        assert metadata["hidden_views"] == list(gemma_probe.HIDDEN_VIEWS)
        assert metadata["total_passages"] == 2
        assert metadata["en_candidate_forms"] == [","]
        assert metadata["zh_candidate_forms"] == []
        assert data["en_extra_scalars"].shape == (1, 13)
        assert data["zh_role_scalars"].shape == (1, 20)
        assert list(data["en_genre"]) == ["narrative"] and list(data["zh_genre"]) == ["unknown"]
        assert data["en_text_sha256"][0] == hashlib.sha256(b"synthetic").hexdigest()
    with pytest.raises(ValueError, match="metadata"):
        colab_extract_gemma.validate_archive(archive, parsed, digest, "A100")
    from zipfile import ZipFile
    with ZipFile(archive) as zipped:
        crc_offset = zipped.start_dir + 16  # CRC field of the first central directory entry.
    with archive.open("r+b") as stream:
        stream.seek(crc_offset)
        original = stream.read(1)
        stream.seek(crc_offset)
        stream.write(bytes([original[0] ^ 255]))
    with pytest.raises(ValueError, match="CRC"):
        colab_extract_gemma.validate_archive(archive, parsed, digest)


def test_worker_rejects_judge_family(tmp_path):
    path = tmp_path / "invalid.jsonl"
    path.write_text(json.dumps(dict(prompt_id="p", lang="en", model="google/gemma-4-E4B", text="Test.")))
    with pytest.raises(ValueError, match="outside the Gemma"):
        colab_extract_gemma.read_input(path)


def test_sampler_separates_answer_and_reasoning_and_resumes(tmp_path, monkeypatch):
    output = tmp_path / "samples.jsonl"
    prompts = tmp_path / "prompts.json"
    prompts.write_text(json.dumps([{"prompt_id": "p1", "text": "First."}, {"prompt_id": "p2", "text": "Second."}]))
    args = SimpleNamespace(prompts=prompts, lang="en", output=output, models=["test"],
                           thinking_models=["test"], disable_other_thinking=False,
                           base_url="https://example.invalid/v1", key_file=None, max_workers=2)
    calls = []

    class FakeClient:
        def __init__(self, *_):
            pass

        def complete(self, model, prompt, *, thinking):
            assert thinking is True
            calls.append(prompt)
            text = "" if prompt == "Second." and calls.count(prompt) == 1 else "Visible text."
            return dict(text=text, reasoning_chars=8, finish_reason="stop")

    monkeypatch.setattr(sample_api, "Client", FakeClient)
    assert sample_api.run(args) == 1
    assert len(sample_api.read_samples(output)) == 1
    assert sample_api.run(args) == 0
    assert sample_api.run(args) == 0
    assert calls.count("First.") == 1 and calls.count("Second.") == 2
    assert all(row["text"] == "Visible text." and row["reasoning_chars"] == 8
               for row in sample_api.read_samples(output).values())


def test_smoke_sends_only_a_single_user_message_and_reports_safe_fields(tmp_path, monkeypatch, capsys):
    fake_key = tmp_path / "secret"
    fake_key.write_text("synthetic-credential")
    response = {
        "choices": [{"message": {"content": None, "reasoning_content": "private reasoning"},
                     "finish_reason": "length"}],
        "usage": {"completion_tokens": 1},
    }

    class Opener:
        def open(self, request, *, timeout):
            from io import BytesIO
            assert json.loads(request.data) == {
                "model": "test", "messages": [{"role": "user", "content": "Reply with one word: Ready."}],
                "enable_thinking": True, "max_tokens": 1,
            }
            return BytesIO(json.dumps(response).encode())

    monkeypatch.setattr(sample_api, "build_opener", lambda _: Opener())
    client = sample_api.Client("https://example.invalid/v1", fake_key)
    assert smoke_test_api.smoke(client, "test", thinking=True) is None
    written = capsys.readouterr().out
    assert "HTTP 200 content_chars=0 reasoning_chars=17 completion_tokens=1 finish=length" in written
    assert "synthetic-credential" not in written
    assert "private reasoning" not in written


def test_archived_aggregates_and_seed_inventory():
    data = ROOT / "data"
    aggregate = json.loads((data / "study1_aggregate.json").read_text())
    models = aggregate["models"]
    matrix = np.asarray(aggregate["stage1b"]["cosine_distances"])
    assert len(models) == len(set(models)) == 18 and matrix.shape == (18, 18)
    np.testing.assert_allclose(matrix, matrix.T, atol=1e-12)
    np.testing.assert_array_equal(matrix.diagonal(), np.zeros(18))
    assert set(aggregate["typography"]["per_model"]) == set(models)
    assert sum(row["passages"] for row in aggregate["typography"]["per_model"].values()) == 2699
    sub = aggregate["shared_anchors"]
    index = [models.index(model) for model in sub["models"]]
    np.testing.assert_array_equal(matrix[np.ix_(index, index)], sub["cosine_distances"])
    prompts = json.loads((data / "seed_expository_prompts.json").read_text())
    assert len(prompts) == 150 and sum(bool(r.get("topic_zh")) for r in prompts) == 50
    assert all(set(row) <= {"prompt_id", "topic_en", "topic_zh"} for row in prompts)
    for lang, count in (("en", 1050), ("zh", 350)):
        rows = sample_api.read_samples(data / f"pilot_expository_{lang}.jsonl")
        assert len(rows) == count and {r["lang"] for r in rows.values()} == {lang}
    assert (ROOT / "figures/study1_18model_centroid_matrix.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


def test_repository_hygiene():
    key_paths = (Path.home() / ".cache/study2_cloud.key", Path.home() / ".cache/huggingface/token")
    values = tuple(value for path in key_paths if path.is_file() and (value := path.read_bytes().strip()))
    for path in ROOT.rglob("*"):
        assert path.name.lower() not in {"train.csv", "test.csv"}, "Raw competition CSV in checkout"
        if values and path.is_file():
            content = path.read_bytes()
            if any(value in content for value in values):
                pytest.fail("Credential bytes found in checkout", pytrace=False)

    if values and (ROOT / ".git").exists():
        objects = subprocess.run(
            ["git", "cat-file", "--batch-all-objects", "--batch"],
            cwd=ROOT, check=True, capture_output=True,
        )
        if any(value in objects.stdout for value in values):
            pytest.fail("Credential bytes found in local Git objects", pytrace=False)
