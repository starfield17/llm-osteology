"""Study-local geometry, prompt-blocked evaluation and matrix-level alignment."""

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from itertools import combinations, islice, permutations
import json
import math

import numpy as np
from scipy import sparse
from scipy.spatial.distance import pdist
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer
from sklearn.manifold import MDS
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.svm import LinearSVC


@dataclass(frozen=True)
class DistanceGeometry:
    models: tuple[str, ...]
    raw: np.ndarray
    prompt_centered: np.ndarray


@dataclass(frozen=True)
class MantelResult:
    correlation: float
    pvalue: float
    permutations: int
    exact: bool


@dataclass(frozen=True)
class AnchorAlignment:
    models: tuple[str, ...]
    mantel: MantelResult


@dataclass(frozen=True)
class Separability:
    predictions: np.ndarray
    fold_ids: np.ndarray
    balanced_accuracy: float


def _matched_panel(features, models, prompt_ids):
    features = np.asarray(features, dtype=float)
    if (features.ndim != 2 or not features.size or not np.isfinite(features).all()
            or len(features) != len(models) or len(features) != len(prompt_ids)):
        raise ValueError("Feature rows, models and prompt IDs must be aligned and finite")
    model_names = tuple(sorted(set(models)))
    prompt_names = tuple(sorted(set(prompt_ids)))
    model_index = {name: index for index, name in enumerate(model_names)}
    prompt_index = {name: index for index, name in enumerate(prompt_names)}
    keys = [(prompt_index[p], model_index[m]) for m, p in zip(models, prompt_ids, strict=True)]
    if len(set(keys)) != len(features) or len(features) != len(model_names) * len(prompt_names):
        raise ValueError("Expected exactly one feature row per model and prompt")
    aligned = np.empty((len(prompt_names), len(model_names), features.shape[1]))
    aligned[tuple(zip(*keys, strict=True))] = features
    return model_names, aligned


def _cosine_matrix(centroids):
    norms = np.linalg.norm(centroids, axis=1)
    if np.any(norms <= np.finfo(float).eps):
        raise ValueError("Cosine distance requires nonzero model centroids")
    unit = centroids / norms[:, None]
    result = np.clip(1 - unit @ unit.T, 0, 2)
    np.fill_diagonal(result, 0)
    return result


def distance_geometry(features, models, prompt_ids, *, standardize=True):
    """Compare raw and prompt-centered centroids from a matched Study 2 panel.

    Raw cosine uses the original features and their original origin. The
    centered view removes each prompt's across-model mean and by default
    expresses each axis in Study 2 standard deviations.
    """
    names, panel = _matched_panel(features, models, prompt_ids)
    centered = panel - panel.mean(axis=1, keepdims=True)
    if standardize:
        scaler = StandardScaler().fit(panel.reshape(-1, panel.shape[-1]))
        centered /= scaler.scale_
    return DistanceGeometry(names, _cosine_matrix(panel.mean(axis=0)),
                            _cosine_matrix(centered.mean(axis=0)))


def _distance_matrix(values):
    values = np.asarray(values, dtype=float)
    if (values.ndim != 2 or values.shape[0] != values.shape[1] or len(values) < 2
            or not np.isfinite(values).all() or not np.allclose(values, values.T, rtol=0, atol=1e-10)
            or not np.allclose(values.diagonal(), 0, rtol=0, atol=1e-10) or (values < 0).any()):
        raise ValueError("Expected a finite symmetric distance matrix with a zero diagonal")
    return values


def metric_mds(distances, *, seed=0):
    """Return two-dimensional metric MDS coordinates and Kruskal Stress-1."""
    distances = _distance_matrix(distances)
    upper = np.triu_indices(len(distances), 1)
    target = distances[upper]
    if not target.any():
        return np.zeros((len(distances), 2)), 0.0
    embedding = MDS(n_components=2, metric="precomputed", metric_mds=True, init="random",
                    n_init=8, max_iter=1000, eps=1e-9, random_state=seed).fit_transform(distances)
    embedded = pdist(embedding)
    stress = np.linalg.norm(embedded - target) / np.linalg.norm(embedded)
    return embedding, float(stress)


def mantel_test(first, second, *, draws=None, seed=0):
    """Two-sided Pearson Mantel test using joint row and column label permutations.

    Exhaustive through nine models. For larger panels, give a Monte Carlo draw
    count explicitly. Every exhaustive labeling, including the identity, counts.
    """
    first, second = map(_distance_matrix, (first, second))
    n = len(first)
    if first.shape != second.shape or n < 3:
        raise ValueError("Mantel requires matched matrices with at least three models")
    if draws is None and n > 9:
        raise ValueError("Exact enumeration is limited to nine models. Specify Monte Carlo draws.")
    if draws is not None and (type(draws) is not int or draws < 1):
        raise ValueError("Draws must be a positive integer")
    i, j = np.triu_indices(n, 1)

    def normalize(values):
        centered = values - values.mean()
        norm = np.linalg.norm(centered)
        if not norm:
            raise ValueError("Mantel correlation is undefined for a constant distance profile")
        return centered / norm

    a = normalize(first[i, j])
    b = np.zeros_like(second)
    b[i, j] = b[j, i] = normalize(second[i, j])
    observed = float(np.clip(a @ b[i, j], -1, 1))
    rng = np.random.default_rng(seed)
    labels = permutations(range(n)) if draws is None else (rng.permutation(n) for _ in range(draws))
    extreme = 0
    while batch := list(islice(labels, 2048)):
        mapped = np.asarray(batch)
        stats = b[mapped[:, i], mapped[:, j]] @ a
        extreme += int(np.count_nonzero(abs(stats) >= abs(observed) - 1e-12))
    if draws is None:
        count = math.factorial(n)
        return MantelResult(observed, extreme / count, count, True)
    return MantelResult(observed, (extreme + 1) / (draws + 1), draws, False)


def holm_bonferroni(pvalues):
    """Return Holm-adjusted p-values in input order."""
    pvalues = np.asarray(pvalues, dtype=float)
    if pvalues.ndim != 1 or not np.isfinite(pvalues).all() or np.any((pvalues < 0) | (pvalues > 1)):
        raise ValueError("Expected one-dimensional p-values in [0, 1]")
    order = np.argsort(pvalues, kind="stable")
    adjusted = np.empty_like(pvalues)
    adjusted[order] = np.minimum(1, np.maximum.accumulate(pvalues[order] * np.arange(len(order), 0, -1)))
    return adjusted


def paired_prompt_bootstrap(first, second, statistic, *, draws=5000, confidence=.95, seed=0):
    """Return the observed statistic and percentile interval using matched prompt draws.

    Axes after the first retain each prompt's entire model panel. The statistic
    receives both resampled arrays and computes the desired within-draw contrast.
    """
    first, second = np.asarray(first), np.asarray(second)
    if (not first.ndim or not second.ndim or len(first) != len(second) or not len(first)
            or type(draws) is not int or draws < 1 or not 0 < confidence < 1):
        raise ValueError("Expected aligned nonempty prompt arrays and valid bootstrap settings")
    rng = np.random.default_rng(seed)
    observed = float(statistic(first, second))
    samples = []
    for _ in range(draws):
        indices = rng.integers(len(first), size=len(first))
        samples.append(statistic(first[indices], second[indices]))
    if not np.isfinite(observed) or not np.isfinite(samples).all():
        raise ValueError("Bootstrap statistic must be finite for all draws")
    tail = (1 - confidence) / 2
    low, high = np.quantile(samples, (tail, 1 - tail))
    return observed, float(low), float(high)


def grouped_separability(features, models, prompt_ids, *, method="ridge", penalty=1.0):
    """Fit a five-fold linear probe and return prompt-disjoint OOF predictions."""
    labels, prompts = np.asarray(models), np.asarray(prompt_ids)
    if (labels.ndim != 1 or prompts.shape != labels.shape or len(features) != len(labels)
            or len(np.unique(labels)) < 2 or len(np.unique(prompts)) < 5
            or not np.isfinite(penalty) or penalty <= 0):
        raise ValueError("Separability requires aligned rows, multiple models and at least five prompts")
    if method not in ("ridge", "logistic"):
        raise ValueError("Method must be ridge or logistic")
    # Dictionary rows (e.g. syntax counts) get a fresh vocabulary in each fold.
    sparse = isinstance(features[0], Mapping)
    rows = np.asarray(features, dtype=object if sparse else float)
    predictions = np.empty_like(labels)
    fold_ids = np.empty(len(labels), dtype=int)
    classes = np.unique(labels)
    for fold, (train, test) in enumerate(GroupKFold(5).split(rows, labels, groups=prompts)):
        if not np.array_equal(np.unique(labels[train]), classes):
            raise ValueError("Every training fold must contain every modeled class")
        classifier = RidgeClassifier(alpha=penalty, solver="lsqr") if method == "ridge" else (
            LogisticRegression(C=1 / penalty, max_iter=2000))
        transforms = [DictVectorizer()] if sparse else []
        pipe = make_pipeline(*transforms, StandardScaler(with_mean=not sparse), classifier)
        pipe.fit(rows[train], labels[train])
        predictions[test] = pipe.predict(rows[test])
        fold_ids[test] = fold
    accuracy = np.mean([np.mean(predictions[labels == name] == name) for name in classes])
    return Separability(predictions, fold_ids, float(accuracy))


def _reorder(distances, source_models, target_models):
    distances = _distance_matrix(distances)
    source = {model: i for i, model in enumerate(source_models)}
    if len(source) != len(source_models) or len(source) != len(distances):
        raise ValueError("Distance labels must be unique and match the matrix size")
    order = [source[model] for model in target_models]
    return distances[np.ix_(order, order)]


def cross_genre_invariance(geometries, *, centered=True, draws=None, seed=0):
    """Compare named genre geometries over the same models, with familywise Holm p-values."""
    comparisons = {}
    for (name_a, a), (name_b, b) in combinations(geometries.items(), 2):
        if set(a.models) != set(b.models):
            raise ValueError("Cross-genre comparisons require the same model labels")
        view = "prompt_centered" if centered else "raw"
        left = _reorder(getattr(a, view), a.models, a.models)
        right = _reorder(getattr(b, view), b.models, a.models)
        comparisons[name_a, name_b] = mantel_test(left, right, draws=draws, seed=seed)
    adjusted = holm_bonferroni([result.pvalue for result in comparisons.values()])
    return {pair: (result, float(pvalue))
            for (pair, result), pvalue in zip(comparisons.items(), adjusted, strict=True)}


def shared_anchor_mantel(study2_models, study2_distances, study1_aggregate, *,
                         aliases=None, required_anchors=None):
    """Align Room A and Room B only through shared model distance matrices.

    ``aliases`` maps Study 2 names to Room A archive names (for example the
    explicit Qwen snapshot proxy). It must be bijective: two Study 2 endpoints
    may not collapse onto the same archive anchor. ``required_anchors`` fails
    loudly instead of silently admitting a smaller anchor set.
    """
    with open(study1_aggregate, encoding="utf-8") as stream:
        anchors = json.load(stream)["shared_anchors"]
    study2_models = tuple(study2_models)
    if len(set(study2_models)) != len(study2_models):
        raise ValueError("Study 2 model labels must be unique")
    if aliases is None:
        aliases = {}
    if not isinstance(aliases, Mapping):
        raise ValueError("Aliases must be a mapping from Study 2 to archive names")
    if not all(isinstance(key, str) and isinstance(value, str)
               for key, value in aliases.items()):
        raise ValueError("Alias keys and values must be strings")
    if len(set(aliases.values())) != len(aliases):
        raise ValueError("Aliases must be bijective; archive names collide")
    canonical = tuple(aliases.get(model, model) for model in study2_models)
    if len(set(canonical)) != len(canonical):
        raise ValueError("Aliases must be bijective; two endpoints map to one anchor")
    if required_anchors is not None:
        if type(required_anchors) is not int or required_anchors < 1:
            raise ValueError("required_anchors must be a positive integer")
        if required_anchors > len(anchors["models"]):
            raise ValueError("required_anchors exceeds the Room A archive")
    present = set(canonical)
    shared = tuple(model for model in anchors["models"] if model in present)
    minimum = required_anchors if required_anchors is not None else 5
    if len(shared) < minimum:
        raise ValueError(
            f"Room alignment requires at least {minimum} shared anchor models; "
            f"found {len(shared)}")
    if required_anchors is None and len(shared) not in (5, 6):
        raise ValueError("Room alignment requires five or six shared anchor models")
    room_a = _reorder(anchors["cosine_distances"], anchors["models"], shared)
    room_b = _reorder(study2_distances, canonical, shared)
    return AnchorAlignment(shared, mantel_test(room_a, room_b))


class _ResultMapping:
    """Small mapping facade so result objects work with attribute or key access."""

    def __getitem__(self, key):
        return getattr(self, key)

    def get(self, key, default=None):
        return getattr(self, key, default)


@dataclass(frozen=True)
class ProbeResult(_ResultMapping):
    """Out-of-fold predictions, margins and every reported probe summary."""

    classes: tuple[str, ...]
    labels: np.ndarray
    predictions: np.ndarray
    margins: np.ndarray
    fold_ids: np.ndarray
    balanced_accuracy: float
    equal_genre_ba: float | None
    per_genre_ba: dict[str, float]
    per_class_recall: dict[str, float | None]
    confusion_matrix: np.ndarray

    def pair_margin_auc(self, model_a, model_b):
        return pair_margin_auc(self.margins, self.labels, self.classes, model_a, model_b)


@dataclass(frozen=True)
class LogoResult(_ResultMapping):
    """Leave-one-genre-out predictions and the two prespecified macro scores."""

    classes: tuple[str, ...]
    predictions: np.ndarray
    margins: np.ndarray
    held_out_ba: dict[str, float]
    equal_genre_ba: float
    deployment_mix_ba: float
    per_class_recall: dict[str, float | None]
    confusion_matrix: np.ndarray
    weighting: dict[str, dict[str, float]]


@dataclass(frozen=True)
class TransferResult(_ResultMapping):
    """Cross-lingual OOF predictions under one explicit target-information mode."""

    mode: str
    adapt_method: str | None
    classes: tuple[str, ...]
    predictions: np.ndarray
    margins: np.ndarray
    balanced_accuracy: float
    per_fold_ba: dict[int, float]
    per_class_recall: dict[str, float | None]
    confusion_matrix: np.ndarray
    pvalue: float
    null_count: int
    permutations: int
    baseline_balanced_accuracy: float | None = None
    baseline_pvalue: float | None = None
    baseline_null_count: int | None = None


def _balanced_accuracy(labels, predictions, classes):
    recalls = []
    for name in classes:
        selected = labels == name
        if selected.any():
            recalls.append(float(np.mean(predictions[selected] == name)))
    return float(np.mean(recalls)) if recalls else float("nan")


def _check_block_rows(X_blocks, count):
    if not X_blocks:
        raise ValueError("At least one feature block is required")
    checked = []
    for block in X_blocks:
        if not isinstance(block, (tuple, list)) or len(block) != 2:
            raise ValueError("Each feature block must be a (kind, values) pair")
        kind, values = block
        if kind == "dense":
            values = np.asarray(values, dtype=float)
            if (values.ndim != 2 or len(values) != count or not np.isfinite(values).all()
                    or values.shape[1] == 0):
                raise ValueError("Dense blocks must be finite rectangular arrays")
        elif kind == "dict":
            if len(values) != count or not all(isinstance(row, Mapping) for row in values):
                raise ValueError("Dictionary blocks must hold one mapping per row")
        elif kind == "char_tfidf":
            if (len(values) != count
                    or not all(isinstance(text, str) for text in values)):
                raise ValueError("Character blocks must hold one string per row")
        else:
            raise ValueError("Block kind must be dense, dict or char_tfidf")
        checked.append((kind, values))
    return checked


def _subset_blocks(X_blocks, index):
    index = np.asarray(index)
    return [(kind, values[index] if kind == "dense" else [values[i] for i in index])
            for kind, values in X_blocks]


_HASHER = HashingVectorizer(analyzer="char", ngram_range=(3, 5), n_features=131072,
                            lowercase=True, alternate_sign=False, norm=None)


def _block_matrices(X_blocks, train, test):
    """Fit every block transform on ``train`` and return train/test matrices."""
    train_parts, test_parts = [], []
    train_index = np.flatnonzero(train)
    test_index = np.flatnonzero(test)
    if not train_index.size or not test_index.size:
        raise ValueError("Both a training and an evaluation split are required")
    for kind, values in X_blocks:
        if kind == "dense":
            scaler = StandardScaler().fit(values[train_index])
            width = values.shape[1]
            scale = math.sqrt(width)
            left = scaler.transform(values[train_index]) / scale
            right = scaler.transform(values[test_index]) / scale
        elif kind == "dict":
            vectorizer = DictVectorizer().fit([values[i] for i in train_index])
            left = vectorizer.transform([values[i] for i in train_index])
            right = vectorizer.transform([values[i] for i in test_index])
            scaler = StandardScaler(with_mean=False).fit(left)
            left = normalize(scaler.transform(left), norm="l2", axis=1)
            right = normalize(scaler.transform(right), norm="l2", axis=1)
        else:
            counts = _HASHER.transform(values)
            transformer = TfidfTransformer(sublinear_tf=True, norm="l2").fit(
                counts[train_index])
            left = transformer.transform(counts[train_index])
            right = transformer.transform(counts[test_index])
        train_parts.append(sparse.csr_matrix(left))
        test_parts.append(sparse.csr_matrix(right))
    return (sparse.hstack(train_parts, format="csr"),
            sparse.hstack(test_parts, format="csr"))


def _margin_matrix(classifier, features, classes):
    scores = classifier.decision_function(features)
    scores = np.asarray(scores)
    margins = np.zeros((features.shape[0], len(classes)))
    fitted = {name: index for index, name in enumerate(classifier.classes_)}
    if scores.ndim == 1:
        negative, positive = classifier.classes_
        margins[:, classes.index(negative)] = -scores
        margins[:, classes.index(positive)] = scores
    else:
        for name, column in fitted.items():
            margins[:, classes.index(name)] = scores[:, column]
    return margins


def _fit_predict(X_blocks, labels, train, test, *, sample_weights=None, C=1.0,
                 seed=42, classes=None):
    labels = np.asarray(labels)
    classes = tuple(classes if classes is not None else np.unique(labels))
    train_index = np.flatnonzero(train)
    test_index = np.flatnonzero(test)
    missing = set(classes) - set(labels[train_index])
    if missing:
        raise ValueError(f"Every training split must contain every class: {sorted(missing)}")
    left, right = _block_matrices(X_blocks, train, test)
    classifier = LinearSVC(C=C, dual=True, random_state=seed, max_iter=10000)
    weights = None if sample_weights is None else np.asarray(sample_weights)[train_index]
    if weights is not None and (weights.shape != (len(train_index),)
                                or not np.isfinite(weights).all() or (weights < 0).any()):
        raise ValueError("Sample weights must be finite, nonnegative and row-aligned")
    classifier.fit(left, labels[train_index], sample_weight=weights)
    predictions = classifier.predict(right).astype(object)
    return predictions, _margin_matrix(classifier, right, classes)


def pair_margin_auc(margins, labels, classes, model_a, model_b):
    """Binary AUC separating ``model_a`` from ``model_b`` with pairwise margins."""
    classes = tuple(classes)
    if model_a not in classes or model_b not in classes:
        raise ValueError("Both models must appear in the probe classes")
    if model_a == model_b:
        raise ValueError("Pair AUC requires two distinct models")
    labels = np.asarray(labels)
    selected = np.isin(labels, (model_a, model_b))
    if not selected.any():
        return float("nan")
    target = (labels[selected] == model_a).astype(int)
    if len(np.unique(target)) < 2:
        return float("nan")
    scores = (margins[selected, classes.index(model_a)]
              - margins[selected, classes.index(model_b)])
    return float(roc_auc_score(target, scores))


def evaluate_linear_probe(X_blocks, models, prompt_ids, fold_ids, *, genres=None,
                          sample_weights=None, C=1.0, seed=42):
    """Fit prompt-disjoint linear SVC probes over dense, dict or text blocks."""
    labels = np.asarray(models)
    prompts = np.asarray(prompt_ids)
    folds = np.asarray(fold_ids)
    if (labels.ndim != 1 or prompts.shape != labels.shape or folds.shape != labels.shape
            or not len(labels) or len(np.unique(labels)) < 2
            or len(np.unique(folds)) < 2):
        raise ValueError("Probe rows, labels and folds must be aligned and nondegenerate")
    blocks = _check_block_rows(X_blocks, len(labels))
    if sample_weights is not None:
        sample_weights = np.asarray(sample_weights, dtype=float)
        if sample_weights.shape != labels.shape:
            raise ValueError("Sample weights must be row-aligned")
    classes = tuple(np.unique(labels))
    predictions = np.empty(len(labels), dtype=object)
    margins = np.full((len(labels), len(classes)), np.nan)
    seen = np.zeros(len(labels), dtype=bool)
    for fold in np.unique(folds):
        train, test = folds != fold, folds == fold
        if not train.any() or not test.any():
            raise ValueError("Every fold needs both training and held-out rows")
        predicted, scored = _fit_predict(
            blocks, labels, train, test, sample_weights=sample_weights, C=C,
            seed=seed, classes=classes)
        predictions[test] = predicted
        margins[test] = scored
        seen[test] = True
    if not seen.all():
        raise ValueError("Every row must belong to one evaluated fold")
    predictions = predictions.astype(str)
    balanced = _balanced_accuracy(labels, predictions, classes)
    recalls = {name: (float(np.mean(predictions[labels == name] == name))
                      if (labels == name).any() else None) for name in classes}
    matrix = confusion_matrix(labels, predictions, labels=classes)
    per_genre, equal_genre = {}, None
    if genres is not None:
        genre_array = np.asarray(genres)
        if genre_array.shape != labels.shape:
            raise ValueError("Genres must be row-aligned")
        per_genre = {str(name): _balanced_accuracy(
            labels[genre_array == name], predictions[genre_array == name], classes)
            for name in np.unique(genre_array)}
        equal_genre = float(np.mean(list(per_genre.values()))) if per_genre else None
    return ProbeResult(classes, labels.copy(), predictions, margins, folds.copy(),
                       balanced, equal_genre, per_genre, recalls, matrix)


def stratified_prompt_folds(prompt_ids, genres, n_splits=5, seed=16150):
    """Deal sorted, shuffled prompt IDs round-robin within each genre."""
    prompts = np.asarray(prompt_ids)
    genre_array = np.asarray(genres)
    if prompts.ndim != 1 or prompts.shape != genre_array.shape or not len(prompts):
        raise ValueError("Prompt IDs and genres must be aligned nonempty vectors")
    if type(n_splits) is not int or n_splits < 2:
        raise ValueError("n_splits must be an integer of at least two")
    genre_by_prompt = {}
    for prompt, genre in zip(prompts, genre_array, strict=True):
        if not isinstance(genre, str) or not genre:
            raise ValueError("Genres must be nonempty strings")
        if genre_by_prompt.setdefault(prompt, genre) != genre:
            raise ValueError("A prompt cannot belong to two genres")
    rng = np.random.default_rng(seed)
    mapping = {}
    for genre in sorted(set(genre_by_prompt.values())):
        members = sorted(prompt for prompt, value in genre_by_prompt.items()
                         if value == genre)
        rng.shuffle(members)
        for position, prompt in enumerate(members):
            mapping[str(prompt)] = position % n_splits
    ordered = {prompt: mapping[prompt] for prompt in sorted(mapping)}
    fold_ids = np.asarray([mapping[str(prompt)] for prompt in prompts], dtype=int)
    return ordered, fold_ids


def leave_one_genre_out(X_blocks, models, prompt_ids, genres, *, C=1.0, seed=42):
    """Hold out each genre completely and equalize each training genre's mass."""
    labels = np.asarray(models)
    prompts = np.asarray(prompt_ids)
    genre_array = np.asarray(genres)
    if (labels.ndim != 1 or prompts.shape != labels.shape or genre_array.shape != labels.shape
            or not len(labels)):
        raise ValueError("LOGO rows, labels, prompts and genres must be aligned")
    blocks = _check_block_rows(X_blocks, len(labels))
    classes = tuple(np.unique(labels))
    predictions = np.empty(len(labels), dtype=object)
    margins = np.full((len(labels), len(classes)), np.nan)
    held_out_ba, weighting = {}, {}
    for genre in sorted(np.unique(genre_array)):
        train, test = genre_array != genre, genre_array == genre
        if not train.any() or not test.any():
            raise ValueError("Every LOGO fold requires training and held-out rows")
        train_prompts = {}
        for prompt, row_genre in zip(prompts[train], genre_array[train], strict=True):
            train_prompts.setdefault(row_genre, set()).add(prompt)
        counts = {name: len(values) for name, values in train_prompts.items()}
        if set(counts) != set(np.unique(genre_array)) - {genre}:
            raise ValueError("LOGO training split must contain every other genre")
        raw = np.zeros(len(genre_array), dtype=float)
        for row in np.flatnonzero(train):
            raw[row] = 1.0 / counts[genre_array[row]]
        weights = raw.copy()
        weights[train] *= len(genre_array[train]) / raw[train].sum()
        weights[test] = 0.0
        predicted, scored = _fit_predict(
            blocks, labels, train, test, sample_weights=weights, C=C, seed=seed,
            classes=classes)
        predictions[test] = predicted
        margins[test] = scored
        held_out_ba[str(genre)] = _balanced_accuracy(
            labels[test], predicted, classes)
        weighting[str(genre)] = {
            "prompts": {str(name): float(count) for name, count in counts.items()},
            "training_rows": float(train.sum()),
            "weight_per_training_row": float(np.mean(weights[train])),
            "genre_mass": {str(name): float(weights[train][genre_array[train] == name].sum())
                           for name in counts},
        }
    predictions = predictions.astype(str)
    recalls = {name: (float(np.mean(predictions[labels == name] == name))
                      if (labels == name).any() else None) for name in classes}
    known = {"expository": 0.4, "literary": 0.2, "argumentative": 0.2, "narrative": 0.2}
    genres_sorted = list(held_out_ba)
    if set(genres_sorted) == set(known):
        deployment = known
    else:
        rest = 0.6 / max(len(genres_sorted) - 1, 1)
        deployment = {name: (0.4 if index == 0 else rest)
                      for index, name in enumerate(genres_sorted)}
    mix = float(sum(deployment[name] * value for name, value in held_out_ba.items()))
    return LogoResult(classes, predictions, margins, held_out_ba,
                      float(np.mean(list(held_out_ba.values()))), mix,
                      recalls, confusion_matrix(labels, predictions, labels=classes),
                      weighting)


def _covariance(values):
    centered = values - values.mean(axis=0)
    covariance = centered.T @ centered / max(len(values) - 1, 1)
    dimension = covariance.shape[0]
    trace = float(np.trace(covariance))
    return 0.9 * covariance + 0.1 * (trace / max(dimension, 1)) * np.eye(dimension)


def _matrix_power(covariance, exponent):
    from scipy.linalg import eigh
    values, vectors = eigh(covariance, driver="evd", check_finite=False)
    values = np.maximum(values, 1e-6)
    return (vectors * values ** exponent) @ vectors.T


def _adapt_features(X_source_train, X_target_calibration, X_target_evaluate, method):
    """Map unlabeled target calibration rows into the source coordinate system."""
    if method not in ("zscore", "coral"):
        raise ValueError("Adaptation method must be zscore or coral")
    source_mean = X_source_train.mean(axis=0)
    target_mean = X_target_calibration.mean(axis=0)
    if method == "zscore":
        source_sd = X_source_train.std(axis=0, ddof=0)
        target_sd = np.maximum(X_target_calibration.std(axis=0, ddof=0), 1e-6)
        return ((X_target_evaluate - target_mean) / target_sd) * source_sd + source_mean
    source_half = _matrix_power(_covariance(X_source_train), 0.5)
    target_inverse = _matrix_power(_covariance(X_target_calibration), -0.5)
    return (X_target_evaluate - target_mean) @ target_inverse @ source_half + source_mean


def _label_permutation_pvalue(predictions, labels, prompt_ids, classes, draws, seed):
    labels = np.asarray(labels)
    predictions = np.asarray(predictions).astype(str)
    prompts = np.asarray(prompt_ids)
    classes = tuple(classes)
    k = len(classes)
    observed = _balanced_accuracy(labels, predictions, classes)
    position = {name: index for index, name in enumerate(classes)}
    order = sorted(set(prompts))
    true_index = np.full((len(order), k), -1, dtype=int)
    predicted_index = np.full_like(true_index, -1)
    prompt_lookup = {prompt: index for index, prompt in enumerate(order)}
    for row, prompt in enumerate(prompts):
        column = position[labels[row]]
        slot = prompt_lookup[prompt]
        if true_index[slot, column] != -1:
            raise ValueError("Formal label permutations require one row per model and prompt")
        true_index[slot, column] = column
        predicted_index[slot, column] = position[predictions[row]]
    if (true_index < 0).any() or (predicted_index < 0).any():
        raise ValueError("Formal label permutations require a complete model panel")
    # Exact equivalence: permuting true class labels jointly across all prompts
    # maps true class c -> perm[c], so recall for permuted class perm[c] is
    # fraction of rows of original class c predicted as perm[c] = cm[c, perm[c]] / n_prompts.
    cm = np.zeros((k, k), dtype=float)
    np.add.at(cm, (true_index.ravel(), predicted_index.ravel()), 1.0)
    rates = cm / len(order)
    rows = np.arange(k)
    rng = np.random.default_rng(seed)
    extreme = 0
    for _ in range(draws):
        perm = rng.permutation(k)
        if rates[rows, perm].mean() >= observed - 1e-12:
            extreme += 1
    return (1 + extreme) / (1 + draws), extreme


def cross_lingual_transfer(X_src, y_src, prompt_src, fold_src, X_tgt, y_tgt,
                           prompt_tgt, fold_tgt, *, mode="strict",
                           adapt_method="zscore", C=1.0, seed=42, perm_draws=9999):
    """Transfer source-language probes under an explicit target-information mode."""
    if mode not in ("strict", "unsupervised_adapt", "transductive"):
        raise ValueError("Mode must be strict, unsupervised_adapt or transductive")
    if adapt_method not in ("zscore", "coral"):
        raise ValueError("Adaptation method must be zscore or coral")
    if type(perm_draws) is not int or perm_draws < 1:
        raise ValueError("perm_draws must be a positive integer")
    X_src = np.asarray(X_src, dtype=float)
    X_tgt = np.asarray(X_tgt, dtype=float)
    y_src = np.asarray(y_src)
    y_tgt = np.asarray(y_tgt)
    prompt_src = np.asarray(prompt_src)
    prompt_tgt = np.asarray(prompt_tgt)
    fold_src = np.asarray(fold_src)
    fold_tgt = np.asarray(fold_tgt)
    if (X_src.ndim != 2 or X_tgt.ndim != 2 or X_src.shape[1] != X_tgt.shape[1]
            or len(X_src) != len(y_src) or len(X_tgt) != len(y_tgt)
            or prompt_src.shape != y_src.shape or prompt_tgt.shape != y_tgt.shape
            or fold_src.shape != y_src.shape or fold_tgt.shape != y_tgt.shape
            or not np.isfinite(X_src).all() or not np.isfinite(X_tgt).all()):
        raise ValueError("Transfer arrays must be finite, row-aligned and share a width")
    classes = tuple(np.unique(y_src))
    if set(np.unique(y_tgt)) - set(classes):
        raise ValueError("Target labels must be a subset of the source classes")

    predictions = np.empty(len(y_tgt), dtype=object)
    margins = np.full((len(y_tgt), len(classes)), np.nan)
    baseline_predictions = np.empty(len(y_tgt), dtype=object)
    baseline_margins = np.full_like(margins, np.nan)
    per_fold_ba = {}
    for fold in sorted(np.unique(fold_tgt)):
        if mode == "strict":
            train = fold_src != fold
            calibration = np.zeros(len(y_tgt), dtype=bool)
        elif mode == "unsupervised_adapt":
            next_fold = (int(fold) + 1) % 5
            train = ~np.isin(fold_src, (fold, next_fold))
            calibration = fold_tgt == next_fold
            if not calibration.any():
                raise ValueError("Unlabeled adaptation needs an independent target fold")
        else:
            train = fold_src != fold
            calibration = fold_tgt == fold
        test = fold_tgt == fold
        if not train.any() or not test.any():
            raise ValueError("Every transfer fold needs training and held-out rows")
        missing = set(classes) - set(y_src[train])
        if missing:
            raise ValueError(f"Every source training fold must contain every class: {sorted(missing)}")
        scale = math.sqrt(X_src.shape[1])
        scaler = StandardScaler().fit(X_src[train])
        left = scaler.transform(X_src[train]) / scale
        classifier = LinearSVC(C=C, dual=True, random_state=seed, max_iter=10000)
        classifier.fit(left, y_src[train])
        if mode == "strict":
            mapping = None
        else:
            mapping = (X_src[train], X_tgt[calibration])
        if mode == "strict":
            target_features = scaler.transform(X_tgt[test]) / scale
        else:
            adapted = _adapt_features(mapping[0], mapping[1], X_tgt[test], adapt_method)
            target_features = scaler.transform(adapted) / scale
        predicted = classifier.predict(target_features).astype(object)
        predictions[test] = predicted
        margins[test] = _margin_matrix(classifier, target_features, classes)
        per_fold_ba[int(fold)] = _balanced_accuracy(y_tgt[test], predicted, classes)
        if mode == "unsupervised_adapt":
            baseline_features = scaler.transform(X_tgt[test]) / scale
            baseline = classifier.predict(baseline_features).astype(object)
            baseline_predictions[test] = baseline
            baseline_margins[test] = _margin_matrix(classifier, baseline_features, classes)
    predictions = predictions.astype(str)
    pvalue, extreme = _label_permutation_pvalue(
        predictions, y_tgt, prompt_tgt, classes, perm_draws, seed)
    recalls = {name: (float(np.mean(predictions[y_tgt == name] == name))
                      if (y_tgt == name).any() else None) for name in classes}
    baseline_ba = baseline_p = baseline_extreme = None
    if mode == "unsupervised_adapt":
        baseline_predictions = baseline_predictions.astype(str)
        baseline_ba = _balanced_accuracy(y_tgt, baseline_predictions, classes)
        baseline_p, baseline_extreme = _label_permutation_pvalue(
            baseline_predictions, y_tgt, prompt_tgt, classes, perm_draws, seed)
    return TransferResult(
        mode, adapt_method if mode != "strict" else None, classes, predictions, margins,
        _balanced_accuracy(y_tgt, predictions, classes), per_fold_ba, recalls,
        confusion_matrix(y_tgt, predictions, labels=classes), float(pvalue), extreme,
        perm_draws, baseline_ba, baseline_p, baseline_extreme)


def length_residualize_block(X_train, units_train, X_test, units_test):
    """Remove train-estimated quadratic log-length trends from dense columns."""
    X_train = np.asarray(X_train, dtype=float)
    X_test = np.asarray(X_test, dtype=float)
    units_train = np.asarray(units_train, dtype=float)
    units_test = np.asarray(units_test, dtype=float)
    if (X_train.ndim != 2 or X_test.ndim != 2 or X_train.shape[1] != X_test.shape[1]
            or units_train.shape != (len(X_train),) or units_test.shape != (len(X_test),)
            or not np.isfinite(X_train).all() or not np.isfinite(X_test).all()
            or not np.isfinite(units_train).all() or not np.isfinite(units_test).all()
            or (units_train < 0).any() or (units_test < 0).any()):
        raise ValueError("Residualization needs finite aligned rows and nonnegative units")

    def design(units):
        length = np.log1p(units)
        return np.column_stack((np.ones(len(length)), length, length ** 2))

    train_design, test_design = design(units_train), design(units_test)
    coefficients, *_ = np.linalg.lstsq(train_design, X_train, rcond=None)
    return X_train - train_design @ coefficients, X_test - test_design @ coefficients


def stratified_paired_prompt_bootstrap(prompt_ids, genres, correct_a, correct_b, *,
                                       draws=5000, seed=16150):
    """Bootstrap full prompt panels within genre and return a paired contrast CI."""
    prompts = np.asarray(prompt_ids)
    genre_array = np.asarray(genres)
    a = np.asarray(correct_a, dtype=float)
    b = np.asarray(correct_b, dtype=float)
    if (prompts.ndim != 1 or prompts.shape != genre_array.shape
            or a.shape != prompts.shape or b.shape != prompts.shape or not len(prompts)
            or type(draws) is not int or draws < 1
            or not np.isfinite(a).all() or not np.isfinite(b).all()):
        raise ValueError("Bootstrap needs aligned prompt arrays and a positive draw count")
    observed = float(a.mean() - b.mean())
    strata = [np.flatnonzero(genre_array == name) for name in sorted(set(genre_array))]
    rng = np.random.default_rng(seed)
    samples = np.empty(draws)
    for draw in range(draws):
        selected = np.concatenate([rng.choice(indices, size=len(indices), replace=True)
                                   for indices in strata])
        samples[draw] = a[selected].mean() - b[selected].mean()
    low, high = np.quantile(samples, (.025, .975))
    return observed, float(low), float(high)
