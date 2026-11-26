"""Lexical-free features derived from spaCy POS, dependencies, and boundaries."""

from collections import Counter
import re
import unicodedata

import numpy as np

RHYTHM_COLUMNS = (
    "sentence_length_mean", "sentence_length_std", "arc_distance_mean",
    "arc_distance_max", "clause_ratio", "subordination_ratio", "modifier_ratio",
    "root_position_ratio",
)
CLAUSES = {"ROOT", "ccomp", "xcomp", "advcl", "acl", "relcl", "csubj", "csubjpass", "parataxis"}
SUBORDINATE = {"ccomp", "xcomp", "advcl", "acl", "relcl", "csubj", "csubjpass"}
MODIFIERS = {"amod", "advmod", "npadvmod", "nummod", "nmod", "compound", "appos", "poss", "prep"}


def _positions(index, count, start, end):
    # A singleton can be both boundaries.
    tags = tuple(tag for present, tag in ((index == 0, start), (index == count - 1, end)) if present)
    return tags or ("mid",)


def extract_doc(doc) -> tuple[dict[str, int], dict[str, int], dict[str, float]]:
    """Return passage counts, positional counts, and fixed-order rhythm statistics."""
    full = Counter()
    positional = Counter()
    tokens = [token for token in doc if token.pos_ != "SPACE"]
    if not tokens:
        return {}, {}, dict.fromkeys(RHYTHM_COLUMNS, 0.0)

    pos = [token.pos_ for token in tokens]
    for order in (1, 2, 3):
        full.update(f"pos{order}:" + "|".join(pos[i:i + order]) for i in range(len(pos) - order + 1))

    indices = {token.i: i for i, token in enumerate(tokens)}
    sentences = [[token for token in sent if token.i in indices] for sent in doc.sents]
    sentences = [sentence for sentence in sentences if sentence]
    distances = []
    root_positions = []
    deps = Counter()
    for sent_index, sentence in enumerate(sentences):
        sent_tags = _positions(sent_index, len(sentences), "first", "last")
        for index, token in enumerate(sentence):
            dep = token.dep_
            head_pos = token.head.pos_
            deps[dep] += 1
            features = (f"dep:{dep}", f"dep_head:{dep}|{head_pos}")
            full.update((*features, f"pos_dep_head:{token.pos_}|{dep}|{head_pos}"))
            word_tags = _positions(index, len(sentence), "start", "end")
            for feature in (f"pos:{token.pos_}", *features):
                positional.update(f"sentence:{tag}/{feature}" for tag in sent_tags)
                positional.update(f"token:{tag}/{feature}" for tag in word_tags)
                positional.update(f"joint:{a}|{b}/{feature}" for a in sent_tags for b in word_tags)
            if token.head.i != token.i and token.head.i in indices:
                distances.append(abs(indices[token.i] - indices[token.head.i]))
            if dep == "ROOT":
                root_positions.append(index / max(len(sentence) - 1, 1))

    lengths = [len(sentence) for sentence in sentences]
    rhythm = (
        np.mean(lengths), np.std(lengths), np.mean(distances) if distances else 0.0,
        max(distances, default=0),
        *(sum(deps[dep] for dep in group) / len(tokens) for group in (CLAUSES, SUBORDINATE, MODIFIERS)),
        np.mean(root_positions) if root_positions else 0.0,
    )
    return dict(full), dict(positional), dict(zip(RHYTHM_COLUMNS, map(float, rhythm), strict=True))


def extract_syntax(text, nlp):
    """Parse one passage with a caller-provided spaCy dependency pipeline."""
    doc = nlp(text)
    if len(doc) and not doc.has_annotation("DEP", require_complete=True):
        raise ValueError("A spaCy pipeline with dependency parsing is required")
    return extract_doc(doc)


def _canonical_dep(dep):
    """Collapse UD subtypes and canonicalize the parser's root label."""
    label = dep.split(":", 1)[0]
    return "ROOT" if label.upper() == "ROOT" else label


def _normalized(counter, denominator):
    """Divide a count block by its eligible event total, safely at zero."""
    scale = 1.0 / denominator if denominator else 0.0
    return {feature: float(count * scale) for feature, count in counter.items()}


def extract_en_syntax_v2(text, nlp):
    """Return sentence-bounded, length-normalized, lexical-free EN syntax.

    POS 1--3 grams never cross a sentence boundary. Dependency, dependency/head
    and POS/dependency/head counts are normalized by their eligible event totals
    for the passage. The eight fixed rhythm columns are appended. The result
    contains no words, lemmas or punctuation-mark identities.
    """
    doc = nlp(text)
    if len(doc) and not doc.has_annotation("DEP", require_complete=True):
        raise ValueError("A spaCy pipeline with dependency parsing is required")

    sentences = [[token for token in sent if token.pos_ != "SPACE"] for sent in doc.sents]
    sentences = [sentence for sentence in sentences if sentence]
    if not sentences:
        result = dict.fromkeys(RHYTHM_COLUMNS, 0.0)
        return result

    full = Counter()
    deps = Counter()
    for sentence in sentences:
        pos = [token.pos_ for token in sentence]
        for order in (1, 2, 3):
            full.update(f"pos{order}:" + "|".join(pos[i:i + order])
                        for i in range(len(pos) - order + 1))
        for token in sentence:
            dep = _canonical_dep(token.dep_)
            head_pos = token.head.pos_
            deps[dep] += 1
            full[f"dep:{dep}"] += 1
            full[f"dep_head:{dep}|{head_pos}"] += 1
            full[f"pos_dep_head:{token.pos_}|{dep}|{head_pos}"] += 1

    token_total = sum(len(sentence) for sentence in sentences)
    eligible = {order: sum(max(len(sentence) - order + 1, 0) for sentence in sentences)
                for order in (1, 2, 3)}
    features = {}
    for order in (1, 2, 3):
        prefix = f"pos{order}:"
        block = Counter({key: value for key, value in full.items() if key.startswith(prefix)})
        features.update(_normalized(block, eligible[order]))
    for prefix in ("dep:", "dep_head:", "pos_dep_head:"):
        block = Counter({key: value for key, value in full.items() if key.startswith(prefix)})
        features.update(_normalized(block, token_total))

    distances = []
    root_positions = []
    for sentence in sentences:
        local = {token.i: index for index, token in enumerate(sentence)}
        for index, token in enumerate(sentence):
            if token.head.i != token.i and token.head.i in local:
                distances.append(abs(local[token.i] - local[token.head.i]))
            if _canonical_dep(token.dep_) == "ROOT":
                root_positions.append(index / max(len(sentence) - 1, 1))

    lengths = [len(sentence) for sentence in sentences]
    rhythm = (
        np.mean(lengths), np.std(lengths), np.mean(distances) if distances else 0.0,
        max(distances, default=0),
        *(sum(deps[dep] for dep in group) / token_total
          for group in (CLAUSES, SUBORDINATE, MODIFIERS)),
        np.mean(root_positions) if root_positions else 0.0,
    )
    features.update({name: float(value) for name, value in zip(RHYTHM_COLUMNS, rhythm, strict=True)})
    return features


BOUNDARY_COLUMNS = (
    "sentence_count", "clause_count", "sent_len_mean", "sent_len_std",
    "sent_len_q25", "sent_len_q50", "sent_len_q75", "clause_len_mean",
    "clause_len_std", "clause_len_q50", "clauses_per_sent_mean",
    "clauses_per_sent_std", "one_clause_sent_frac", "first_sent_rel_len",
    "last_sent_rel_len",
)
_TERMINAL = re.compile(r"[。！？]+|[!?]+|(?<!\d)\.(?!\d)")
_INTERNAL = re.compile(r"[，；：]+|[,;:]+")
_CLOSERS = frozenset("\"'”’」』》】〕〉）)]}")
_DELIMITERS = frozenset("。！？.!?，；：,;:")


def _boundary_parts(text, pattern):
    """Split on delimiters, collapsing runs and attaching closing quotes left."""
    starts = [0]
    ends = []
    for match in pattern.finditer(text):
        ends.append(match.end())
        starts.append(match.end())
    ends.append(len(text))
    parts = [text[start:end] for start, end in zip(starts, ends, strict=True)]
    cleaned = []
    for part in parts:
        leading, index = "", 0
        while index < len(part) and (part[index] in _CLOSERS or part[index] in _DELIMITERS):
            if part[index] in _CLOSERS:
                leading += part[index]
            index += 1
        part = part[index:]
        if leading and cleaned:
            cleaned[-1] += leading
        cleaned.append(part)
    return cleaned


def _boundary_units(segment):
    """Count Han and other non-punctuation, non-whitespace units."""
    return sum(1 for char in segment
               if not char.isspace()
               and not unicodedata.category(char).startswith("P")
               and char not in "—–―…")


def _distribution(values):
    if not values:
        return 0.0, 0.0, 0.0, 0.0, 0.0
    array = np.asarray(values, dtype=float)
    q25, q50, q75 = np.quantile(array, (.25, .50, .75))
    return float(array.mean()), float(array.std()), float(q25), float(q50), float(q75)


def extract_zh_boundary_rhythm(text):
    """Return lexical-free Chinese boundary and rhythm scalars (the ZH 1A view).

    Terminal punctuation is ``。！？`` plus ASCII ``.!?`` with decimal points
    protected. Internal clause proxies are ``，；：`` plus ASCII ``,;:``.
    Adjacent delimiters collapse and closing quotes stay with the preceding
    span. No character identity is returned; empty or fragmentary input yields
    finite zeros rather than NaN.
    """
    sentences = [part for part in _boundary_parts(text, _TERMINAL)
                 if _boundary_units(part) > 0]
    clause_lengths, clauses_per_sentence = [], []
    for sentence in sentences:
        clauses = [part for part in _boundary_parts(sentence, _INTERNAL)
                   if _boundary_units(part) > 0]
        clause_lengths.extend(_boundary_units(clause) for clause in clauses)
        clauses_per_sentence.append(len(clauses))
    sentence_lengths = [_boundary_units(sentence) for sentence in sentences]

    sent_mean, sent_std, sent_q25, sent_q50, sent_q75 = _distribution(sentence_lengths)
    clause_mean, clause_std, _, clause_q50, _ = _distribution(clause_lengths)
    cps_mean, cps_std, _, _, _ = _distribution(clauses_per_sentence)
    one_clause = (sum(count == 1 for count in clauses_per_sentence) / len(clauses_per_sentence)
                  if clauses_per_sentence else 0.0)
    first_relative = sentence_lengths[0] / sent_mean if sentence_lengths and sent_mean else 0.0
    last_relative = sentence_lengths[-1] / sent_mean if sentence_lengths and sent_mean else 0.0
    return {
        "sentence_count": float(len(sentences)),
        "clause_count": float(len(clause_lengths)),
        "sent_len_mean": sent_mean,
        "sent_len_std": sent_std,
        "sent_len_q25": sent_q25,
        "sent_len_q50": sent_q50,
        "sent_len_q75": sent_q75,
        "clause_len_mean": clause_mean,
        "clause_len_std": clause_std,
        "clause_len_q50": clause_q50,
        "clauses_per_sent_mean": cps_mean,
        "clauses_per_sent_std": cps_std,
        "one_clause_sent_frac": float(one_clause),
        "first_sent_rel_len": float(first_relative),
        "last_sent_rel_len": float(last_relative),
    }
