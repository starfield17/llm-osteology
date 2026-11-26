"""Teacher-forced statistics and pooled text states from the frozen Gemma judge.

Schema v2 persists one single forward pass per passage: seven FP16 hidden views,
thirteen trajectory scalars, twenty role scalars and bilingual opportunity moments.
"""

import math
import unicodedata

import torch

MODEL_ID = "google/gemma-4-E4B"
REVISION = "11b8250ef59eb3ebc5dae7b21144d7b84f2c06dd"
RADAR = (
    "n_tok", "tok_per_char", "bpc", "lp_mean", "lp_std", "lp_q05", "lp_q10",
    "lp_q25", "lp_q50", "lp_q75", "lp_q90", "lp_min", "ent_mean", "ent_std",
    "surprise_mean", "z_mean", "logrank_mean", "top1_rate", "top5_rate", "top20_rate",
    "rank_ge100_rate", "lp_first_half", "lp_second_half", "lp_slope",
)
UNIVERSAL_CANDIDATES = (
    " and", " also", " moreover", " furthermore", " additionally", " or", " otherwise",
    " but", " yet", " however", " although", " though", " whereas", " while",
    " nevertheless", " instead", " despite", " because", " since", " therefore",
    " hence", " thus", " so", " consequently", " if", " unless", " then",
    " can", " could", " may", " might", " must", " shall", " should", " will", " would",
    ",", ";", ":", "—", ".", "?", "(",
)
ZH_UNIVERSAL_CANDIDATES = (
    "，", "。", "；", "：", "、", "？", "！", "（", "）", "—", "——", "和", "或",
    "但", "但是", "然而", "而且", "因为", "所以", "因此", "如果", "虽然", "不过",
    "同时", "则", "也",
)
KAGGLE_ABLATION_EXCLUDED = (" only", " itself", " —")

HIDDEN_DEPTHS = (10, 21, 31, 42)
HIDDEN_VIEWS = (
    "mean_l10", "mean_l21", "mean_l31", "mean_l42",
    "high_l21", "high_l42", "low_l21",
)
EXTRA_SCALARS = (
    "ols_surprisal_slope", "ols_slope_valid",
    "bin0_surp", "bin1_surp", "bin2_surp", "bin3_surp",
    "bin0_n", "bin1_n", "bin2_n", "bin3_n",
    "pool_k", "tie_count", "zero_var_count",
)
ROLES = ("punct", "function", "remainder", "other")
ROLE_METRICS = ("count", "surp_mean", "ent_mean", "high_overlap", "low_overlap")
ROLE_SCALARS = tuple(f"{role}_{metric}" for role in ROLES for metric in ROLE_METRICS)

EN_FUNCTION_WORDS = frozenset((
    "a", "an", "the", "of", "in", "on", "at", "by", "for", "with", "about",
    "against", "between", "into", "through", "during", "before", "after", "above",
    "below", "to", "from", "up", "down", "out", "off", "over", "under", "again",
    "further", "then", "once", "here", "there", "when", "where", "why", "how",
    "and", "or", "but", "nor", "so", "yet", "because", "although", "though",
    "while", "whereas", "if", "unless", "since", "until", "whether", "than",
    "that", "as", "be", "am", "is", "are", "was", "were", "been", "being",
    "have", "has", "had", "having", "do", "does", "did", "doing", "can", "could",
    "may", "might", "must", "shall", "should", "will", "would", "i", "me", "my",
    "mine", "myself", "we", "us", "our", "ours", "ourselves", "you", "your",
    "yours", "yourself", "yourselves", "he", "him", "his", "himself", "she",
    "her", "hers", "herself", "it", "its", "itself", "they", "them", "their",
    "theirs", "themselves", "this", "these", "those", "who", "whom", "whose",
    "which", "what", "someone", "something", "anyone", "anything", "everyone",
    "everything", "nobody", "nothing", "one", "all", "both", "each", "few",
    "many", "some", "any", "no", "none", "other", "another", "such", "own", "same",
))
ZH_FUNCTION_WORDS = frozenset((
    "的", "了", "着", "过", "是", "在", "和", "与", "及", "或", "但", "而",
    "因为", "所以", "因此", "如果", "虽然", "不过", "而且", "然而", "同时",
    "则", "也", "就", "都", "又", "还", "把", "被", "让", "给", "对", "从",
    "向", "往", "于", "之", "其", "这", "那", "这些", "那些", "我", "你",
    "他", "她", "它", "我们", "你们", "他们", "她们", "它们", "自己", "什么",
    "怎么", "怎样", "哪", "哪里", "谁", "这个", "那个", "一个", "不", "没",
    "没有", "很", "更", "最", "会", "能", "可以", "应该", "要", "将", "已经",
    "正在", "吗", "呢", "吧", "啊", "呀", "哦",
))

_MANIFEST_CACHE = {}


def load_reference(device="cuda"):
    """Load the pinned BF16 checkpoint anonymously, with an eager attention fallback."""
    from transformers import AutoTokenizer, Gemma4ForConditionalGeneration

    options = {"revision": REVISION, "token": False}
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, **options)
    try:
        model = Gemma4ForConditionalGeneration.from_pretrained(
            MODEL_ID, **options, dtype=torch.bfloat16, attn_implementation="sdpa",
        )
    except (ValueError, NotImplementedError):
        model = Gemma4ForConditionalGeneration.from_pretrained(
            MODEL_ID, **options, dtype=torch.bfloat16, attn_implementation="eager",
        )
    return tokenizer, model.eval().requires_grad_(False).to(device)


def candidate_manifest(tokenizer, lang="en"):
    """Return ordered ``(forms, ids, dropped)`` for reversible single-token surfaces.

    ``dropped`` records ``[form, reason]`` in manifest order. The manifest is cached
    by tokenizer identity and language so batch extraction resolves it once.
    """
    if lang not in ("en", "zh"):
        raise ValueError("Candidate manifests exist only for English or Chinese")
    key = (id(tokenizer), lang)
    cached = _MANIFEST_CACHE.get(key)
    if cached is not None:
        return cached[1]
    registered = UNIVERSAL_CANDIDATES if lang == "en" else ZH_UNIVERSAL_CANDIDATES
    special = set(tokenizer.all_special_ids)
    forms, ids, dropped, seen = [], [], [], set()
    for form in registered:
        encoded = tokenizer.encode(form, add_special_tokens=False, truncation=False)
        if len(encoded) != 1:
            dropped.append([form, "non-single-token"])
        elif encoded[0] in special:
            dropped.append([form, "special-token"])
        elif encoded[0] in seen:
            dropped.append([form, "duplicate-id"])
        elif tokenizer.decode(encoded, clean_up_tokenization_spaces=False) != form:
            dropped.append([form, "non-reversible"])
        else:
            forms.append(form)
            ids.append(encoded[0])
            seen.add(encoded[0])
    result = (tuple(forms), tuple(ids), dropped)
    _MANIFEST_CACHE[key] = (tokenizer, result)
    return result


def candidate_tokens(tokenizer, lang="en"):
    """Keep exact, reversible single-token forms in the registered order."""
    forms, ids, _ = candidate_manifest(tokenizer, lang)
    return dict(zip(forms, ids, strict=True))


def token_statistics(logits, targets, candidate_ids):
    """Return token statistics, tie count and zero-variance count.

    The first four statistic columns are observed log probability, entropy,
    surprisal variance and strict rank. Remaining columns hold candidate
    probabilities. Ties are counted while the full score row is still available.
    """
    parts = []
    tie_count = 0
    zero_var_count = 0
    for scores, tokens in zip(logits.split(64), targets.split(64), strict=True):
        scores = scores.float()
        actual = scores.gather(1, tokens[:, None])
        rank = 1 + (scores > actual).sum(dim=1)
        tie_count += int(((scores == actual).sum(dim=1) > 1).sum())
        logp = scores.log_softmax(dim=1)
        probs = logp.exp()
        observed = logp.gather(1, tokens[:, None]).squeeze(1)
        safe_logp = logp.masked_fill(probs == 0, 0)
        entropy = -(probs * safe_logp).sum(dim=1)
        variance = (probs * (safe_logp + entropy[:, None]).square()).sum(dim=1)
        zero_var_count += int((variance < 1e-12).sum())
        parts.append(torch.column_stack((observed, entropy, variance, rank, probs[:, candidate_ids])))
    return torch.cat(parts), tie_count, zero_var_count


def summarize_radar(stats, length):
    lp, entropy, variance, rank = stats[:, :4].T
    n = len(lp)
    quantiles = lp.quantile(lp.new_tensor([.05, .10, .25, .50, .75, .90]))
    split = (n + 1) // 2
    first = lp[:split].mean()
    second = lp[split:].mean() if split < n else first
    return torch.stack((
        lp.new_tensor(n), lp.new_tensor(n / length), -lp.sum() / (math.log(2) * length),
        lp.mean(), lp.std(correction=0), *quantiles, lp.min(), entropy.mean(),
        entropy.std(correction=0), (-lp - entropy).mean(),
        ((lp + entropy) / (variance + 1e-9).sqrt()).mean(), rank.log().mean(),
        (rank == 1).float().mean(), (rank <= 5).float().mean(),
        (rank <= 20).float().mean(), (rank >= 100).float().mean(), first, second, second - first,
    ))


def summarize_extra(stats, tie_count, zero_var_count):
    """Return the OLS trajectory slope, quartile bins and rank/variance diagnostics."""
    lp = stats[:, 0]
    n = lp.size(0)
    surprise = -lp
    if n < 2:
        slope, valid = lp.new_zeros(()), lp.new_zeros(())
    else:
        x = torch.arange(n, dtype=torch.float64, device=lp.device) / (n - 1)
        y = surprise.double()
        centered_x = x - x.mean()
        denominator = (centered_x * centered_x).sum()
        if denominator <= 0:
            slope, valid = lp.new_zeros(()), lp.new_zeros(())
        else:
            slope = ((centered_x * (y - y.mean())).sum() / denominator).float()
            valid = lp.new_tensor(1.0)
    bins = torch.tensor_split(torch.arange(n, device=lp.device), 4)
    means = torch.stack([surprise[index].mean() if index.numel() else lp.new_zeros(())
                         for index in bins])
    counts = torch.stack([lp.new_tensor(index.numel(), dtype=torch.float32) for index in bins])
    pool_k = lp.new_tensor(max(1, math.ceil(n / 4)), dtype=torch.float32)
    return torch.cat((
        torch.stack((slope, valid)), means, counts, pool_k.reshape(1),
        lp.new_tensor([tie_count, zero_var_count], dtype=torch.float32),
    ))


def _role(piece, lang):
    """Classify one decoded passage token into a diagnostic role."""
    stripped = piece.strip()
    if not stripped:
        return "other"
    if all(unicodedata.category(char).startswith("P") or char in "—–―…" for char in stripped):
        return "punct"
    words = EN_FUNCTION_WORDS if lang == "en" else ZH_FUNCTION_WORDS
    if stripped.lower() in words:
        return "function"
    return "remainder"


def summarize_roles(tokenizer, token_ids, surprise, entropy, high_index, low_index, lang):
    """Return per-role counts, surprisal/entropy means and high/low pool overlaps."""
    role_ids = torch.tensor([ROLES.index(_role(
        tokenizer.decode([int(tid)], clean_up_tokenization_spaces=False), lang))
        for tid in token_ids], dtype=torch.long, device=surprise.device)
    high_roles = role_ids[high_index]
    low_roles = role_ids[low_index]
    parts = []
    for number, _ in enumerate(ROLES):
        members = role_ids == number
        count = int(members.sum())
        if count:
            mean_surprise = surprise[members].mean()
            mean_entropy = entropy[members].mean()
        else:
            mean_surprise = surprise.new_zeros(())
            mean_entropy = entropy.new_zeros(())
        high_overlap = ((high_roles == number).float().mean()
                        if high_index.numel() else surprise.new_zeros(()))
        low_overlap = ((low_roles == number).float().mean()
                       if low_index.numel() else surprise.new_zeros(()))
        parts.append(torch.stack((
            surprise.new_tensor(count, dtype=torch.float32), mean_surprise, mean_entropy,
            high_overlap, low_overlap,
        )))
    return torch.cat(parts)


def _depths(layers):
    if layers == 42:
        return HIDDEN_DEPTHS
    return tuple(max(1, min(layers, round(layers * depth / 42))) for depth in HIDDEN_DEPTHS)


def _pooled_state(states, layer, positions):
    state = states[layer]
    pooled = state[0, 1:][positions].float().mean(dim=0)
    out = pooled.to(torch.float16)
    if not torch.isfinite(pooled).all() or not torch.isfinite(out).all():
        raise ValueError("Reference hidden state produced a nonfinite pooled vector")
    return out


@torch.inference_mode()
def extract_passage_features(text, tokenizer, model, *, lang="en", candidates=None,
                             require_candidates=None):
    """Score every passage token and pool seven views in one forward pass."""
    if lang not in ("en", "zh") or not isinstance(text, str) or not text.strip():
        raise ValueError("Supply a nonempty English or Chinese passage")
    config = getattr(model.config, "text_config", model.config)
    prefix = tokenizer.bos_token_id
    if prefix is None:
        raise ValueError("Reference tokenizer must supply a BOS token")
    token_ids = tokenizer.encode(text, add_special_tokens=False, truncation=False)
    special = set(tokenizer.all_special_ids)
    if not token_ids or len(token_ids) + 1 > config.max_position_embeddings:
        raise ValueError("Passage tokenization is empty or exceeds the context window")
    if any(tid in special for tid in token_ids):
        raise ValueError("Passage tokenization contains an interior special token")
    if require_candidates is None:
        require_candidates = lang == "en"
    if candidates is None:
        candidates = candidate_manifest(tokenizer, lang)
    forms, candidate_ids, dropped = candidates
    if require_candidates and not forms:
        raise ValueError("No universal candidate resolves to a single reference token")
    inputs = torch.tensor([[prefix, *token_ids]], device=model.device)
    output = model(input_ids=inputs, attention_mask=torch.ones_like(inputs),
                   use_cache=False, output_hidden_states=True, return_dict=True)
    states = output.hidden_states
    layers = config.num_hidden_layers
    if states is None or len(states) != layers + 1 or output.logits.shape[:2] != inputs.shape:
        raise ValueError("Reference must return all text layers and aligned next-token logits")
    ids = torch.tensor(candidate_ids, dtype=torch.long, device=inputs.device)
    targets = inputs[0, 1:]
    stats, tie_count, zero_var_count = token_statistics(output.logits[0, :-1], targets, ids)
    lp, entropy = stats[:, 0], stats[:, 1]
    surprise = -lp
    n = targets.numel()
    k = max(1, math.ceil(n / 4))
    high_index = torch.argsort(surprise, descending=True, stable=True)[:k]
    low_index = torch.argsort(surprise, descending=False, stable=True)[:k]
    features = {
        "radar": summarize_radar(stats, len(text)).cpu(),
        "extra_scalars": summarize_extra(stats, tie_count, zero_var_count).cpu(),
        "role_scalars": summarize_roles(
            tokenizer, token_ids, surprise, entropy, high_index, low_index, lang).cpu(),
    }
    depths = _depths(layers)
    for depth, layer in zip(HIDDEN_DEPTHS, depths, strict=True):
        features[f"mean_l{depth}"] = _pooled_state(states, layer, slice(None)).cpu()
    features["high_l21"] = _pooled_state(states, depths[1], high_index).cpu()
    features["high_l42"] = _pooled_state(states, depths[3], high_index).cpu()
    features["low_l21"] = _pooled_state(states, depths[1], low_index).cpu()

    probs = stats[:, 4:].double()
    observed = (targets[:, None] == ids).sum(dim=0).double()
    expected = probs.sum(dim=0)
    variance = (probs * (1 - probs)).sum(dim=0)
    z = (observed - expected) / (variance + 1e-6).sqrt()
    features.update({
        "opp_o": observed.float().cpu(), "opp_e": expected.float().cpu(),
        "opp_v": variance.float().cpu(), "opp_z": z.float().cpu(),
        "candidate_forms": tuple(forms), "candidate_ids": tuple(candidate_ids),
        "candidate_dropped": list(dropped),
    })
    return features