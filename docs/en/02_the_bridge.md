# 02 · The Bridge: Separating Two Measurement Rooms Without Lying About Either

> *Part 2 of the LLM Osteology series · [中文版](../zh/02_the_bridge.md) · Prev: [01 · Origin & Three Islands](01_origin_and_three_islands.md) · Next: [03 · Bilingual Skeleton](03_bilingual_skeleton.md)*

![Study 2 Forensics Controls and Room A vs Room B Boundary](../../figures/study2_forensics_controls.png)

## 1. How a Positive Control Wrecked the Easy Shortcut

Once Study 1 locked in its three islands, the obvious next step felt effortless: pick up new models from hosted APIs, feed them reconstructed versions of Study 1's 150 prompts, and project them straight onto the Stage 1B / Stage 3 map.

To avoid flying blind, we put a supposed **identical twin** in the first batch: hosted **`qwen3.8-max-0902`**, lined up against Study 1's official **`qwen3.8-max`**. If the pipeline transferred cleanly across corpora, `qwen3.8-max-0902` would walk right back home.

It missed the continent completely.

- **Distance explosion:** Hosted `qwen3.8-max-0902` landed **`1.433008` cosine-distance units** away from Kaggle's official `qwen3.8-max`—its **12th-nearest** official centroid out of 18.
- **Routing collapse:** On prompt-matched holdouts, it routed to official `qwen3.8-max` **`2.7%` of the time in Layer 0b, `2.7%` in Layer 1A, and `1.3%` in Layer 1B**.
- **Typography wiped out:** Its semicolon rate plummeted from **`4.46` to `0.47` per 1,000 words**; its colon rate collapsed from **`5.08` to `0.35`**; matched sentence length dropped by **`-1.518` words/sentence** (`95% CI -2.426 to -0.630`).
- **Batch collapse:** Worse still, when all seven hosted endpoints in that early probe were projected through Study 1's fitted scaler, **all seven landed with `claude-opus-4-6` as their nearest official centroid**.

Why? Reading pairs of passages side by side made the culprit painfully clear. Reconstructed topics recover *what* a competition prompt asked about, not the hidden **register, length fence, or formatting wrapper** the original benchmark used:

- On `p001` and `p008`, Study 1's hidden competition wrapper elicited lyrical prose, while our clean expository reconstruction elicited encyclopedia prose.
- On `p019`, Study 1's official response stayed around `40` words in two sentences (`44` by the archived regex), whereas our wrapper gave `114` words (`deepseek-v4.1-flash`) and `119` (`qwen3.8-max-0902`).

Topic matching controls *subject matter*. It leaves wrapper instructions, decoding defaults, and endpoint snapshots completely confounded with corpus. Pooling classifiers or comparing raw feature coordinates across unaligned corpora does not measure model identity—it measures which room a text came from.

---

## 2. Two Separate Scoring Regimes: Room A vs. Room B

That positive-control crash left us only one honest architectural decision: **never mix Study 1 and Study 2 inside the same classifier or feature scaler.** Instead, build two self-contained rooms and connect them solely through explicit geometry across shared anchors.

| Dimension | Room A · Study 1 (`name-that-llm`) | Room B · Study 2 (`llm-osteology`) |
| :--- | :--- | :--- |
| **Cohort** | 18 frontier LLMs (incl. 4 Gemini, 5 Claude) | **16 frontier LLMs** (Gemini authors excluded) |
| **Corpus & genres** | 2,699 English single-paragraph passages, hidden mixed wrappers | **4,800 bilingual passages** (`150` matched `EN + ZH` across `60 exp / 30 lit / 30 arg / 30 nar`) |
| **Reference X-ray** | **Dual judges**: `Qwen3.5-4B-Base` + `gemma-4-E4B` | **Single outside-family judge**: frozen `google/gemma-4-E4B` only (`rev 11b8250ef`) |
| **Candidate wordlist hygiene** | Includes EDA-tuned Kaggle forms (`" only"`, `" itself"`, `" —"`) | Audited connectives & punctuation (`KAGGLE_ABLATION_EXCLUDED` quarantined) + `43 EN / 26 ZH` exact reversible single tokens |
| **Hidden-state probe** | Mid + last layers + Stage 3B-1b stacks & ModernBERT/DeBERTa | **7 synced FP16 views** (`L10/21/31/42` means + `L21/42` high-surprisal + `L21` low-surprisal) from one clean forward pass |
| **Centering & geometry** | Global standardization over 152 features; `1 - cos` | **Prompt-centered** (`model - cross-model prompt mean`) before equal-genre averaging; study-local CV fitting only |
| **Judge-family neutrality** | Google (`Gemini`) evaluated partly by Google (`Gemma`) | Zero family overlap between 16 evaluated models and frozen judge |

Look closely at three design rules inside Room B that eliminate subtle shortcuts:

1. **Quarantining Study 1 EDA artifacts.** Three forms that turned out curiously diagnostic on Study 1's English prose—`" only"`, `" itself"`, and `" —"`—were isolated in `KAGGLE_ABLATION_EXCLUDED` in [`src/osteology/gemma_probe.py`](../../src/osteology/gemma_probe.py) rather than baked into Study 2's main probe as secret Kaggle overfitting.
2. **Same-prompt centering (`model - cross_model_prompt_mean`).** Even under identical wrappers, argumentative essays naturally invite more colons and different sentence variance than short narratives. Subtracting each prompt's cross-model mean before taking equal-weighted `(1/4 each genre)` averages turns every centroid coordinate into a pure *relative deviation on the exact same question*, rather than raw genre prevalence.
3. **One neutral outside-family judge.** Dropping Gemini from the 16-author panel guarantees that `google/gemma-4-E4B` never scores its own direct family ([Essay 01](01_origin_and_three_islands.md#4-spotlight--the-gemini-island-phenomenon)).

---

## 3. The 50-Topic Pilot: Proving Relative Geometry Transfers Inside a Clean Protocol

Before committing compute to 4,800 bilingual samples across four genres, we needed an intermediate bridge: if raw Study 1 coordinates failed on external APIs, could **relative pairwise geometry** built strictly inside a single clean protocol survive *across languages* and *across unrelated judges*?

We ran an **expository bilingual pilot**: 50 paired English and Chinese topics (`seed_expository_prompts.json` → `pilot_expository_{en,zh}.jsonl`) sampled independently across 7 hosted endpoints. Under prompt-centered last-layer hidden states:

- **Qwen judge (`EN ↔ ZH`):** Pearson Mantel `r = +0.672` (Holm-adjusted `p = 0.01627` over `5,040` exact model permutations).
- **Gemma judge (`EN ↔ ZH`):** Pearson Mantel **`r = +0.841`** (Holm-adjusted `p = 0.00635` over `5,040` exact permutations).
- `qwen3.8-27b` and `qwen3.8-flash` stayed the closest pair in both languages under both independent judges.

Notice the exact twist this stepping stone gave us: **absolute positions across unaligned corpora lie, whereas pairwise geometry within a single controlled corpus transfers tightly even across English and Chinese.** Those 50 expository topics later seeded prompts `p001–p050` of Study 2's 150-prompt panel (audited explicitly via the `fresh_only` `90 EN / 100 ZH` sensitivity mask in [Essay 04](04_wild_api_forensics.md)).

---

## 4. Building the Formal Anchor Bridge (Room A ↔ Room B)

With Room A and Room B cleanly built, only **one sanctioned channel** links the two spaces in [`src/osteology/analysis.py`](../../src/osteology/analysis.py): a scale-free, two-sided Pearson Mantel correlation over the upper-triangle pairwise distances of **shared anchor models**, judged against **all exact whole-model permutations**.

### The Six Shared Anchors

Six models sit in both Study 1 (Room A) and Study 2 (Room B):

1. `qwen3.8-max` (mapped bijectively to `qwen3.8-max-0902` in Room B via `aliases={"qwen3.8-max-0902": "qwen3.8-max"}`)
2. `kimi-k3`
3. `glm-5.3`
4. `gpt-5.6-sol`
5. `gpt-5.6-terra`
6. `gpt-6-astra` *(explicitly sampled into Study 2 so the bridge uses 6 anchors → `6! = 720` exact permutations instead of 5 anchors → `120`)*

During our forensic code audit ([docs/ASTRA_STUDY2_AUDIT.md](../ASTRA_STUDY2_AUDIT.md)), we caught and fixed a silent fallback bug in `shared_anchor_mantel` that could quietly drop `qwen3.8-max` and fall back to 5 anchors when its Study 2 alias didn't match verbatim; the final code asserts `required_anchors=6` and verifies `720` exact permutations. Notice also how cleanly this test handles Study 1's archive: the sole input entering from Room A is the frozen 6×6 slice of `data/study1_aggregate.json` (`data/study1_aggregate.json` → `stage1b.cosine_distances`). Zero classifiers, zero feature scalers, zero raw passages cross the border.

### What Happened on the Bridge? An Honest Null Result

Look at the right panel of [`study2_forensics_controls.png`](../../figures/study2_forensics_controls.png) above—and compare the two sides side by side:

| Bridge Comparison (Exact Permutations) | Mantel `r` | Exact two-sided `p` | Perms | What it compares |
| :--- | ---: | ---: | ---: | :--- |
| **Within-Study Benchmark · Study 2 `arg ↔ exp` (`EN L42`)** | **`+0.891`** | `0.0006` | `1,000`+ | Same protocol, different English genres |
| **Within-Study Benchmark · Study 2 `arg ↔ exp` (`ZH L42`)** | **`+0.924`** | `0.0006` | `1,000`+ | Same protocol, different Chinese genres |
| **Within-Study Benchmark · Study 2 `EN ↔ ZH` (`L42`)** | **`+0.845`** | `0.0001` | `10,000` | Same protocol, different languages |
| **Room A ↔ Room B · EN 1B full 150** | **`+0.154`** | `0.701` | `720` | Kaggle mixed-wrapper 18-model Dual-4B 1B vs Study 2 Gemma 1B |
| Room A ↔ Room B · EN 1B bare Terra (`91` prompts) | `+0.158` | `0.694` | `720` | Excludes high-token Terra rows (`Δr = +0.004`) |
| Room A ↔ Room B · EN 1B 1,000-draw bare-size control | `+0.156` mean | `[0.101, 0.216]` 95% | `720` | Random `91`-prompt draws show the shift is null |
| Room A ↔ Room B · EN 1B expository (`60` prompts) | `+0.126` | `0.608` | `720` | Matches expository-only register (`Δr = -0.028`) |
| Room A ↔ Room B · EN `mean_l42` full | `+0.103` | `0.769` | `720` | Room A 1B vs Room B Gemma Layer 42 |
| Room A ↔ Room B · 5 anchors (`qwen` proxy omitted) | `+0.158` | `0.850` | `120` | Confirms `qwen3.8-max-0902` alone did not sink the bridge |
| Room A ↔ Room B · ZH 1B full / ZH `mean_l42` | `+0.175` / `+0.078` | `0.746` / `0.867` | `720` | Cross-corpus + cross-language baseline |

Across every single sensitivity slice—removing Terra's injected gateway prompts, matching expository genre alone, dropping the `qwen3.8-max` proxy, swapping 1B for Layer 42, or comparing against Chinese—**the Room A ↔ Room B six-anchor correlation sits dead flat around `r = +0.08` to `+0.18` (`p > 0.60`)**.

---

## 5. Why That Null Result Is One of Our Best Findings

It is tempting in a research writeup to wish every correlation came out `+0.80`. Here, **the contrast between `+0.154` (across Room A ↔ Room B) and `+0.845 / +0.924` (inside Study 2) is the exact mathematical proof of our thesis.**

Think about what changes when you walk from Room A across the hallway into Room B:

1. **Wrapper, register, and length regimes differ completely** (mixed Kaggle wrappers vs uniform academic/creative wrappers—already strong enough to knock `qwen3.8-max-0902` `1.433` units off-course).
2. **Room A computes Stage 1B over 152 features dominated by Dual-4B (`Qwen + Gemma`) radar + opportunity z-scores**, including 3 Kaggle-tuned punctuation/connective forms (`" only"`, `" itself"`, `" —"`), centered at the global 18-model mean; **Room B builds Gemma-only 1B over audited non-Kaggle forms**, centered prompt-by-prompt across 16 models.
3. **Host endpoints drift and split in the wild:** Even the same model label does not guarantee identical serving configuration months later (`gpt-5.6-terra` alone carries ~40% ~4.4k-token gateway context in Study 2, and `qwen3.8-max-0902` is an explicit proxy snapshot).

Instead of quietly dropping Room A ↔ Room B from the paper or stretching Study 1's classifier onto Study 2 with duct tape, holding up both halves side by side draws a razor-sharp epistemic line:

- **Inside a single controlled sampling protocol**, model geometry is extraordinarily invariant—holding across genres (`+0.891 / +0.924`) and even across unrelated writing systems (`+0.845`).
- **Across different prompt wrappers, feature scalers, and uncontrolled historical snapshots**, small 6-anchor Euclidean/cosine comparisons break down cleanly (`r = +0.154, p = 0.701`).

With the two rooms cleanly fenced and the boundary marked in ink, we are ready to step inside **Room B**—and look at what `Gemma-4-E4B` actually saw inside those 4,800 English and Chinese passages.

---

> **Continue to [03 · Depth Dissociation & The Bilingual Skeleton](03_bilingual_skeleton.md) →**
> Full anchor breakdown and 1,000-draw control intervals live in [docs/STUDY2_REPORT.md](../STUDY2_REPORT.md) and [`src/osteology/analysis.py`](../../src/osteology/analysis.py).
