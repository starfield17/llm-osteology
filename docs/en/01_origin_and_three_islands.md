# 01 · From a Competition Side Quest to Three Continents (and the Gemini Island)

> *Part 1 of the LLM Osteology series · [中文版](../zh/01_origin_and_three_islands.md) · Next: [02 · The Bridge](02_the_bridge.md)*

![Four-Layer Representation Evolution in Study 1](../../figures/study1_four_layer_evolution.png)

## 1. The Coincidence That Started Everything

Every clean-looking empirical project has a messy origin story it usually hides in an appendix. Ours happened in the middle of a Kaggle blind-authorship playground (`name-that-llm`): **18 frontier models, 150 prompts, 2,699 single-paragraph English passages**, evaluated strictly with 5-fold `GroupKFold(prompt_id)` so a classifier could never win by memorizing topic keywords.

We did not set out to build a bilingual geometry lab. At first we only wanted to understand why our surface classifiers kept making the exact same weird mistakes. Whenever a GLM passage missed its true label, it kept falling onto a Claude variant. Conversely, whenever we stripped lexical clues down to bare typography, dependency trees, or token probabilities under frozen open-weight 4B reference models, `gemini` barely blinked—while `kimi-k3`, `qwen3.8-max`, and `gpt` kept crowding the same corner.

Once you notice something like that in confusion matrices, a classification leaderboard stops being the point. You stop asking *"can I squeeze 0.3% more log loss?"* and start asking a much weirder anatomical question:

> **If you peel away vocabulary, rhetorical flair, and topic words layer by layer, what skeletal structure actually stays behind—and which models share the same bones?**

---

## 2. Four Layers of Osteology

Study 1 marched through four deliberately nested layers of ablation on those same 2,699 passages (random 18-way chance is `5.56%`):

| Layer | What the classifier sees | 18-class OOF BA | Log loss | Family BA |
| :--- | :--- | ---: | ---: | ---: |
| **0b** | Character 3–5 n-grams + punctuation & typography rates | `0.3504` | `1.9429` | `0.5860` |
| **1A** | Lexical-free spaCy POS tags, dependency arcs & clause rhythm | `0.2463` | `2.3646` | `0.4520` |
| **1B** | Frozen `Qwen3.5-4B-Base` + `gemma-4-E4B` radar & opportunity residuals (`152` dims) | `0.2638` | `2.4420` | `0.5053` |
| **Stage 2** | Fine-tuned `ModernBERT-large` + `DeBERTa-v3-large` blended with Stage 1 logit stack | `0.4194` | `1.5747` | `0.6564` |
| **Stage 3A** | Stage 2 stack + full-passage residual head | `0.4527` | `1.5017` | `0.6707` |
| **Stage 3B-1b** | Stage 3A-full + all 6 frozen `Qwen4B` hidden-state views (**best BA**) | **`0.4857`** | `1.4236` | **`0.6971`** |
| **Stage 3B-1b (Dual)** | Stage 3A-full + all 12 frozen `Dual-4B` hidden-state views (**best log loss**) | `0.4856` | **`1.4173`** | — |

Three engineering sanity checks on Stage 1B and Stage 3 turned out just as informative as the climb itself:

1. **Opportunity adjustment (`opp_z`) matters.** Raw punctuation counts lie whenever one model prefers longer paragraphs or different discourse frames. Comparing observed counts against teacher-forced next-token expectations under a frozen 4B model—normalized cleanly via `z = (O - E) / sqrt(V + 1e-6)`—lifted 1B from `0.1889` (radar-only) and `0.2245` (residual-only) to `0.2638` joint (`0.5053` family BA), and pushed the within-family GPT-5.6 trio oracle from `154/450` to `167/450`. Even better, our two unrelated 4B observers (`Qwen3.5-4B-Base` and `Gemma-4-E4B`) showed positive cross-reference correlation across **all 52 shared candidate forms**, with `36/52` forms hitting `≥ 0.80` on all four Pearson/Spearman residual checks.
2. **Frozen X-rays beat fine-tuning an X-ray.** When we trained a `Qwen4B` LoRA standalone probe in Stage 3B-2 on Fold 0, Epoch 5 reached `0.4370` BA and `1.9988` log loss on 540 held-out passages—trailing the frozen full stacks (`0.4870` and `0.4907` BA on that same fold) and triggering our preregistered **Kill** gate. Freezing the observer prevents the probe from overfitting to topical idioms in 120 training prompts.
3. **Close cousins split differently at surface vs depth.** `glm-5.3` vs `claude-opus-5` sits `0.5333` apart in 1B centroid geometry yet separates at `0.864` Stage 2 AUC (`0.892` at 3B-1b), whereas `gpt-5.6-sol` vs `gpt-5.6-terra` jumps from `0.670` (Stage 2) to `0.755` once Dual-4B frozen hidden states enter.

![18-Model Stylistic Geometry in Frozen 4B Space](../../figures/study1_18model_centroid_matrix.png)

---

## 3. Three Continents Refuse to Dissolve

Look at the 18×18 standardized Stage 1B distance matrix above—built purely from 152 lexical-free probability radar and residual expectations with zero task labels touching the geometry. Nobody sorted those models by corporate press release; we sorted them by the empirical neighborhoods they fell into:

1. **Island 1 · Claude × GLM (7 models)**: `claude-fable-5`, `glm-5.3-flash`, `claude-opus-4-8`, `claude-opus-4-6`, `claude-sonnet-5`, `glm-5.3`, `claude-opus-5`.
   Notice the red-starred mutual twin right at the top: `glm-5.3-flash ↔ claude-fable-5` (`0.1378` cosine distance—tighter than `claude-opus-4-8 ↔ claude-opus-4-6` at `0.1821`). Even `claude-opus-5` finds `glm-5.3` (`0.5333`) as its single nearest centroid across all 17 rivals.
2. **Island 2 · Gemini (4 models)**: `gemini-3.1-pro-preview`, `gemini-3.6-flash`, `gemini-3.7-flash`, `gemini-3.8-flash`.
3. **Island 3 · GPT × Kimi × Qwen (7 models)**: `kimi-k3`, `gpt-5.5`, `gpt-5.6-terra`, `gpt-5.6-sol`, `gpt-6-astra`, `qwen3.8-max`, `gpt-5.6-luna`.
   Here `kimi-k3 ↔ gpt-5.5` lock into another cross-lab mutual pair at `0.1522` cosine distance—almost triple closer than `qwen3.8-max` sits to its nearest neighbor `gpt-5.5` (`0.4223`, while retaining `56.0%` Layer 0b recall on its own).

When Stage 3B-1b makes 18-way out-of-fold predictions across all `2,699` passages, **`2,550 / 2,699` (`94.48%`) stay inside their true continental boundary**: `986/1,049` (`93.99%`) in Claude × GLM, `585/600` (`97.50%`) in Gemini, and `979/1,050` (`93.24%`) in GPT × Kimi × Qwen.

![Stage 3B-1b 18x18 Confusion Atlas](../../figures/study1_stage3_confusion_atlas.png)

---

## 4. Spotlight · The Gemini Island Phenomenon

Among all three continents, **Island 2 is a class of its own**. While Claude × GLM trades cross-lab twins (`glm-5.3-flash ↔ claude-fable-5`) and GPT × Kimi × Qwen crowds densely together (`kimi-k3 ↔ gpt-5.5`), Gemini builds an almost impermeable moat—both inward and outward:

| Routing Metric (600 Gemini / 1,050 Island-3 passages) | Layer 0b | Layer 1A | Layer 1B | Stage 2 | Stage 3A | Stage 3B-1b |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Gemini → Gemini self-retention** | `93.33%` | `87.50%` | **`83.17%`** | `97.67%` | **`98.00%`** | `97.50%` |
| **GPT/Kimi/Qwen → Gemini leakage** | `4.19%` | `7.43%` | `7.52%` | **`0.29%`** | `0.48%` | `0.57%` |

Look closely at those numbers:

- **Even without a single English word (`1A` pure syntax and `1B` pure frozen surprisal)**, `87.50%` and `83.17%` of Gemini passages refuse to cross the ocean.
- **Zero external ambassadors.** Across all four Gemini models in Stage 1B, there are **`0/4` cross-island #1 nearest neighbors**. Their closest external peer (`gemini-3.8-flash` to `kimi-k3` at `0.4132`, `gpt-5.5` at `0.4966`) still sits over **twice as far** as Flash siblings sit from one another (`0.1848` between `3.7-flash` and `3.8-flash`), while `gemini-3.1-pro-preview` doesn't let any non-Gemini model closer than `0.6410`.
- **Distinct skeletal ticks.** Why does `Gemma-4-E4B` recognize the Gemini Island before touching topic words? On Study 1 opportunity residuals under Gemma, Gemini pulls sharply away on **period over-usage (`pooled Cohen's d = +1.26`)**, **lower token density (`d = -1.06`)**, and **near-abstinence from em-dashes (`d = -0.78`)**. Look directly at the raw counts per 1,000 words: the four Gemini models emit `0.00, 0.00, 0.11, 0.00` em-dashes (`—`) per 1,000 words—while every member of Claude × GLM sits between `12.01` and `14.38`. Yet Gemini isn't monotone inside its own walls: `gemini-3.1-pro-preview` reaches `121/150` (`80.7%`) exact recall in Stage 3B-1b (`148/150` inside Gemini), whereas `gemini-3.7-flash` (`38.0%`) and `gemini-3.8-flash` (`48.0%`) trade confusions tightly (`0.621` Stage 2 AUC, nudging only to `0.624` in the strongest `3A-lite + Dual-4B` stack).

And notice the methodological consequence this anomaly handed us. We used `google/gemma-4-E4B` as one of our frozen 4B judges in Study 1—an open-weight cousin from the same broader Google ecosystem. Could shared pretraining priors or tokenizer calibration sharpen how `Gemma` perceives `Gemini`, even though Study 1's dual-judge agreement checked out on shared forms? When we rebuilt everything for Study 2, **that question settled our first rule**:

> **Because the Gemini Island was so clean—and so close to our probe's own lineage—we excluded Gemini models from Study 2's author lineup altogether and elevated `google/gemma-4-E4B` as a strictly outside-family neutral X-ray.**

Before we could photograph 16 new models through that neutral X-ray, however, one more accident stood in our way: our first attempt to bridge Study 1 directly to external hosted APIs crashed head-first into a wall.

---

> **Continue to [02 · The Bridge: Separating Two Measurement Rooms Without Lying About Either](02_the_bridge.md) →**
> Or dive into the full Study 1 data tables in [docs/STUDY1_KAGGLE_CLUES.md](../STUDY1_KAGGLE_CLUES.md).
