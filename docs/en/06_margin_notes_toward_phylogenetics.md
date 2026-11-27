# 06 · Margin Notes for Future Travelers: From Osteology to Mechanistic Lineage

> *Part 6 (Epilogue & Open Blueprint) of the LLM Osteology series · [中文版](../zh/06_margin_notes_toward_phylogenetics.md) · Prev: [05 · Chronology & Limits](05_chronology_and_limits.md) · Back to [Overview](../../README.md)*

---

## 1. Closing the Lab Notebook—and Leaving the Margin Wide

Studies 1 and 2 have said everything that 18 blind competition endpoints and 16 controlled bilingual models can honestly say. Rather than stretching this repository into speculative closed-box forensics, we are sealing the completed empirical record at [Essay 05](05_chronology_and_limits.md).

Still, a research notebook shouldn't end with a bare list of unanswered questions—it should also leave behind the **working hypotheses, experimental designs, traps we already mapped, and free supply depots** that might actually let someone crack them. Like a margin note left in an old textbook, this final chapter lays out why naive "LLM phylogenetics" hits a wall, followed by **five concrete, falsifiable paths** that could move this line of work from observational anatomy into mechanistic science.

---

## 2. Why Biological Phylogenetics Breaks Down Literally (Three Walls to Clear First)

Once you see clean family continents in [Essay 01](01_origin_and_three_islands.md) and cross-lingual skeletons in [Essay 03](03_bilingual_skeleton.md), an obvious ambition jumps out: *can we upgrade LLM osteology from phenetics (pairwise distance) into true cladistic phylogenetics—reconstructing evolutionary trees and "bloodline admixture" from prose alone?*

Before trying, any future investigator has to reckon with three structural ways LLMs refuse to behave like biological organisms:

1. **Horizontal gene transfer overpowers vertical descent.** Biological trees work because species inherit DNA vertically and rarely swap organs overnight. LLMs combine slow vertical inheritance (pretraining weights and tokenizers) with massive horizontal transfers: post-training recipes, shared synthetic traces, preference rubrics, and benchmark-driven RLHF. In Study 2, `kimi-k3 → kimi-k3.1-pro` jumped `1.17` Layer-42 units in a single release, and `qwen3.8-max → qwen4-max` cut its English distance to `claude-haiku-5-5` nearly threefold (`1.590 → 0.574`) while leaving its Chinese neighborhood untouched.
2. **Surface "neutral habits" are epigenetic, not fossilized DNA.** In biology, neutral mutations drift slowly. In hosted LLMs, a punctuation or formatting habit can flip in weeks: independent route audits in November 2026 (`name-that-llm-open-pool` v17) caught served Gemini em-dash rates leaping from `0–1%` to `20–70%` within a single month. Any feature that shifts overnight under a silent rollout tracks the *latest wrapper or post-training pass*, not deep ancestry.
3. **The identifiability wall persists—even with weights.** On closed black-box APIs, burning ten times more tokens still cannot strictly separate direct synthetic distillation, shared third-party annotation vendors, and convergent RLHF aesthetic optima. More subtly, **even open weights only witness weight-level inheritance** (continued pretraining or fine-tuning from a shared checkpoint). When a lab trains a fresh architecture from scratch on synthetic outputs from another model (*data-level distillation*), gradient descent from independent random initializations leaves no shared coordinate DNA in parameter space—its residual lives only in the output distribution.

None of this kills the program. It simply tells us to stop treating black-box prose as a courtroom paternity test and start designing **calibrated, falsifiable mechanisms**.

---

## 3. Five Feasible Attack Vectors Worth Trying Next

### Path 1 · Open-Weight Ground-Truth `2×2` Calibration (`Base × Teacher`)
*The single highest-leverage experiment missing from v1—requiring zero closed-API spend.*

Instead of guessing ancestry on closed commercial endpoints, calibrate what `L10 / L21 / L42` and `opp_z` **actually measure** on open-weight checkpoints with public "birth certificates":

| Pretraining Base (Biological Parent) | Native Post-Training | Verified Same-Teacher Distillation (Foster Parent) |
| :--- | :--- | :--- |
| **`Qwen2.5`** | `Qwen2.5-7B / 32B-Instruct` | `DeepSeek-R1-Distill-Qwen-7B / 32B` |
| **`Llama-3.1 / 3.3`** | `Llama-3.1-8B / 3.3-70B-Instruct` | `DeepSeek-R1-Distill-Llama-8B / 70B` |
| **Anchors & Controls** | Teacher itself: `DeepSeek-R1` | Independent reasoning control: `OLMo-3-7B-Think` vs. `OLMo-3-7B-Instruct` (plus `Llama-3` `Base / SFT / DPO / SimPO`) |

Run all cells on the exact same matched prompt panel under **two independent outside-family frozen judges** (e.g., `Gemma-4-E4B` paired with a frozen Mistral or Llama/Qwen base observer not shared with the tested pair) and ask one decisive question:
> **When verified data-level distillation occurs, does `R1-Distill-Llama` stay locked to its pretraining parent (`Llama`), jump to its distillation teacher (`DeepSeek-R1`), or decouple by layer depth—shallow/mid layers tracking base & tokenizer, deep layers tracking the post-training teacher?**

Both outcomes are publishable. Positive layer decoupling turns osteology into a calibrated diagnostic tool; a clean null (verified distillation indistinguishable from independent long-CoT convergence) delivers a definitive empirical falsification of naive stylometric "distillation detectors."

---

### Path 2 · The `Lab vs. Era` Longitudinal Pull (2023 → 2026)
*Testing whether organizational "house style" survives paradigm shifts.*

Using multi-year matched public benchmarks (`Arena-Hard Auto v0.1 / v2.0`, `WildBench-V2`, `EQ-Bench Creative Writing v3`), place multi-generation lines spanning three years onto a shared observer manifold:
- `GPT`: `3.5-turbo → 4 → 4o → 4.1 → 4.5 → o1/o3 → 5.6 → 6`
- `Claude`: `2.0/2.1 → 3 → 3.5 → 3.7 → 4 → 5`
- `Gemini`: `1.0 → 1.5 → 2.0 → 2.5 → 3.x → 4`
- `Qwen` & `Llama` open lines: `Qwen 1.5 → 2 → 2.5 → 3 → 3.8 → 4`; `Llama 2 → 3 → 3.1 → 4`

Quantify variance explained by **Lab family** vs. **Release Era / Paradigm** (2023–24 chat vs. 2025–26 long-CoT reasoning) via prompt-blocked `PERMANOVA` and **Leave-One-Generation-Out (LOGO) family classification** (training regularized shrinkage-LDA family axes on earlier generations and testing whether an unseen newer sibling lands on its family axis).
- If **`Lab > Era`**: labs carry genuine cross-generational invariants (*synapomorphies*) that survive architectural rewrites.
- If **`Era > Lab`**: industry-wide convergence toward a shared post-training optimum dominates lineage—directly quantifying how much apparent "cross-lab similarity" is simply everyone arriving at the same 2026 reasoning register.

---

### Path 3 · Generational Trajectory Vectors ($\Delta = \text{Child} - \text{Parent}$) & Residual-Aware Simplexes
*Canceling base priors to isolate single-generation directional drift.*

Comparing raw centroids mixes base architecture, tokenizer granularity, and latest post-training together. Whenever a true parent-child pair shares the same matched prompt set $P$, compute **prompt-paired generational trajectories**:

$$\Delta_p = x_{\text{child},p} - x_{\text{parent},p}, \qquad \bar{\Delta} = \frac{1}{|P|}\sum_{p \in P} \Delta_p$$

On Study 2's already-archived [`data/study2_gemma_features.npz`](../../data/study2_gemma_features.npz), this immediately unlocks zero-cost directional tests comparing `kimi-k3.1-pro − kimi-k3` and `qwen4-max − qwen3.8-max-0902` against clean in-family controls (`gpt-6-sol − gpt-5.6-sol`, `gpt-6.2-sol − gpt-6-sol`, and pure scale deltas `qwen3.8-max − qwen3.8-27b`):
- Measure directional cosine $\cos(\bar{\Delta}, \mu_{\text{target}} - \mu_{\text{parent}})$ with prompt-blocked bootstrap confidence intervals and **EN ↔ ZH trajectory congruence** (testing whether a single-generation jump points in the *same* cross-lingual direction or splits asymmetrically by language).
- Whenever projecting any endpoint onto a multi-generation family simplex ($\hat{x} = \sum_f \alpha_f \mu_f$ with $\alpha_f \ge 0,\; \sum_f \alpha_f = 1$), **always report the unexplained orthogonal residual** $\|x - \hat{x}\| / \|x\|$ and require cross-judge agreement across two unrelated frozen observers. A truly independent lineage must show up as a large residual rather than being forced into fake hybrid weights.

---

### Path 4 · Screening for True Neutral-Mutation Markers (Where Reward Models Are Blind)
*Separating fragile surface tics from reward-neutral structural invariants.*

Because surface punctuation (like em-dashes) can be rewritten in a single SFT pass, a viable neutral-mutation marker must satisfy **two simultaneous gates**:
1. **Zero benchmark / preference reward**: functionally equivalent choices that human raters and reward models rarely penalize—such as connective micro-substitutions inside `opp_z` (`however / yet / nevertheless`, `therefore / hence / thus`), syntactic attachment preferences in `Layer 1A`, and **high-surprisal tail residual states** (`high_l21 / high_l42`, tokens the frozen base judge finds locally unexpected despite smooth prose).
2. **Temporal stability across snapshots**: surviving unchanged across multiple dated checkpoints of the *same* family before ever being trusted as a lineage marker.

Testing candidate markers against multi-snapshot pairs (`gpt-4o-0513` vs. `0806`, `claude-3-5-sonnet-0620` vs. `1022`, or the 5-sibling Claude panel in Kaggle `ntl-extra-api-passages`) provides a clean empirical filter to discard volatile surface fads automatically.

---

### Path 5 · Controlled Bilingual, Wrapper & Stability Interventions (Study 3B)
*Isolating language-conditioned guardrails ("思想钢印") and predicting behavioral variance.*

To settle Open Questions B and C from [Essay 05](05_chronology_and_limits.md#3-three-open-questions-left-for-anyone-who-picks-this-up-next):
1. **The `2×2` Wrapper & Boundary A/B**: Sample fixed, versioned endpoints across matched EN/ZH prompt pairs varying *(a) bare vs. explicit system prompt* and *(b) neutral control vs. benign boundary-adjacent topics*. **Critical methodological rule**: filter out overt refusal boilerplate and analyze *non-refusal completions* separately—otherwise refusal strings trivially dominate hidden states and prove nothing about subtle implicit drift. Before spending new API calls, calibrate the probe pipeline on existing public controls (`XSTest` same-checkpoint wrapper pairs, `Arena-Hard v0.1`'s `llama-3.1-405b` with vs. without system prompt, `crosslingual-rule-following`'s 10 balanced system-rule states, and `Chinese Do-Not-Answer`'s 2,724 complete 5-model blocks).
2. **Does Cross-Lingual Dispersion Predict Task Variance?** Study 2 observed an intriguing negative correlation between `L21` cross-lingual transfer retention and within-language prompt scatter (`r = -0.4071` EN / `-0.4562` ZH). Because `EQ-Bench Creative Writing v3` logs **3 repeated runs per prompt** and `PPE Best-of-K` logs repeated correctness-labeled draws, future work can directly test whether osteological scatter predicts real run-to-run variance on reasoning and writing benchmarks.

---

## 4. A Zero-API-Cost Supply Map to Start From

One mistake we almost made when planning Study 3 was assuming every new cohort required fresh paid API sampling. Before touching an API key, we programmatically audited Hugging Face, GitHub, and Kaggle and archived **45 verified response-bearing public releases** in [`docs/STUDY3_PUBLIC_CORPORA.md`](../STUDY3_PUBLIC_CORPORA.md).

**Hard hygiene rule learned from Study 2**: *never* stitch together unrelated single-model SFT dumps from Hugging Face—mismatched prompts and wrappers destroy relative geometry. Only touch public corpora that satisfy either **(Class A) Complete-Block Matched-Prompt Panels** or **(Class B) Same-Prompt Blind Paired Arenas**. Six standouts ready on day one:

| Public Release | Class | Verified Scope | Why It Matters for Study 3 |
| :--- | :---: | :--- | :--- |
| **[EQ-Bench Creative Writing v3](https://github.com/EQ-bench/EQ-bench-site/tree/main/results/creative-writing-v3)** *(GitHub, 2026-10-28)* | A | 29 exact shared fiction prompts × 3 repeats (17 audited across all 11 families; 146 leaderboard entries) | Pure long-form prose covering 2026 frontier anchors (`gpt-6-astra`, `claude-opus-5-5`, `gemini-4-argon`, `kimi-k3.1-pro`, `GLM-5.3`, `grok-4.7`, `DeepSeek-V4-Flash`, `Qwen3.8-2.4T`, `gemma-4-31B`) plus built-in within-prompt variance. |
| **[Arena-Hard Auto v0.1 & v2.0](https://huggingface.co/datasets/lmarena-ai/arena-hard-auto)** *(HF, Apache-2.0)* | A | `v0.1`: 76 models × 500 prompts; `v2.0`: 30 models × 750 prompts | Ready-made 2023–2025 multi-generation evolutionary ladder (`GPT 3.5→4.5/o3`, `Claude 2→3.7`, `Gemini 1→2.5`, `Llama 2→4`, `Qwen 1.5→3`), including a built-in `llama-3.1-405b` with/without system-prompt pair. |
| **[WritingBench EN100](https://huggingface.co/datasets?search=writingbench-en100&author=ZachW)** *(HF, 2026-04-27)* | A | 11 open-weight models × 96 complete prompts (`T = 0`) | Clean open-weight outgroup (`Llama-3.1`, `Mistral-Small-3.2`, `Gemma-3`, `Qwen3`, `gpt-oss-20b`) plus matched `OLMo-3-7B-Instruct` vs. `OLMo-3-7B-Think`. |
| **[WritingPreferenceBench](https://huggingface.co/datasets/m-a-p/Writing-Preference-Bench)** *(HF, 2025-10-17)* | B | 26 models, 1,200 EN + 600 ZH matched creative-writing pairs | Closest genre match for EN/ZH prose; includes thinking vs. non-thinking pairs (`Claude-4-Opus`) and same-model cross-cloud routing (`Claude-4-Sonnet` vs. `gcp`). |
| **[WSDM Multilingual Chatbot Arena](https://huggingface.co/datasets/baohao/WSDM-Cup-Multilingual-Chatbot-Arena)** *(HF)* | B | 60 models, 25,211 EN + 4,310 ZH blind battles | Large-scale real-world bilingual replication for first-turn EN/ZH drift across shared model dyads. |
| **[XSTest](https://github.com/paul-rottger/xstest/tree/main/model_completions) · [Chinese Do-Not-Answer](https://github.com/Libr-AI/do-not-answer/tree/main/cdna/model_response) · [Cross-Lingual Rule-Following](https://huggingface.co/datasets/crosslingual-rule-following/model-inference-responses)** | A / C | 450 safe/unsafe prompts; 2,724 ZH 5-model blocks; 10 balanced system-rule states | Zero-cost calibration sets for Study 3B wrapper/rule sensitivity before designing a tight, versioned EN/ZH causal intervention. |

*(Full 45-corpus table, family checklists, licenses, and per-release caveats: [`docs/STUDY3_PUBLIC_CORPORA.md`](../STUDY3_PUBLIC_CORPORA.md); executable task checklist: [`TODO.md`](../../TODO.md).)*

---

## 5. Handing Over the Bench

For now, we are letting `llm-osteology` rest at a clean stopping point. The probes, the frozen statistics, the 41 passing tests, and the honest boundaries are all locked in place.

If you stumble onto this repository months or years from now—with fresher open-weight distillation pairs, a cleaner dual-observer rig, or a sharper mathematical lens than ours—the margin is wide open. Prove one of these paths right, or prove it cleanly wrong; either way, the skeleton will have told us something real.

*(End of series · Return to [Overview](../../README.md), [TODO](../../TODO.md), or [01 · Origin & Three Islands](01_origin_and_three_islands.md).)*
