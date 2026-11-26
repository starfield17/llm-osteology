# Project TODO · Study 3 Roadmap (LLM Phylogenetics & Controlled Interventions)

> *Open next-stage hypotheses spun out of Study 1 (`docs/en/01_origin_and_three_islands.md`) and Study 2 (`docs/en/05_chronology_and_limits.md`). Written down cleanly before calling it a night.*

---

## 1. Study 3A · LLM Phylogenetics (From Pairwise Distance to Lineage Axes)
*从表型距离（Phenetics）升级到支序谱系与血统混合分解（Phylogenetics / Admixture）*

- [ ] **Zero-cost PoC on existing archives (before spending any new API budget)**
  - Use Study 1's existing 18-model roster (`5 Claude + 4 Gemini + 6 GPT`) to test regularized Fisher LDA / Leave-One-Model-Out family-invariant axes (*synapomorphies* / 家族共衍征) and measure how cleanly cross-generation family signatures survive held-out siblings.
  - Compute first-pass **Generational Trajectory Vectors** (`Δ = Child − Parent`, e.g., `qwen4-max − qwen3.8-max-0902` and `kimi-k3.1-pro − kimi-k3`) directly on `data/study2_gemma_features.npz` in EN and ZH to cancel base-architecture/tokenizer priors and measure pure single-generation directional drift.
- [ ] **Balanced Multi-Generation Anchor Cohort**
  - Expand Study 2's author lineup so every major reference lineage has `≥ 3–4` generations/sizes (**GPT**, **Claude**, **Gemini**) plus an independent open-weight **Outgroup** (e.g., Llama / Mistral base & instruct checkpoints), solving Study 2's `n = 1` Claude and `n = 0` Gemini limitation.
- [ ] **Fourth-Party Neutral Observer(s)**
  - Re-admitting Gemini authors means `google/gemma-4-E4B` can no longer serve as the sole outside-family X-ray. Pair `Gemma-4-E4B` with an independent non-Google / non-OpenAI / non-Anthropic frozen base judge (e.g., Llama or Mistral) and require cross-judge agreement on extracted lineage axes.
- [ ] **Non-Negative Simplex Admixture + Unexplained Residual**
  - Project candidate endpoints onto extracted multi-generation family bases ($\hat{x} = \sum_f \alpha_f \mu_f$ with $\alpha_f \ge 0, \sum \alpha_f = 1$), **always reporting unexplained residual $\|x - \hat{x}\| / \|x\|$** so genuinely independent models cannot be misclassified as hybrids.
- [ ] **Neutral-Mutation Markers (零收益微习惯)**
  - Separate convergent RLHF prose quality from shared neutral micro-habits (functionally equivalent connective swaps, spacing conventions, high-surprisal tail residual biases) that carry zero benchmark reward yet persist across lineage inheritance.
  - Maintain strict epistemic framing: directional **lineage admixture & generational drift diagnostics**, never standalone courtroom proof of training-data provenance.

---

## 2. Study 3B · Cross-Lingual Drift, Stability & Guardrail Interventions
*验证 Study 2 留下的两项双语异常假说（见 `docs/en/04_wild_api_forensics.md` 与 `docs/zh/05_chronology_and_limits.md`）*

- [ ] **Cross-Lingual Drift vs. Behavioral Stability**
  - Test whether `L21` cross-lingual drift magnitude and within-model prompt dispersion (`r = -0.4071 EN / -0.4562 ZH` in Study 2) predict run-to-run / task-to-task output variance on multi-turn reasoning and coding benchmarks.
- [ ] **Controlled Bare vs. Wrapped & Neutral vs. Guardrail-Adjacent A/B**
  - Sample fixed endpoints under *(a) bare vs. explicit system prompts* and *(b) neutral control prompts vs. benign boundary-adjacent prompts* in both EN and ZH to decouple language-conditioned safety/compliance guardrails ("思想钢印") from general EN/ZH RLHF preference recipes.
