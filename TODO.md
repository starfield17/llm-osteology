# Project TODO · Study 3 Roadmap (LLM Phylogenetics & Controlled Interventions)

> *Open next-stage hypotheses spun out of Study 1 (`docs/en/01_origin_and_three_islands.md`) and Study 2 (`docs/en/05_chronology_and_limits.md`). Written down cleanly before calling it a night.*

---

## 1. Study 3A · From "LLM Phylogenetics" to Falsifiable Mechanistic Calibration
*为什么生物谱系学不能直接照搬——以及留给后人最锋利的两把可证伪手术刀*

> **Epistemic Pushback (2026-11-27 Critical Review):** Biological phylogenetics relies on vertical tree inheritance plus slow neutral DNA drift. LLMs are not Darwinian trees—they are closer to **horizontal gene transfer (HGT) + convergent engineering + epigenetic wrappers**. Even seemingly "neutral" typography habits (such as em-dash rates) can jump from `0–1%` to `20–70%` in a single month after a post-training or system-prompt update. On closed black-box APIs, burning more tokens still hits an **identifiability wall** (and even inspecting raw weights only witnesses weight-level inheritance, not data-level synthetic distillation).
>
> Rather than using closed-box admixture proportions to "prove" who distilled whom, the sharpest path forward is to flip the question into **two cleanly falsifiable, zero-overclaim mechanistic tests**:

- [ ] **Priority Test 1 · Ground-Truth 2×2 Calibration (`Base × Teacher` on Open Weights)**
  - Stop guessing on closed models first—use open-weight checkpoints with public "birth certificates" to calibrate what osteology probes *actually* measure across layer depth (`L10 / L21 / L42` & `opp_z`):
    - **Orthogonal 2×2**: different pretraining bases (`Qwen2.5-7B-Instruct`, `Llama-3.1-8B-Instruct`) × native instruct vs. **known data-level distillation from the same teacher** (`DeepSeek-R1-Distill-Qwen-7B`, `DeepSeek-R1-Distill-Llama-8B`), anchored against the teacher itself (`DeepSeek-R1`) plus an independent reasoning control (`OLMo-3-7B-Think` vs. `OLMo-3-7B-Instruct`).
    - **Decisive question**: When verified synthetic distillation happens, do `L10 / L21 / L42` follow the **biological parent (base pretraining/tokenizer)**, get overwritten by the **foster parent (post-training/distillation teacher)**, or **decouple by depth** (base in shallow/mid layers, teacher in deep layers)? Both positive decoupling and a clean null (distillation indistinguishable from independent long-CoT convergence) are high-value results.
- [ ] **Priority Test 2 · `Lab vs. Era` Longitudinal Pull (2023 → 2026)**
  - Across multi-year matched public corpora (`Arena-Hard Auto v0.1/v2.0`, `EQ-Bench Creative Writing v3`, `WildBench-V2`, `WritingBench EN100`; see [`docs/STUDY3_PUBLIC_CORPORA.md`](docs/STUDY3_PUBLIC_CORPORA.md)), place multi-generation lines (`GPT 3.5→4→4o→4.1→5.6→6`, `Claude 2→3→3.5→4→5`, `Gemini 1.5→2.5→4`, `Qwen 1.5→2.5→3→4`, `Llama 2→3→4`) under dual neutral frozen judges.
  - **Decisive question**: Across the paradigm shift from 2023–24 chat to 2025–26 long-CoT reasoning, does **Lab identity (跨代家风)** survive held-out generations (`Lab > Era`), or does **Era convergence (范式趋同)** overpower bloodline altogether (`Era > Lab`)?
- [ ] **Zero-cost PoC on existing archives (before spending any new API budget)**
  - Use Study 1's existing 18-model roster (`5 Claude + 4 Gemini + 5 GPT` + `2 GLM + 1 Kimi + 1 Qwen`) with **both** archived 4B judges (`Gemma-4B` and `Qwen3.5-4B`) to test regularized Fisher LDA / Leave-One-Model-Out family-invariant axes (*synapomorphies* / 家族共衍征) and measure how cleanly cross-generation family signatures survive held-out siblings.
  - Compute first-pass **Generational Trajectory Vectors** (`Δ = Child − Parent`, e.g., `qwen4-max − qwen3.8-max-0902` and `kimi-k3.1-pro − kimi-k3`) directly on `data/study2_gemma_features.npz` in EN and ZH to cancel base-architecture/tokenizer priors and measure pure single-generation directional drift.
- [ ] **Public Zero-API-Cost Corpus Shortlist ([`docs/STUDY3_PUBLIC_CORPORA.md`](docs/STUDY3_PUBLIC_CORPORA.md))**
  - Archived 45 programmatically verified response-bearing releases across GitHub, Hugging Face, and Kaggle (15 Class A matched panels, 8 Class B paired arenas, 22 Class C provenance pools) as reusable Study 3A/3B candidates before spending new API budget—notably **EQ-Bench Creative Writing v3** (2026-10-28, all 11 families on 29 exact shared prompts × 3 repeats), **WritingBench EN100** (11 open-weight models, `T=0`), **WritingPreferenceBench** (EN/ZH 1,800 prose pairs), **WSDM Multilingual Arena** (25k EN + 4.3k ZH), **Arena-Hard Auto v0.1/v2.0**, plus **XSTest / CDNA / crosslingual-rule-following** for Study 3B calibration.
- [ ] **Balanced Multi-Generation Anchor Cohort & Fourth-Party Neutral Observer(s)**
  - Whenever Gemini authors are re-admitted, `google/gemma-4-E4B` can no longer serve as the sole outside-family X-ray. Pair `Gemma-4-E4B` with an independent non-Google / non-OpenAI / non-Anthropic frozen base judge (e.g., Llama, Mistral, or Qwen) and require cross-judge agreement on extracted axes.
  - When projecting candidates onto a non-negative family simplex ($\hat{x} = \sum_f \alpha_f \mu_f$ with $\alpha_f \ge 0, \sum \alpha_f = 1$), **always report unexplained residual $\|x - \hat{x}\| / \|x\|$** and interpret it strictly as *behavioral similarity under the chosen basis*, never standalone courtroom proof of training-data provenance.

---

## 2. Study 3B · Cross-Lingual Drift, Stability & Guardrail Interventions
*验证 Study 2 留下的两项双语异常假说（见 `docs/en/04_wild_api_forensics.md` 与 `docs/zh/05_chronology_and_limits.md`）*

- [ ] **Cross-Lingual Drift vs. Behavioral Stability**
  - Test whether `L21` cross-lingual drift magnitude and within-model prompt dispersion (`r = -0.4071 EN / -0.4562 ZH` in Study 2) predict run-to-run / task-to-task output variance on multi-turn reasoning and coding benchmarks.
- [ ] **Controlled Bare vs. Wrapped & Neutral vs. Guardrail-Adjacent A/B**
  - Sample fixed endpoints under *(a) bare vs. explicit system prompts* and *(b) neutral control prompts vs. benign boundary-adjacent prompts* in both EN and ZH to decouple language-conditioned safety/compliance guardrails ("思想钢印") from general EN/ZH RLHF preference recipes.
