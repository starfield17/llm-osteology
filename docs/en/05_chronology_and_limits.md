# 05 · Chronology, Counter-Examples, and Where Osteology Stops

> *Part 5 of the LLM Osteology series · [中文版](../zh/05_chronology_and_limits.md) · Prev: [04 · Wild API Forensics](04_wild_api_forensics.md) · Next: [06 · Margin Notes for Future Travelers](06_margin_notes_toward_phylogenetics.md) · Back to [Overview](../../README.md)*

![Study 2 Bilingual Depth Profile and Cross-Lingual Alignment](../../figures/study2_depth_and_transfer.png)

## 1. Putting the Layer-42 Map Next to the 2026 Calendar

Whenever two competing models end up unusually close inside an unsupervised structural map—like `glm-5.3 ↔ claude-fable-5` (`0.1378`) or `kimi-k3 ↔ gpt-5.5` (`0.1522`) in [Study 1](01_origin_and_three_islands.md)—readers naturally ask the question every AI lab gossip thread wants answered:

> **Are we looking at convergence in RLHF taste, or footprints of cross-model distillation?**

A single snapshot never proves lineage. Still, lining up the **verified 2026 model release dates and public anti-distillation disclosures** beside Study 2's **`L42` geometry** surfaces several striking chronological alignments—alongside equally important **counter-examples** that keep honest science from turning into armchair accusations.

---

## 2. Three Chronological Coincidences — and Two Uncomfortable Counter-Examples

Look strictly at observable dates and frozen `L42` cosine distances (`data/study2_plot_cache.json`):

### Alignment 1 · `Kimi-K3` (Jul 16) → OpenAI Disruption (Jul / Disclosed Sep 30) → `Kimi-K3.1-Pro` (Oct 23)
- `GPT-5.6` launched on **July 9, 2026**, followed a week later by `Kimi-K3` on **July 16, 2026**. In Study 2 `L42`, `kimi-k3` sits snugly inside the `Qwen3.8` cluster (`qwen3.8-flash 0.179 EN`, `qwen3.8-27b 0.187 ZH`)—nowhere near `GPT-5.6-Sol` (`1.429 EN / 1.527 ZH`).
- In **late July 2026** (publicly disclosed **September 30, 2026**), OpenAI disrupted an alleged ~24M-token reasoning-extraction campaign attributed to Moonshot.
- On **October 23, 2026**, `Kimi-K3.1-Pro` released. Its `L42` coordinates do not drift incrementally from `Kimi-K3` (`1.168 EN / 1.195 ZH` away from `Kimi-K3` itself): instead, **`gpt-5.6-sol` becomes `kimi-k3.1-pro`'s #1 nearest neighbor in BOTH English (`0.318`) and Chinese (`0.354`)**, with `gpt-6-astra` (Sep 3 release) right beside it (`0.418 EN / 0.357 ZH`)—while staying far farther from `GPT-6-Sol` (Sep 22, `0.669 EN / 0.595 ZH`) and `GPT-6.2-Sol` (Nov 17, `0.873 EN / 0.742 ZH`)!

### Alignment 2 · `Claude Opus 5` (Jul 24) → `GLM-5.3` (Aug 14) → Anthropic Disclosure (Sep 10–11)
- `Claude Opus 5` arrived on **July 24, 2026**. Three weeks later, `GLM-5.3` arrived on **August 14, 2026**. On **September 10–11, 2026**, Anthropic and CISA disclosures publicly detailed large-scale distillation attempts across mid-2026.
- Across both Study 1 (`glm-5.3-flash ↔ claude-fable-5` at `0.1378`, `glm-5.3 ↔ claude-opus-5` as Opus 5's #1 centroid at `0.5333`) and Study 2 English `L42` (`glm-5.3` sits **`0.235`** from `claude-haiku-5-5`, its #1 neighbor), GLM and Claude stay persistently intertwined.

### Alignment 3 · Mid-Year Qwen Disclosures (Sep 10–11) → `Qwen3.8-Max` (Aug) vs. `Qwen4-Max` (Nov 16)
- `Qwen3.8-Max` (`Aug 2026`) sits **`1.590` cosine units** from `claude-haiku-5-5` in Study 2 English `L42`—essentially across the map.
- After Anthropic's May–July 151M-query disclosure (`Sep 10–11`), **`Qwen4-Max`** arrives on **November 16, 2026**: in English `L42`, its distance to `claude-haiku-5-5` drops nearly threefold (`1.590 → 0.574`) and its #1 English neighbor becomes `glm-5.3` (`0.391`), even while its Chinese `L42` remains anchored right beside `qwen3.8-max-0902` (`0.282`; see [Essay 04](04_wild_api_forensics.md#4-case-3--14-coherent-models-vs-two-sharp-bilingual-splitters)).

### Now Look at the Counter-Examples (Why You Must Not Jump to Verdict)
If structural osteology were a naive "distillation detector," these two counter-examples would vanish cleanly. They do not:

1. **`deepseek-v4.1-flash` (Sep 9–10, 2026):** Despite being explicitly named in major February and September 2026 distillation disclosures, `deepseek-v4.1-flash` sits **far away** from both `claude-haiku-5-5` (`1.431 EN`) and every `GPT` model (`1.451–1.841 EN`) in Study 2 `L42`, clustering tightly with `kimi-k3` (`0.322`) and `qwen3.8` variants (`0.328–0.379`). Whatever synthetic traces may or may not exist in pretraining mixtures, Study 2's neutral prose does **not** place it near US frontier labs.
2. **`qwen3.8-2.4t-a95b` (Open-weight thinking model):** In `L42`, this open-weight thinking endpoint leans toward `kimi-k3.1-pro` (`0.417 EN`), `gpt-5.6-terra` (`0.424 EN / 0.326 ZH`), `gpt-5.6-sol` (`0.560 EN / 0.371 ZH`), and `grok-4.7` (`0.303 ZH`). Reasoning-heavy RLHF and shared public web-era synthetic data produce similar deep geometry convergence on their own!
3. **Gateway context confounds surface & deep baselines alike:** As [Essay 04](04_wild_api_forensics.md) proved with `gpt-5.6-terra` (`hi/lo` AUC `0.787` EN `0b`, `0.715` `L42`) and `grok-4.7-build` (`~1,290`-token fixed upstream wrapper), deployed API behavior is always `weights × wrapper × decoding`.

---

## 3. Three Open Questions Left for Anyone Who Picks This Up Next

We are intentionally leaving **three unsolved questions** standing cleanly on the workbench—flagged candidly because **150 neutral 4-genre passages cannot isolate them, and pretending otherwise would overclaim our data**:

### Open Question A · Does Structural Proximity Reflect Cross-Model Distillation, Shared Synthetic Recipes, or Convergent RLHF?
Study 2 surfaces striking **chronological & geometric coincidences** (`Kimi-K3.1-Pro` snapping directly onto the `GPT-5.6-Sol / GPT-6-Astra` neighborhood right after the July timing window; `Qwen4-Max` shifting English—but not Chinese—toward `GLM-5.3 / Claude`), right next to strong counter-examples (`DeepSeek-v4.1-Flash` sitting far outside US clusters).

What **osteology can do** is flag *which pairs behave almost indistinguishably under a neutral frozen probe* (`Mantel r`, `L21` vs `L42` profiles, bilingual asymmetry). What **osteology cannot do** without training logs, data hashes, or weight/watermark audits is separate:
- direct synthetic-trace distillation from a specific teacher;
- shared downstream data vendors / open synthetic datasets ingested by multiple labs at the same time;
- independent reinforcement learning converging on the same English prestige prose or reasoning scaffolding.

Settling Question A belongs to **provenance forensics** (token-watermark survival, rare-failure-mode replication, and controlled ablation of RLHF style rewards), not blind stylometry alone.

### Open Question B · Does Cross-Lingual Drift Magnitude Measure a Model's Own Behavioral Stability?
Independent of *why* two languages diverge, **how big the cross-lingual drift is** correlates noticeably with **how widely a model scatters across prompts in monolingual space** (`L21` transfer retention vs. prompt-centered dispersion: **`r = -0.4071` EN / `-0.4562` ZH**). Consistent endpoints (`qwen3.8-flash` `0.239 / 0.253`, `qwen3.8-27b` `0.261 / 0.253`, `gpt-6.2-sol` `0.335 / 0.379`) anchor both low scatter and `76%–88%` transfer retention, whereas `deepseek-v4.1-flash`—which has both the steepest cross-lingual drop (`+37.7 pp`, down to `21.0%` retention) and documented external complaints over compressed KV-cache "phase sensitivity" and rapid snapshot/routing churn—also shows high prompt dispersion (`0.689 / 0.730`). Yet `qwen3.8-2.4t-a95b` breaks the clean pattern (`0.704 / 0.680` scatter with `82.2%` retention), leaving an intriguing open test: **does cross-lingual drift predict run-to-run / task-to-task output variance on benchmarks?**

### Open Question C · Can Cross-Lingual Transfer Retention Isolate Language-Conditioned Guardrails?
Why did `14/16` models preserve `64.6%–87.6%` of their identity across English and Chinese at `L21` (up to `92.0%` `ZH→EN` on `gpt-6.2-sol`) and `r = +0.841 to +0.980` at `L42`, while `deepseek-v4.1-flash` collapsed to **`21.0%` retention** (`r = +0.318`) and `qwen4-max` kept `68.5%` retention yet plunged to **`r = +0.094`**?

As laid out in [Essay 04](04_wild_api_forensics.md#5-open-questions-left-on-the-bench-drift-stability-guardrails-and-post-training), **language-conditioned safety/compliance guardrails** are one genuine candidate mechanism—alongside asymmetric EN/ZH RLHF preference recipes and base-corpus balance—that future work can isolate cleanly via a **Study 3 intervention**:
- test fixed endpoints under *(bare vs. explicit system prompt)* and *(matched neutral prompts vs. topic-adjacent trigger prompts)* in both EN and ZH;
- ask whether cross-lingual `L21` retention and `L42` row alignment shrink selectively on guardrail-sensitive conditions relative to neutral controls like `qwen3.8` (`r = +0.902–0.905`).

---

## 4. What Osteology Does Establish

Strip away speculation, and here is the bedrock that survives every audit in this repository:

1. **Models keep deep structural skeletons even after words vanish.** Pure syntax, reversible opportunity residuals, and middle-layer activations of a single frozen 4B observer (`Gemma-4-E4B`, zero family overlap with the 16 test models) separate 16 endpoints at **`57.67%` EN / `51.67%` ZH** (`61.28% / 53.54%` equal-genre; `9.8× / 8.6×` chance) and keep **`94.48%`** of Study 1's 2,699 passages locked inside three continents.
2. **Depth separates surface tells (`L21`) from cross-lingual geometry (`L42`).** Gemma Layer 42 aligns English and Chinese 16×16 model geometries at **`r = +0.8452` (`p = 0.0001`)** and preserves **`r = +0.891` EN / `+0.924` ZH** across contrasting genres, allowing zero-shot cross-lingual model identification at **`41.63%` `ZH → EN`** (`p = 0.0001`).
3. **Protocol boundaries are real—and measurable.** Mixing unaligned historical wrappers wrecks cross-corpus probes (`qwen3.8-max-0902` landing `1.433` units away; Room A ↔ Room B six-anchor Mantel **`r = +0.154, p = 0.701`**), while within a single controlled protocol relative geometry holds across languages, genres, and even mid-stream gateway splits (`gpt-5.6-terra` invariant at `EN L42`).

If you decide to push this further—testing Study 3 guardrail perturbations, adding fresh 2027 endpoints under the exact 150-prompt schema, or plugging a second outside-family observer beside `Gemma-4-E4B`—everything you need to run the probes and audit every number is already sitting cleanly in [`src/osteology`](../../src/osteology), [`scripts/`](../../scripts), and [`docs/STUDY2_REPORT.md`](../STUDY2_REPORT.md). For our concrete critique of naive LLM phylogenetics, five falsifiable attack vectors (`Base × Teacher` open-weight 2×2 calibration, `Lab vs. Era` longitudinal pull, generational $\Delta$ trajectories, neutral-mutation filters, and Study 3B interventions), and a verified map of 45 zero-API-cost public corpora, continue to the epilogue: **[06 · Margin Notes for Future Travelers](06_margin_notes_toward_phylogenetics.md)**.

*(Next: [06 · Margin Notes for Future Travelers](06_margin_notes_toward_phylogenetics.md) · Return to [README](../../README.md).)*
