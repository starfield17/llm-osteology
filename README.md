# LLM Osteology

> **Peeling off surface prose to map the syntactic, probabilistic, and cross-lingual skeletons of frontier LLMs.**

*Read this in [简体中文](README.zh-CN.md) · Compiled Monograph PDFs: [English PDF](paper/llm_osteology_en.pdf) · [简体中文 PDF](paper/llm_osteology_zh.pdf) · Companion Supply-Chain & Governance Monograph: [`llm-political-economy`](https://github.com/starfield17/llm-political-economy).*

![Study 2 English L42 Stylistic Atlas](figures/study2_en_atlas.png)

## How a Side Quest Turned Into an Anatomy Lab

This repository did not start as a clean benchmark. It started as a hunch inside a Kaggle blind-authorship playground (`name-that-llm`): after training surface text classifiers on 18 frontier models, we kept wondering why `glm-5.3` and `claude` variants confused each other even when topic vocabulary vanished. So we stripped away content words altogether—first down to bare punctuation and character n-grams, then pure dependency syntax, then token-level surprisal and residuals under frozen 4B reference models.

The islands refused to dissolve. Gemini kept locking onto Gemini (`97.5%` retention at Stage 3B-1b), GLM kept bleeding into Claude, and `qwen`, `kimi`, and `gpt` crowded onto the third continent.

Then we tried something obvious—and fell straight into a methodological trap. When we generated fresh passages from a hosted `qwen3.8-max` positive control against reconstructed competition topics and fed them into the Study 1 pipeline, our supposed identical twin landed `1.433` cosine-distance units away, ranking 12th out of 18 official models. Nothing was broken in the classifier; the hidden prompt wrapper, register, and length envelope had silently moved the floor underneath us.

That crash forced us to split the project cleanly into **two strictly isolated measurement rooms**:

- **Room A (Study 1)** preserves the 18-model, 2,699-passage blind competition clues under mixed competition wrappers and dual 4B judges.
- **Room B (Study 2)** rebuilds the experiment from scratch: **16 frontier models × 150 matched English and Chinese prompts across 4 genres = 4,800 controlled passages**, photographed through a **single outside-family frozen X-ray (`google/gemma-4-E4B`)** with Gemini authors removed from the lineup.

And along the way, real-world API anomalies kept turning the lab into a live forensics desk: a gateway split inside `gpt-5.6-terra`, 30 Chinese responses truncated to 1–4 characters by `glm-5.3`'s thinking cap, `grok-4.7`'s Chinese surface collapse rescued at Gemma Layer 42, and two models (`deepseek-v4.1-flash` and `qwen4-max`) whose English and Chinese behavioral neighborhoods drift apart even while 14 peers stay locked together.

---

## Six-Part Essay Series (`docs/en/`)

Each essay tells one arc of the investigation, links forward and back to its siblings, and stays anchored to the audited data files and frozen figures:

1. **[01 · From a Competition Side Quest to Three Continents (and the Gemini Island)](docs/en/01_origin_and_three_islands.md)**
   How stripping surface words in `name-that-llm` revealed a three-island map (`94.5%` within-island routing across 2,699 passages), why **the Gemini Island** became our most striking empirical clue—and why it cost Gemini its seat in Study 2.
2. **[02 · The Bridge: Separating Two Measurement Rooms Without Lying About Either](docs/en/02_the_bridge.md)**
   Why Study 1 and Study 2 run incompatible scoring engines, how a `qwen3.8-max` positive-control wreck killed naive cross-corpus pooling, how a 50-topic pilot built the stepping stone, and what the formal 6-anchor Room A ↔ Room B Mantel test (`r = +0.154, p = 0.701`) actually settles.
3. **[03 · Depth Dissociation & The Bilingual Skeleton](docs/en/03_bilingual_skeleton.md)**
   Inside Study 2's 4,800 passages: why Gemma Layer 21 (`57.67%` EN / `51.67%` ZH 16-way BA) spots *individual endpoints*, while Layer 42 compresses English and Chinese into an almost congruent family geometry (`Mantel r = +0.845, p = 0.0001`), enabling zero-shot `ZH → EN` model identification at `41.63%` (`6.7×` chance) and `r = +0.891 / +0.924` cross-genre stability.
4. **[04 · Forensics in the Wild: Split Gateways, Surface Collapse, and Bilingual Drift](docs/en/04_wild_api_forensics.md)**
   Dissecting every weird anomaly we tripped over in hosted APIs: `gpt-5.6-terra`'s ~60/40 prompt-token split, `grok-4.7-build`'s fixed upstream context and `+44.5 pp` Layer-42 Chinese rescue, `glm-5.3`'s 30 thinking-cap casualties, and the two bilingual outliers (`deepseek-v4.1-flash` and `qwen4-max`), including what language-conditioned guardrails can and cannot explain.
5. **[05 · Chronology, Supply-Chain Beta, and the Two-Way Limits of Osteology](docs/en/05_chronology_and_limits.md)**
   Juxtaposing 2026 release dates and verified threat-intelligence disclosures against Study 2 Layer-42 proximity, establishing **two-way unidentifiability** (both false positives and domain-isolated / style-scrubbed false negatives), and summarizing the macro **industry-beta supply-chain evidence** (expanded into our standalone sister monograph [`llm-political-economy`](https://github.com/starfield17/llm-political-economy): ~$500M legitimate US-to-China data/RL-environment sales, platform distillation telemetry & SEC filings, `LLM-as-a-Judge` perplexity selection, Nvidia compute-diversion isomorphism, and governance limits).
6. **[06 · Margin Notes for Future Travelers: From Osteology to Mechanistic Lineage](docs/en/06_margin_notes_toward_phylogenetics.md)**
   Why biological phylogenetics breaks down on LLMs (horizontal gene transfer, epigenetic wrapper drift, and the identifiability wall), paired with **five falsifiable attack vectors** (`Base × Teacher` open-weight 2×2 calibration, `Lab vs. Era` 2023–2026 longitudinal pull, generational $\Delta$ trajectories, neutral-mutation stability filters, Study 3B interventions) and a verified supply map of **45 zero-API-cost public corpora**.

---

## Key Quantitative Takeaways

| Question | Headline Result | Source |
| :--- | :--- | :--- |
| Study 1 four-layer peak (18 models, 2,699 EN) | **`0.4857` OOF BA** (`1.4236` log loss; `94.48%` within-island) | [Essay 01](docs/en/01_origin_and_three_islands.md) |
| Study 1 positive control (`qwen3.8-max-0902` vs official) | `1.4330` cosine distance (12th/18; `1.3%–2.7%` routing) | [Essay 02](docs/en/02_the_bridge.md) |
| Study 2 individual peak (16 models, Gemma `L21`) | **`57.67%` EN / `51.67%` ZH** 16-way BA (`6.25%` chance) | [Essay 03](docs/en/03_bilingual_skeleton.md) |
| Study 2 bilingual geometry alignment (`EN ↔ ZH` at `L42`) | **Mantel `r = +0.8452`** (`p = 0.0001`; MDS Stress `0.075 / 0.087`) | [Essay 03](docs/en/03_bilingual_skeleton.md) |
| Zero-shot cross-lingual ID (held-out prompt pairs, `L21`) | **`41.63%` `ZH → EN`**, **`36.75%` `EN → ZH`** (unlabeled Z-score) | [Essay 03](docs/en/03_bilingual_skeleton.md) |
| Cross-genre invariance (`arg ↔ exp` at `L42`) | **`r = +0.891` EN / `+0.924` ZH** (`48/48` Holm-significant) | [Essay 03](docs/en/03_bilingual_skeleton.md) |
| Bilingual outlier (`qwen4-max`) | `68.5%` retention, **row `r = +0.094`** (EN near GLM/Haiku, ZH near Qwen) | [Essay 04](docs/en/04_wild_api_forensics.md) |
| Room A ↔ Room B six-anchor Mantel bridge | **`r = +0.154, p = 0.701`** (720 exact perms; controlled boundary) | [Essay 02](docs/en/02_the_bridge.md) |

---

## Technical Reference & Artifacts

- **Frozen Reports**: [Study 1 Clues & Archive](docs/STUDY1_KAGGLE_CLUES.md) · [Study 2 Statistical Report](docs/STUDY2_REPORT.md) · [Forensic Audit & Schema v2](docs/ASTRA_STUDY2_AUDIT.md) · [Study 3 Roadmap / TODO](TODO.md) · [Study 3 Public Corpora Catalog](docs/STUDY3_PUBLIC_CORPORA.md) · Sister Supply-Chain Repo: [`llm-political-economy`](https://github.com/starfield17/llm-political-economy)
- **Code & Reproducibility**: [Probe & Analysis Library (`src/osteology`)](src/osteology) · [Pipeline & Figure Scripts (`scripts/`)](scripts) · [Unit Tests (`tests/`)](tests)

### Quick Reproducibility

```bash
python -m pip install -e '.[test]'
python -m pytest -q

# Regenerate all 3 Study 1 figures from data/study1_aggregate.json
python scripts/plot_study1_suite.py

# Regenerate all 4 Study 2 figures from the 17 KiB cache in data/study2_plot_cache.json
python scripts/plot_study2_suite.py
```

*Note: All Study 1 and Study 2 figures render byte-deterministically from checked-in aggregate JSON caches (`data/study1_aggregate.json` and `data/study2_plot_cache.json`) without requiring raw text files or GPU tensor archives. To re-run the full Gemma-4-E4B hidden-state extraction or sampling pipeline from scratch, see the CLI flags inside [`scripts/run_colab_extract.py`](scripts/run_colab_extract.py), [`scripts/sample_api.py`](scripts/sample_api.py), and [`scripts/run_study2_analysis.py`](scripts/run_study2_analysis.py).*

---

### Notes & Credits

Conceived, researched, and co-written by [@starfield17](https://github.com/starfield17) together with **Gemini 4 Neon** and **Gemini 4 Hydrogen** (research direction, narrative & prose), alongside engineering and forensic audit passes with Codex CLI (`gpt-6.2-sol` / `gpt-6.2-astra`).

