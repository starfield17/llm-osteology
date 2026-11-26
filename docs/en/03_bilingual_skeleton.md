# 03 · Depth Dissociation & The Bilingual Skeleton

> *Part 3 of the LLM Osteology series · [中文版](../zh/03_bilingual_skeleton.md) · Prev: [02 · The Bridge](02_the_bridge.md) · Next: [04 · Wild API Forensics](04_wild_api_forensics.md)*

![Study 2 English L42 Stylistic Atlas](../../figures/study2_en_atlas.png)

## 1. Stepping Into Room B: 4,800 Bilingual Passages Through One Neutral Lens

Once [the bridge audit](02_the_bridge.md) drew a clear fence around Study 1, we rebuilt the experiment on clean ground: **16 frontier LLMs × 150 matched English and Chinese prompts** (`60 expository + 30 literary + 30 argumentative + 30 narrative`) = **4,800 single-paragraph passages** (`2,400 EN + 2,400 ZH`). No Gemini author models participated. Every passage went through a single frozen forward pass of **`google/gemma-4-E4B`** (`revision: 11b8250ef59eb3ebc5dae7b21144d7b84f2c06dd`), extracting 7 FP16 hidden views (`mean` at depths `10, 21, 31, 42`, top-25% high-surprisal at `21, 42`, and bottom-25% low-surprisal at `21`), 24 probability radar/trajectory scalars, and reversible single-token opportunity residuals (`43/43` English forms and `26/26` Chinese forms retained after tokenization validation).

If surface prose were just language-specific varnish—different punctuation habits in Chinese, different clause packaging in English—a 16-model map built independently in English should bear only weak resemblance to one built in Chinese. Instead, look at the two atlases in this essay: the English atlas at Layer 42 (`Stress-1 = 0.075`) and its Chinese counterpart orthogonally aligned via Procrustes (`Stress-1 = 0.087`). Almost the entire continent structure holds across writing systems.

![Study 2 Chinese L42 Stylistic Atlas](../../figures/study2_zh_atlas.png)

---

## 2. The Depth Dissociation: Identification Peaks Early, Geometry Aligns Late

Inside Gemma-4-E4B's 42 transformer blocks, **individual separability** and **cross-lingual geometry conservation** pull in opposite directions past the middle layers:

| Layer / Probe | EN 16-way OOF BA (eq-genre) | ZH 16-way OOF BA (eq-genre) | `EN ↔ ZH` Geometry `Mantel r` | Exact `p` |
| :--- | ---: | ---: | ---: | ---: |
| **Length-only baseline** | `11.46%` (`11.74%`) | `9.12%` (`9.09%`) | — | — |
| **0b** · Char TF–IDF + typography | `46.67%` (`49.45%`) | `35.50%` (`36.56%`) | `+0.4627` | `0.0007` |
| **1A** · Lexical-free syntax & rhythm | `22.08%` (`23.05%`) | `21.17%` (`21.09%`) | `+0.4438` | `0.0021` |
| **1B** · Radar + reversible `opp_z` | `34.17%` (`36.09%`) | `35.96%` (`36.56%`) | `+0.6447` | `0.0003` |
| **1B extended** · Radar + trajectory + `opp_z` | `37.92%` (`40.42%`) | `37.17%` (`37.99%`) | — | — |
| **Gemma Layer 10** (`mean_l10`) | `53.29%` (`56.69%`) | `49.88%` (`51.64%`) | `+0.7464` | `0.0001` |
| **Gemma Layer 21** (`mean_l21`, **ID peak**) | **`57.67%` (`61.28%`)** | **`51.67%` (`53.54%`)** | `+0.7598` | `0.0001` |
| **Gemma Layer 31** (`mean_l31`) | `43.62%` (`47.21%`) | `38.71%` (`40.47%`) | `+0.8336` | `0.0001` |
| **Gemma Layer 42** (`mean_l42`, **geo peak**) | `42.63%` (`45.99%`) | `38.00%` (`39.74%`) | **`+0.8452`** | `0.0001` |

*Chance balanced accuracy across 16 models is `6.25%`. Two additional checks confirm the signal is not hidden length leakage: residualizing features against passage length barely scratches `L42` in English—in fact `L42` rises slightly to **`43.50%`** (`54.17%` narrative / `52.50%` literary) and holds `35.38%` in Chinese—and the mid-layer surprise slice (`high_l21`) alone hits `50.67%` EN / `45.96%` ZH versus `40.29%` / `36.29%` at `high_l42`.*

![Depth Dissociation and Cross-Lingual Transfer](../../figures/study2_depth_and_transfer.png)

Why does the probe behave this way as depth increases?

1. **Middle layers (`L10–L21`) catch concrete stylistic tells.** At Layer 21, Gemma still preserves fine lexical-syntactic idiosyncrasies that separate close siblings—for example pushing `gpt-6.2-sol` to `90.0%` EN / `92.7%` ZH recall and holding strong head-to-head margins across most pairs.
2. **Upper layers (`L31–L42`) strip language-surface scaffolding and expose a shared conceptual/relational skeleton.** While raw 16-way recall softens by ~14 percentage points from `L21` to `L42`, the prompt-centered 16×16 cosine distance matrix locks English and Chinese closer together at every single jump: `0.463 → 0.444 → 0.645 → 0.746 → 0.760 → 0.834 → 0.845`. By Layer 42, English and Chinese distance matrices correlate at **`Mantel r = +0.8452` (`p = 0.0001`)**.

---

## 3. Zero-Shot Cross-Lingual Model Identification

If deep hidden states map models into a shared bilingual geometry, can a linear probe trained **exclusively on English essays** identify which LLM wrote a **held-out Chinese passage** on a **prompt the classifier never saw**—or vice versa?

We evaluated two strictly non-leaking transfer regimes across the same `GroupKFold(prompt_id)` splits:

- **Strict Source-Only:** Fit scaler and classifier on source-language training prompts; apply verbatim to held-out target-language prompts with zero target statistics.
- **Unlabeled Target Z-Score:** Standardize target features using mean/variance computed solely from an *independent unlabeled target fold (`k+1 mod 5`)*—no target labels ever touch the pipeline (plus a `transductive` reference using the target test fold's own unlabeled distribution).

| Direction | Layer | Strict Source-Only BA | Matched Strict BA* | Unlabeled Target Z-Score BA | Unlabeled CORAL BA | Transductive Z-Score BA | Perm `p` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `EN → ZH` | `mean_l10` | `19.62%` | `21.25%` | `33.00%` | `27.79%` | `35.79%` | `0.0001` |
| **`EN → ZH`** | **`mean_l21`** | **`22.17%`** | `20.71%` | **`36.75%`** | `32.00%` | **`39.54%`** | `0.0001` |
| `EN → ZH` | `mean_l42` | `9.92%` | `9.54%` | `20.67%` | `16.04%` | `20.25%` | `0.0001` |
| `ZH → EN` | `mean_l10` | **`26.71%`** | `26.38%` | `36.46%` | `26.87%` | `38.00%` | `0.0001` |
| **`ZH → EN`** | **`mean_l21`** | `22.21%` | `23.13%` | **`41.63%`** | `29.92%` | **`44.12%`** | `0.0001` |
| `ZH → EN` | `mean_l42` | `7.29%` | `8.08%` | `20.12%` | `15.58%` | `21.04%` | `0.0001` |
| Both | `radar` (24d) | `6.29%` / `9.00%` | `6.25%` / `9.04%` | `13.46%` / `12.54%` | `15.04%` / `14.00%` | `13.54%` / `12.71%` | `.0001–.338` |

*\*Matched strict re-evaluates strict transfer on the exact fold subset calibration used in the unlabeled adaptation comparison.*

Notice two striking patterns:

1. **Zero-shot cross-lingual accuracy hits `6.7×` random chance.** With only an unlabeled target-language standardization offset to subtract baseline English-vs-Chinese activation shifts, a `mean_l21` probe trained purely on Chinese predicts the exact English author on **`41.63%`** of held-out passages (`44.12%` transductive), and `EN → ZH` hits **`36.75%`** (`p = 0.0001`). Even *strict* source-only probes with zero target-language calibration hit `26.71%` (`ZH → EN`, `L10`) and `22.17%` (`EN → ZH`, `L21`).
2. **Wait—why does `L21` beat `L42` in zero-shot linear transfer while `L42` wins bilingual Mantel correlation?** Because exact classification needs *class-discriminative axes*, whereas Mantel compares *relative pairwise geometry across all 16 centroids*. In Layer 42, closely tuned model families share an almost language-invariant constellation (`r = +0.845`), which means individual points within tight neighborhoods (say `qwen3.8-27b` vs `qwen3.8-flash` at `0.010–0.020`) become harder for a cross-lingual hyperplane to slice apart than at `L21`.

---

## 4. Across Four Genres Without Flinching

One classic counter-argument to stylometry is *"what if you're only catching argumentative connectives or story clichés?"* Study 2 spans four contrasting writing modes: encyclopedic exposition (`60`), creative literary prose (`30`), formal argumentation (`30`), and narrative storytelling (`30`).

Across every probe (`0b`, `1A`, `1B`, `3B_mean_l42`), **all 6 genre pairs × 2 languages = 48/48 pairwise Mantel tests stay Holm-significant** (`Holm p = 0.0006–0.0040`). In `L42`:

- `argumentative ↔ expository` correlates at **`r = +0.891` in English** and **`r = +0.924` in Chinese** (`Holm p = 0.0006`).
- `literary ↔ narrative` correlates at **`r = +0.876` in English** and **`r = +0.776` in Chinese**.
- Even across unrelated registers (`argumentative ↔ narrative`), English preserves **`r = +0.724`** (`0.444` in Chinese, `Holm p = 0.0026`).

Training on three genres and testing **Leave-One-Genre-Out (LOGO)** on the fourth completely unseen genre confirms direct classifier transfer as well: equal-genre balanced accuracy hits **`37.08%` (`0b`) / `30.49%` (`L42`) in English** and **`30.05%` (`0b`) / `28.31%` (`1B`) / `26.20%` (`L42`) in Chinese**—nearly `5×–6×` chance despite zero training passages from the held-out genre.

What happens, however, when you take that pristine skeleton out into the messy world of real commercial endpoints? That is where the detective work gets interesting.

---

> **Continue to [04 · Forensics in the Wild: Split Gateways, Surface Collapse, and Bilingual Drift](04_wild_api_forensics.md) →**
> Complete genre, LOGO, and transfer tables are archived in [docs/STUDY2_REPORT.md](../STUDY2_REPORT.md).
