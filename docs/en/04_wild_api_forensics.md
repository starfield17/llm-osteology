# 04 · Forensics in the Wild: Split Gateways, Surface Collapse, and Bilingual Drift

> *Part 4 of the LLM Osteology series · [中文版](../zh/04_wild_api_forensics.md) · Prev: [03 · Bilingual Skeleton](03_bilingual_skeleton.md) · Next: [05 · Chronology & Limits](05_chronology_and_limits.md)*

![Study 2 Forensics Controls and Endpoint Sensitivity](../../figures/study2_forensics_controls.png)

## 1. When Live APIs Misbehave, Take Notes

In clean benchmark diagrams, every model name stands for one static weight checkpoint under one crisp prompt wrapper. In real hosted APIs, things are far weirder—and ignoring those quirks turns empirical forensics into superstition. During [our pre-extraction audit](../ASTRA_STUDY2_AUDIT.md), every anomalous token count, length collapse, and silent gateway split was preserved alongside a matched sensitivity slice so we could measure what *changes* and what *survives*.

Four field anomalies stood out across the 4,800 passages.

---

## 2. Case 1 · `gpt-5.6-terra`: A Natural Gateway-Perturbation Experiment

Looking at telemetry fields (`prompt_tokens`), **`gpt-5.6-terra` quietly split into two non-overlapping strata under the exact same returned model ID**:

- **`lo` ("bare" proxy, `≤ 200` prompt tokens):** `91 EN` rows (`41–64` tokens) and `87 ZH` rows (`51–91` tokens) — ~60% of calls.
- **`hi` (hidden upstream context, `> 4,400` prompt tokens):** `59 EN` rows (`4,422–4,445` tokens) and `63 ZH` rows (`4,432–4,467` tokens) — ~40% of calls.

Even without looking at API metadata, a text-only 5-fold character TF–IDF classifier predicts which channel produced an English `gpt-5.6-terra` passage at **`0.722` OOF AUC** (`p = 0.001`; `0.502` in ZH). Inside English `hi`, comma rate plunges by **`-22.12` per 1,000 words**, semicolons tick up `+1.81`, and em-dashes drop `-1.88`.

Instead of hiding or deleting `hi`, treat `Terra` as a natural perturbation probe inside [`study2_forensics_controls.png`](../../figures/study2_forensics_controls.png) (left panel):

| Probe Layer | EN `hi/lo` AUC | ZH `hi/lo` AUC | `Terra ↔ Sol` (Full 150) | `Terra ↔ Sol` (Bare 91/87) | 1,000-Draw Control Mean |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **0b** · Char + Typo | `.787` | `.813` | `0.197 EN / 0.138 ZH` | **`0.096 EN / 0.097 ZH`** | `0.216 EN / 0.147 ZH` |
| **1A** · Pure Syntax | `.593` | `.738` | `0.286 EN / 0.390 ZH` | `0.191 EN / 0.243 ZH` | `0.345 EN / 0.368 ZH` |
| **1B** · Radar + `opp_z` | `.702` | `.649` | `0.385 EN / 0.282 ZH` | `0.316 EN / 0.311 ZH` | `0.455 EN / 0.312 ZH` |
| **L42** · Gemma Deep | `.715` | `.602` | `0.275 EN / 0.174 ZH` | **`0.301 EN / 0.264 ZH`** | **`0.315 EN / 0.204 ZH`** |

Look at how sharply **surface (`0b`)** and **deep skeleton (`L42`)** separate:

- At **`0b`**, stripping out the `~4.4k`-token gateway context cuts `Terra ↔ Sol` cosine distance cleanly in **half** (`0.197 → 0.096` EN, `0.138 → 0.097` ZH), way below the 1,000 random matched-size subsample band—showing that an injected upstream prompt heavily alters surface typography and wording.
- At **`EN L42`**, removing those 59 `hi` prompts leaves `Terra ↔ Sol` sitting flat inside the 95% control envelope (`0.275` full vs `0.301` bare vs `0.315` control mean; ZH bare nudges slightly above `0.254` to `0.264`), confirming why `Terra` stays anchored next to `gpt-5.6-sol` across both layers (`Row r = +0.9803`).

---

## 3. Case 2 · `glm-5.3`'s Thinking Cap & `grok-4.7`'s Chinese Surface Collapse

Our matched **`usable_prose` sensitivity check** (`> 30` units across all 16 models: `147 EN / 119 ZH / 117 common` prompts) uncovered two dramatic illusions in raw surface scoring (center panel of [`study2_forensics_controls.png`](../../figures/study2_forensics_controls.png)):

1. **The `glm-5.3` cap illusion.** In Chinese, `31` `glm-5.3` calls hit the `2,048` combined completion+thinking cap (`reasoning_chars` median `3,807.5 EN / 3,498.5 ZH`), leaving **`30` passages with just `1–4` Han characters** (`12` expository, `4` literary, `14` argumentative). On the full 150-prompt ZH panel, `0b` seemed to recognize `glm-5.3` at `34.0%` (`47/150` in the audit probe)—until we checked which 47: it recognized **all `30` broken fragments** and only `17/120` complete essays! Once restricted to the `119` clean prompts, `glm-5.3` jumps from `23.5%` (`0b`) to **`47.9%` (`L42`, `+24.4 pp`)**, proving a strong genuine stylistic skeleton even when truncated scraps are gone (and reversing its apparent `-40.22`-Han deficit into `+5.13` Han above peers).
2. **`grok-4.7-build`'s `+44.5 pp` Layer-42 rescue.** Every `grok-4.7` call returned `grok-4.7-build` with constant upstream framing (`1,277–1,302 EN` / `1,285–1,318 ZH` prompt tokens; median `1,289 / 1,300`, positive reasoning characters on `134/150` EN and `148/150` ZH—with no bare-weight control available). Notice our **strict methodological caveat**: whatever we measure on `grok-4.7` fingerprints that deployed build endpoint, not unprompted base weights. Even stranger, in Chinese `0b`, `grok-4.7` practically vanished—hitting just **`5.0%` (`6/119`)** on clean Chinese prose (`6.7%` full). Yet inside **Gemma `L42`**, Grok's Chinese skeleton snapped right back to **`49.6%`** (`+44.5 pp`, matching its `48.3%` usable English `L42` recall) and held `Row r = +0.9008`.

*(We also ran a `fresh_only` (`90 EN / 100 ZH`) slice isolating freshly collected prompts `p051+` from the reused `p001–p050` pilot expository prompts: full-cohort patterns hold cleanly, with `0b` at `53.12% EN / 37.31% ZH` and `L42` at `49.93% EN / 39.25% ZH`, confirming no pilot-batch artifact created our findings.)*

---

## 4. Case 3 · 14 Coherent Models vs. Two Sharp Bilingual Splitters

If 16×16 English and Chinese maps correlate at `r = +0.8452` in `L42`, do *all* 16 individual models obey the symmetry? Computing row-wise `r(EN, ZH)` across each model's 15 distances in `L42`, paired with cross-lingual `L21` Z-score transfer retention (`mean cross-lingual recall / mean monolingual L21 recall`), splits the lineup cleanly into **14 coherent models** and **2 unmistakable outliers**:

| Model | EN `L21` | ZH `L21` | `EN→ZH` | `ZH→EN` | Mean Retention | `L42` Row `r` | EN #1 Neighbor (`d`) | ZH #1 Neighbor (`d`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- | :--- |
| `gpt-5.6-terra` | `22.7%` | `38.7%` | `24.7%` | `20.0%` | `72.8%` | **`+0.9803`** | `gpt-5.6-sol` (`.275`) | `gpt-5.6-sol` (`.174`) |
| `gpt-5.6-sol` | `43.3%` | `40.7%` | `26.0%` | `31.3%` | `68.3%` | **`+0.9638`** | `gpt-6-astra` (`.275`) | `gpt-5.6-terra` (`.174`) |
| `kimi-k3.1-pro` | `43.3%` | `46.7%` | `33.3%` | `32.7%` | `73.3%` | **`+0.9425`** | `gpt-5.6-sol` (`.318`) | `gpt-5.6-sol` (`.354`) |
| `qwen3.8-27b` | `66.0%` | `57.3%` | `57.3%` | `50.7%` | **`87.6%`** | `+0.9046` | `qwen3.8-flash` (`.020`) | `qwen3.8-flash` (`.010`) |
| `qwen3.8-max-0902` | `80.7%` | `70.0%` | `58.0%` | `58.7%` | `77.4%` | `+0.9020` | `qwen3.8-flash` (`.192`) | `qwen3.8-flash` (`.231`) |
| `gpt-6.2-sol` | `90.0%` | `92.7%` | `54.7%` | **`92.0%`** | `80.3%` | `+0.8898` | `gpt-6-sol` (`.097`) | `gpt-6-sol` (`.113`) |
| *Other 8 peers* | `21–73%` | `21–67%` | `18–47%` | `16–57%` | `64.6–82.2%` | **`+0.841 to +0.931`** | *(consistent across languages)* | *(consistent)* |
| **`deepseek-v4.1-flash`** | `52.0%` | `43.3%` | **`11.3%`** | **`8.7%`** | **`21.0%`** | **`+0.3180`** | `kimi-k3` (`.322`) | `qwen4-max` (`.579`) |
| **`qwen4-max`** | `62.0%` | `60.7%` | `39.3%` | `44.7%` | **`68.5%`** | **`+0.0943`** | **`glm-5.3` (`.391`), `haiku` (`.574`)** | **`qwen3.8-max` (`.282`)** |

Look at those bottom two rows—two completely different kinds of bilingual dissociation:

1. **`deepseek-v4.1-flash` · Collapse across the language border:** Within English alone (`52.0%`) and Chinese alone (`43.3%`), it is cleanly identifiable. The moment you try cross-lingual transfer at `L21`, recall crashes to **`11.3%` (`EN → ZH`)** and **`8.7%` (`ZH → EN`)**—only `21.0%` retention, while every other model retains `64.6%–87.6%`, and its `L42` neighborhood drops to `r = +0.3180`.
2. **`qwen4-max` · Strong self-signature, bifurcated neighborhood:** Unlike DeepSeek, `qwen4-max` preserves **`68.5%`** cross-lingual transfer retention (it shares a distinct signature in both languages—compare its `135` English and `200` Chinese em-dashes `—` against `qwen3.8-max-0902`'s `11` and `8`!). Yet its relative neighborhood correlation drops to **`r = +0.0943`**:
   - In **Chinese `L42`**, `qwen4-max` stays cleanly at home next to **`qwen3.8-max-0902` (`0.282`)**, `qwen3.8-27b` (`0.498`), and `qwen3.8-flash` (`0.501`).
   - In **English `L42`**, it walks clear across the map to sit right next to **`glm-5.3` (`0.391`)** and **`claude-haiku-5-5` (`0.574`—down nearly 3× from `qwen3.8-max-0902`'s `1.590`)**, while pulling `0.996–1.245` away from the `Qwen3.8` cluster.

### Also Note: Cross-Lingual Drift vs. Within-Model Consistency

Even before speculating *why* drift happens, cross-lingual drift magnitude turns out to track **how tightly a model behaves around its own prompt-centered centroid across 150 prompts** (`mean_l21` within-model cosine dispersion `cosDisp`). Across all 16 models, higher cross-lingual retention (`Ret%`) correlates negatively with prompt-to-prompt scatter (**`r = -0.4071` EN / `-0.4562` ZH**):

- **Tightest prompt-to-prompt stability:** `qwen3.8-flash` (`0.2393 EN / 0.2527 ZH`, `76.1%` retention), `qwen3.8-27b` (`0.2608 / 0.2534`, `87.6%`), and `gpt-6.2-sol` (`0.3351 / 0.3789`, `80.3%`).
- **Elevated scatter alongside cross-lingual drift or split serving:** `deepseek-v4.1-flash`—which suffers the largest cross-lingual drop (`+37.7 pp`, down to `21.0%` retention)—also shows high prompt dispersion (`0.6888 EN / 0.7300 ZH`), alongside `qwen4-max` (`0.7112 / 0.6694`) and split-gateway `gpt-5.6-terra` (`0.6938 / 0.6527`). *(Notably, public engineering analyses of DeepSeek-V4.1-Flash's September 2026 release documented structural "phase sensitivity" from aggressive CED + CSA2/FP4 KV-cache compression as well as rapid backend snapshot/routing churn—though in short ~120-word passages here, `qwen3.8-2.4t-a95b` also shows `0.7039 / 0.6799` dispersion while retaining `82.2%`, proving this is an empirical clue rather than a 1-to-1 rule.)*

---

## 5. Open Questions Left on the Bench: Drift Stability, Guardrails, and Post-Training

Why would 14 models bind their English and Chinese skeletons together at `r = +0.84` to `+0.98`, while `deepseek-v4.1-flash` fails cross-lingual transfer and `qwen4-max` slides into different neighborhoods per language?

One natural hypothesis we want to **flag explicitly here—and leave on the table for future investigators to test directly**—is **language-conditioned post-training and asymmetric safety/compliance guardrails** ("思想钢印"):

1. **Why guardrails belong on the candidate list.** In real-world usage, several bilingual models enforce noticeably asymmetric refusal or compliance layers between Chinese and English—sometimes triggering strict refusals on sensitive prompts in Chinese while answering freely on essentially the same prompt in English, even over identical non-censored relay routes (where connection resets cannot explain the asymmetry). Combined with RLHF style tuning that reshapes surface tone without deleting underlying pretraining knowledge, heavy language-specific compliance/preference alignment is a plausible contributor to divergence in *residual tone, hedging rhythm, and conditional token expectations* even on neutral prompts.
2. **Why guardrails are NOT a clean 1-to-1 explanation—and must not be overclaimed.** Look right inside our own table: `qwen3.8-27b`, `qwen3.8-flash`, and `qwen3.8-max-0902` operate inside the exact same domestic compliance context, yet achieve **`r = +0.9020 to +0.9051`** and **`76.1%–87.6%`** cross-lingual transfer retention! Conversely, `qwen4-max`'s English shift toward `glm-5.3` / `claude-haiku-5-5` paired with a 12× surge in English em-dashes (`11 → 135`) could just as easily reflect **English-heavy preference optimization, English distillation/synthetic fine-tuning mixtures, or deliberate prose-style recipes** rather than safety guardrails alone.

Neutral 150-prompt prose (`expository / literary / argumentative / narrative`) **cannot disentangle** safety guardrails from English/Chinese preference tuning or backbone mixture differences. What would settle it? A clean **Study 3 intervention**: run fixed endpoints across *(a) bare vs. known system-prompt channels* and *(b) matched neutral prompts vs. benign trigger-adjacent prompts* in both languages, then measure whether `L21` cross-lingual transfer retention and `L42` row correlation respond specifically to guardrail activation.

Before someone builds that next experiment, let us look at one more uncomfortable pattern hiding right inside Study 2's Layer-42 map: **chronology**.

---

> **Continue to [05 · Chronology, Supply-Chain Beta, and the Two-Way Limits of Osteology](05_chronology_and_limits.md) →**
> Exact numbers for Terra strata, usable-prose recalls, and per-genre shifts are in [docs/ASTRA_STUDY2_AUDIT.md](../ASTRA_STUDY2_AUDIT.md) and [docs/STUDY2_REPORT.md](../STUDY2_REPORT.md).
