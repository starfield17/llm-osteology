# Study 1 · Kaggle model fingerprints

Study 1 evaluated **18 frontier LLMs, 2,699 single-paragraph passages and 150 distinct prompts**. Five `GroupKFold(prompt_id)` folds held out 30 prompts at a time. Seventeen models supplied 150 passages each and Fable supplied 149. Balanced accuracy (BA) is the mean of 18 model recalls. The chance reference is 1/18.

## Probe progression

| Layer | OOF variant | 18-class BA | Log loss |
| --- | --- | ---: | ---: |
| 0b | Character TF–IDF plus typography | 0.3504 | 1.9429 |
| 1A | Lexical-free spaCy POS, dependencies and rhythm | 0.2463 | 2.3646 |
| 1B | Frozen Qwen and Gemma 4B radar plus opportunity residuals | 0.2638 | 2.4420 |
| 2 | ModernBERT-large and DeBERTa-v3-large with the Stage 1 stack, logit blend | 0.4194 | 1.5747 |
| 3A | Full single-passage residual over the Stage 2 stack | 0.4527 | 1.5017 |
| 3B-1b | 3A-full plus all six frozen Qwen4B hidden views, best BA | **0.4857** | 1.4236 |
| 3B-1b | 3A-full plus all 12 frozen Dual-4B hidden views, best log loss | 0.4856 | **1.4173** |

Pure syntax transferred across held-out prompts with family BA 0.4520. Its overlay on 0b yielded 0.3493 BA. The frozen 1B radar-only and residual-only heads reached 0.1889 and 0.2245 BA. Their joint head reached 0.2638 and family BA 0.5053. Relative to both references' normalized candidate counts, adding opportunity adjustment raised the balanced GPT-5.6 trio oracle from 154/450 to 167/450. The Stage 2 neural-only blend reached 0.3994 BA and the logistic full stack reached family BA 0.6666. The headline Stage 2 stack used fixed-epoch outer inference and pair-excluded inner calibration. Stage 3A added 3.33 BA points over the Stage 2 logit blend (paired prompt 95% CI +1.89 to +4.78).

The prespecified Stage 3B-1b Dual-4B mean head reached 0.4779 BA and 1.4390 log loss. Relative to 3A it gained 2.52 BA points (95% CI +1.11 to +3.96), with 68 net exact rescues and 43 net within-family rescues. The historical study evaluated mean and high-surprisal pooling at mid and last text layers. Stage 3B-2 trained Qwen4B LoRA as a standalone Fold 0 probe on 120 prompts. Epoch 5 reached **0.4370 BA and 1.9988 log loss** on 540 passages from 30 held-out prompts. The frozen full stacks reached 0.4870 and 0.4907 BA on the same fold. The preregistered five-fold scale-up decision was **Kill**. No fixed blend setting cleared the required net rescues, within-family rescues and log-loss gate at both epochs 4 and 5.

The [representation evolution figure](../figures/study1_four_layer_evolution.png) traces island routing, OOF balanced accuracy and log loss, and head-to-head AUC for five pairs across the probe progression.

## Three-island triangulation

Rates use all passages in the source group. Stage 2 uses the full logit stack, Stage 3A uses the 3A-full fixed-penalty head, and Stage 3B-1b uses the best-BA Qwen stack.

| Routing or retention | Layer 0b | Layer 1A | Layer 1B | Stage 2 | Stage 3A | Stage 3B-1b |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Gemini → Gemini | 560/600 (93.33%) | 525/600 (87.50%) | 499/600 (83.17%) | 586/600 (97.67%) | 588/600 (98.00%) | 585/600 (97.50%) |
| GLM → Claude | 122/300 (40.67%) | 136/300 (45.33%) | 138/300 (46.00%) | 156/300 (52.00%) | 150/300 (50.00%) | 129/300 (43.00%) |
| GPT/Kimi/Qwen → Gemini | 44/1,050 (4.19%) | 78/1,050 (7.43%) | 79/1,050 (7.52%) | 3/1,050 (0.29%) | 5/1,050 (0.48%) | 6/1,050 (0.57%) |
| Fable → GLM | 44/149 (29.53%) | 23/149 (15.44%) | 33/149 (22.15%) | 48/149 (32.21%) | 44/149 (29.53%) | 42/149 (28.19%) |

The neural-only Stage 2 blend sent **186/300 GLM passages to Claude (62.00%)**, retained 97.17% of Gemini and routed 0.38% of the GPT/Kimi/Qwen group to Gemini. Gemini's isolation coexists with hard distinctions among Flash siblings. The GLM–Claude overlap is directional at family level and heterogeneous at model level. The same passages recur across these representations, so the convergence is a within-corpus result. It measures behavioral similarity under this task and leaves the training and deployment causes unresolved.

The [Stage 3B-1b confusion atlas](../figures/study1_stage3_confusion_atlas.png) shows the exact 18 × 18 OOF counts at 0.4857 BA and gives the recall of each true class. The stack kept 2,550 of 2,699 predictions in the true island. The oracle panel restricts predictions to the true sibling group and reports gains from Stage 2 logit through the strongest 3B-1b stack by overall BA.

Stage 1B's two judges showed positive cross-reference agreement in the model means for all 52 shared candidate forms. For 36/52 forms, all four residual and opportunity-z Pearson/Spearman coefficients reached 0.80. For Gemma, period opportunity-z distinguished Gemini from the rest (pooled Cohen's d +1.26), alongside lower token density (d −1.06) and lower em-dash opportunity-z (d −0.78). The Claude/GLM group had higher em-dash opportunity-z than the GPT/Kimi/Qwen group (Gemma d +0.86, Qwen d +0.66). These are descriptive effects from the same sample.

## Two-class AUC and centroid proximity

Stage 2 head-to-head AUC restricts evaluation to rows from each pair's two true classes. The 1B distance measures the cosine separation of 152-dimensional standardized model centroids. The two statistics answer different questions even for the same pair.

| Pair | Stage 2 AUC | Stage 1B cosine distance | Result |
| --- | ---: | ---: | --- |
| `glm-5.3-flash` ↔ `claude-fable-5` | .614 | .1378 | Mutual nearest neighbors. Best reported frozen-stack AUC .644. |
| `gemini-3.7-flash` ↔ `gemini-3.8-flash` | .621 | .1848 | Mutual nearest neighbors and persistent within-Gemini difficulty. |
| `gpt-5.6-sol` ↔ `gpt-5.6-terra` | .670 | .2439 | AUC rose to **.755** with 3A-lite plus frozen Dual-4B mean states. |
| `glm-5.3` ↔ `claude-opus-5` | .864 | .5333 | Opus 5's nearest centroid is GLM 5.3. The pair was separable head-to-head. |
| `kimi-k3` ↔ `gpt-5.5` | .839 | .1522 | Mutual nearest centroids with strong head-to-head separation. |

`qwen3.8-max` had **56.00% 0b recall** and a **0.4223** distance to its nearest 1B centroid, GPT-5.5. That gap is nearly three times the Flash–Fable and Kimi–GPT-5.5 distances. The Stage 2 neural blend recalled Qwen at 54.67%.

The [18-model centroid figure](../figures/study1_18model_centroid_matrix.png) uses the archived 1B geometry. The [aggregate JSON](../data/study1_aggregate.json) holds the full-precision matrix, the six-anchor view in its declared order, typography rates for every model, and the aggregate evaluation inputs for both new figures. The AUC panel marks the highest reported pair AUC across 3B-1b stacks when a different stack supplies that value. Sol/Terra reached .719 with the best-BA Qwen stack and .755 with 3A-lite plus Dual-4B mean states.

Render the evolution figure and confusion atlas from the aggregate archive with `python scripts/plot_study1_suite.py`.

## Methodological pitfall · Why closed-prompt cross-corpus mixing fails

The hosted-API `qwen3.8-max-0902` positive control landed **1.433008 cosine-distance units** from Kaggle `qwen3.8-max`, its 12th-nearest official model out of 18. On topic-matched holdouts it routed to official Qwen **2.7% in 0b, 2.7% in 1A and 1.3% in 1B**. Its model-level semicolon rate fell from **4.46 to 0.47 per 1,000 words** and its colon rate from **5.08 to 0.35**. The 150 paired topics also gave −1.518 words per sentence (95% CI −2.426 to −0.630). All seven new endpoints had Opus 4.6 as their nearest official centroid when projected through the official scaler.

Reconstructed questions recover subject matter. They provide limited information about the hidden register, format or length constraints. On `p001` and `p008`, the official register is lyrical and the revised wrapper elicits encyclopedia prose. On `p019`, the hidden response is about 40 words in two sentences (44 by the archived regex). A wrapper response has 114 regex words (`deepseek-v4.1-flash`), and the Qwen positive-control response has 119. On `p013`, both sides are expository, so the reconstruction matches the register more closely. Topic-level fold alignment controls exposure to the topic. It leaves the original wrapper, endpoint snapshot and decoding settings confounded with corpus. The pooled classifier and pooled absolute geometry are therefore poor identity tests.

The expository bilingual pilot used 50 paired English and Chinese topics over seven endpoints. Last-layer prompt-centered Pearson Mantel r was 0.672 for the Qwen judge and 0.841 for Gemma (Holm-adjusted p = 0.01627 and 0.00635 across eight views, 5,040 exact model permutations each). Qwen3.8-27B and Qwen3.8-Flash remained the closest pair in both languages for both judges. These results motivate bilingual controls with one judge and independent within-study fitting.

## Audit of Kaggle-overfitting removed for Study 2

1. **Study-local fitting.** Geometry uses Study 2 feature rows. Separability fits the scaler, any sparse syntax vocabulary and the classifier inside each of the five prompt-grouped training folds.
2. **Candidate registration.** The primary English opportunity list uses standard connective and modal forms and punctuation. The three Kaggle-EDA forms `" only"`, `" itself"` and `" —"` live in `KAGGLE_ABLATION_EXCLUDED` for the audit.
3. **One reference judge.** `google/gemma-4-E4B` at revision `11b8250ef59eb3ebc5dae7b21144d7b84f2c06dd` is the single frozen third-party judge for the intended 15-model panel. The extraction input excludes Gemma-family author IDs. Both languages share radar and mid/last mean states. The English opportunity residuals are the wordlist-dependent view.
4. **Room A ↔ Room B geometry only.** Compare separately built matrices through the scale-free, two-sided Pearson Mantel correlation on five or six shared anchors. The six are `qwen3.8-max`, `kimi-k3`, `glm-5.3`, `gpt-5.6-sol`, `gpt-5.6-terra` and `gpt-6-astra`. The exact null permutes whole model labels, giving 120 or 720 labelings. The archive's model-level matrix is the sole input from Room A to the test.

The ported seed prompts are reconstructed expository topics from the earlier pilot. Their source row identifiers were stripped. The seven endpoints' English and Chinese responses came from independent hosted-API calls and are preserved byte-for-byte for reuse. The audit found zero duplicated passages and three coincident 20–21-word spans on two mathematical topics. Prespecify any new genre panel independently of the Study 1 results.

## Evidence

Checked against the Stage 0, Stage 1, Stage 1B forensics, Stage 2, Stage 3A, Stage 3B-1b and Stage 3B-2 reports, the three-island forensic notes, and the Chinese LLM forensics report and metrics. The Stage 1B archive reproduces the reported cosine matrix at six decimals before export at full precision. The confusion atlas counts the argmax of `qwen_full_all` against `y_true` in `artifacts/stage3/stage3b1b_oof.npz`.
