# Study 2 Analysis Report

All figures below are frozen, prompt-blocked and deterministic. The sampling unit is the bilingual prompt ID.

## Panel validation and frozen masks

Schema v2 archive rows: EN 2400, ZH 2400.
Frozen folds (seed 16150): {'argumentative': {'0': 6, '1': 6, '2': 6, '3': 6, '4': 6}, 'expository': {'0': 12, '1': 12, '2': 12, '3': 12, '4': 12}, 'literary': {'0': 6, '1': 6, '2': 6, '3': 6, '4': 6}, 'narrative': {'0': 6, '1': 6, '2': 6, '3': 6, '4': 6}}.

- **EN** full 150, usable prose 147, bare Terra 91, fresh-only 90.
- **ZH** full 150, usable prose 119, bare Terra 87, fresh-only 100.

## Standalone probes (full panel)

| Lang | Layer | 16-way BA | Equal-genre BA |
| --- | --- | --- | --- |
| EN | 0b | 0.4667 | 0.4945 |
| EN | 1A | 0.2208 | 0.2305 |
| EN | 1B | 0.3417 | 0.3609 |
| EN | 3B_mean_l42 | 0.4263 | 0.4599 |
| ZH | 0b | 0.3550 | 0.3656 |
| ZH | 1A | 0.2117 | 0.2109 |
| ZH | 1B | 0.3596 | 0.3656 |
| ZH | 3B_mean_l42 | 0.3800 | 0.3974 |

## Panel sensitivity

**EN**
| Layer | Panel | 16-way BA |
| --- | --- | --- |
| 0b | usable_prose | 0.4579 |
| 0b | bare_terra | 0.4348 |
| 0b | fresh_only | 0.5312 |
| 1A | usable_prose | 0.2241 |
| 1A | bare_terra | 0.2067 |
| 1A | fresh_only | 0.2667 |
| 1B | usable_prose | 0.3520 |
| 1B | bare_terra | 0.3304 |
| 1B | fresh_only | 0.4042 |
| 3B_mean_l42 | usable_prose | 0.4269 |
| 3B_mean_l42 | bare_terra | 0.3729 |
| 3B_mean_l42 | fresh_only | 0.4993 |

**ZH**
| Layer | Panel | 16-way BA |
| --- | --- | --- |
| 0b | usable_prose | 0.3561 |
| 0b | bare_terra | 0.3398 |
| 0b | fresh_only | 0.3731 |
| 1A | usable_prose | 0.2043 |
| 1A | bare_terra | 0.2076 |
| 1A | fresh_only | 0.2094 |
| 1B | usable_prose | 0.3309 |
| 1B | bare_terra | 0.3470 |
| 1B | fresh_only | 0.3550 |
| 3B_mean_l42 | usable_prose | 0.3697 |
| 3B_mean_l42 | bare_terra | 0.3405 |
| 3B_mean_l42 | fresh_only | 0.3925 |

## Leave-one-genre-out

| Lang | Layer | Equal-genre BA | Deployment-mix BA |
| --- | --- | --- | --- |
| EN | 0b | 0.3708 | 0.3446 |
| EN | 1A | 0.1797 | 0.1762 |
| EN | 1B | 0.2745 | 0.2550 |
| EN | 3B_mean_l42 | 0.3049 | 0.2787 |
| ZH | 0b | 0.3005 | 0.2925 |
| ZH | 1A | 0.1865 | 0.1879 |
| ZH | 1B | 0.2831 | 0.2742 |
| ZH | 3B_mean_l42 | 0.2620 | 0.2508 |

## Six-pair cross-genre geometry

| Lang | Layer | Genre pair | Mantel r | Holm p |
| --- | --- | --- | --- | --- |
| EN | 0b | argumentative :: expository | 0.774 | 0.0006 |
| EN | 0b | argumentative :: literary | 0.666 | 0.0006 |
| EN | 0b | argumentative :: narrative | 0.663 | 0.0006 |
| EN | 0b | expository :: literary | 0.770 | 0.0006 |
| EN | 0b | expository :: narrative | 0.794 | 0.0006 |
| EN | 0b | literary :: narrative | 0.824 | 0.0006 |
| EN | 1A | argumentative :: expository | 0.809 | 0.0006 |
| EN | 1A | argumentative :: literary | 0.522 | 0.0006 |
| EN | 1A | argumentative :: narrative | 0.551 | 0.0006 |
| EN | 1A | expository :: literary | 0.722 | 0.0006 |
| EN | 1A | expository :: narrative | 0.663 | 0.0006 |
| EN | 1A | literary :: narrative | 0.802 | 0.0006 |
| EN | 1B | argumentative :: expository | 0.785 | 0.0006 |
| EN | 1B | argumentative :: literary | 0.781 | 0.0006 |
| EN | 1B | argumentative :: narrative | 0.625 | 0.0006 |
| EN | 1B | expository :: literary | 0.744 | 0.0006 |
| EN | 1B | expository :: narrative | 0.540 | 0.0006 |
| EN | 1B | literary :: narrative | 0.836 | 0.0006 |
| EN | 3B_mean_l42 | argumentative :: expository | 0.891 | 0.0006 |
| EN | 3B_mean_l42 | argumentative :: literary | 0.697 | 0.0006 |
| EN | 3B_mean_l42 | argumentative :: narrative | 0.724 | 0.0006 |
| EN | 3B_mean_l42 | expository :: literary | 0.657 | 0.0006 |
| EN | 3B_mean_l42 | expository :: narrative | 0.660 | 0.0006 |
| EN | 3B_mean_l42 | literary :: narrative | 0.876 | 0.0006 |
| ZH | 0b | argumentative :: expository | 0.759 | 0.0006 |
| ZH | 0b | argumentative :: literary | 0.628 | 0.0006 |
| ZH | 0b | argumentative :: narrative | 0.529 | 0.0006 |
| ZH | 0b | expository :: literary | 0.772 | 0.0006 |
| ZH | 0b | expository :: narrative | 0.556 | 0.0006 |
| ZH | 0b | literary :: narrative | 0.707 | 0.0006 |
| ZH | 1A | argumentative :: expository | 0.747 | 0.0006 |
| ZH | 1A | argumentative :: literary | 0.683 | 0.0006 |
| ZH | 1A | argumentative :: narrative | 0.426 | 0.0012 |
| ZH | 1A | expository :: literary | 0.747 | 0.0006 |
| ZH | 1A | expository :: narrative | 0.625 | 0.0006 |
| ZH | 1A | literary :: narrative | 0.641 | 0.0006 |
| ZH | 1B | argumentative :: expository | 0.881 | 0.0006 |
| ZH | 1B | argumentative :: literary | 0.833 | 0.0006 |
| ZH | 1B | argumentative :: narrative | 0.618 | 0.0006 |
| ZH | 1B | expository :: literary | 0.872 | 0.0006 |
| ZH | 1B | expository :: narrative | 0.640 | 0.0006 |
| ZH | 1B | literary :: narrative | 0.830 | 0.0006 |
| ZH | 3B_mean_l42 | argumentative :: expository | 0.924 | 0.0006 |
| ZH | 3B_mean_l42 | argumentative :: literary | 0.715 | 0.0006 |
| ZH | 3B_mean_l42 | argumentative :: narrative | 0.444 | 0.0026 |
| ZH | 3B_mean_l42 | expository :: literary | 0.640 | 0.0006 |
| ZH | 3B_mean_l42 | expository :: narrative | 0.349 | 0.0040 |
| ZH | 3B_mean_l42 | literary :: narrative | 0.776 | 0.0006 |

## Cross-lingual transfer (strict, depth 42)

| Direction | BA | Permutation p | Holm p |
| --- | --- | --- | --- |
| EN -> ZH | 0.0992 | 0.0006 | 0.0012 |
| ZH -> EN | 0.0729 | 0.0028 | 0.0028 |

## Cross-lingual adaptation (depth 42)

| Direction | Mode | BA | Matched strict BA | p |
| --- | --- | --- | --- | --- |
| EN -> ZH | unlabeled zscore | 0.2067 | 0.0954 | 0.0001 |
| EN -> ZH | unlabeled coral | 0.1604 | 0.0954 | 0.0001 |
| EN -> ZH | transductive | 0.2025 | — | 0.0001 |
| ZH -> EN | unlabeled zscore | 0.2012 | 0.0808 | 0.0001 |
| ZH -> EN | unlabeled coral | 0.1558 | 0.0808 | 0.0001 |
| ZH -> EN | transductive | 0.2104 | — | 0.0001 |

## Room A ↔ Room B anchors

| Comparison | Mantel r | p | Permutations | Delta r |
| --- | --- | --- | --- | --- |
| EN 1B full 150 | 0.154 | 0.701 | 720 | — |
| EN 1B bare Terra | 0.158 | 0.694 | 720 | 0.004 |
| EN 1B expository | 0.126 | 0.608 | 720 | -0.028 |
| EN 3B mean_l42 full | 0.103 | 0.769 | 720 | — |
| EN 1B five anchors (Qwen proxy omitted) | 0.158 | 0.850 | 120 | — |
| ZH 1B full | 0.175 | 0.746 | 720 | — |
| ZH 3B mean_l42 full | 0.078 | 0.867 | 720 | — |

Matched bare-size control subsets: r mean 0.156, 95% range [0.101, 0.216] over 1000 draws.

## Terra channel audit

| Lang | Layer | hi/lo AUC | Terra-Sol full | Terra-Sol bare | Terra-Astra bare | Terra-Sol control |
| --- | --- | --- | --- | --- | --- | --- |
| EN | 0b | 0.787 | 0.197 | 0.096 | 0.365 | 0.216 |
| EN | 1A | 0.593 | 0.286 | 0.191 | 0.211 | 0.345 |
| EN | 1B | 0.702 | 0.385 | 0.316 | 0.518 | 0.455 |
| EN | 3B_mean_l42 | 0.715 | 0.275 | 0.301 | 0.652 | 0.315 |
| ZH | 0b | 0.813 | 0.138 | 0.097 | 0.374 | 0.147 |
| ZH | 1A | 0.738 | 0.390 | 0.243 | 0.673 | 0.368 |
| ZH | 1B | 0.649 | 0.282 | 0.311 | 0.359 | 0.312 |
| ZH | 3B_mean_l42 | 0.602 | 0.174 | 0.264 | 0.417 | 0.204 |

## Headline pair AUCs

| Lang | Layer | Pair | Margin AUC |
| --- | --- | --- | --- |
| EN | 0b | claude-haiku-5-5 :: glm-5.3 | 0.807 |
| EN | 0b | deepseek-v4.1-flash :: claude-haiku-5-5 | 0.842 |
| EN | 0b | deepseek-v4.1-flash :: glm-5.3 | 0.929 |
| EN | 0b | qwen3.8-27b :: qwen3.8-flash | 0.755 |
| EN | 0b | qwen3.8-max-0902 :: qwen4-max | 0.975 |
| EN | 0b | gpt-5.6-sol :: gpt-5.6-terra | 0.659 |
| EN | 0b | gpt-6-astra :: gpt-6-sol | 0.876 |
| EN | 0b | gpt-6-sol :: gpt-6.2-sol | 0.947 |
| EN | 0b | kimi-k3 :: kimi-k3.1-pro | 0.898 |
| EN | 0b | kimi-k3 :: qwen3.8-2.4t-a95b | 0.769 |
| EN | 1A | claude-haiku-5-5 :: glm-5.3 | 0.649 |
| EN | 1A | deepseek-v4.1-flash :: claude-haiku-5-5 | 0.699 |
| EN | 1A | deepseek-v4.1-flash :: glm-5.3 | 0.692 |
| EN | 1A | qwen3.8-27b :: qwen3.8-flash | 0.649 |
| EN | 1A | qwen3.8-max-0902 :: qwen4-max | 0.727 |
| EN | 1A | gpt-5.6-sol :: gpt-5.6-terra | 0.581 |
| EN | 1A | gpt-6-astra :: gpt-6-sol | 0.673 |
| EN | 1A | gpt-6-sol :: gpt-6.2-sol | 0.739 |
| EN | 1A | kimi-k3 :: kimi-k3.1-pro | 0.649 |
| EN | 1A | kimi-k3 :: qwen3.8-2.4t-a95b | 0.568 |
| EN | 1B | claude-haiku-5-5 :: glm-5.3 | 0.792 |
| EN | 1B | deepseek-v4.1-flash :: claude-haiku-5-5 | 0.812 |
| EN | 1B | deepseek-v4.1-flash :: glm-5.3 | 0.844 |
| EN | 1B | qwen3.8-27b :: qwen3.8-flash | 0.710 |
| EN | 1B | qwen3.8-max-0902 :: qwen4-max | 0.906 |
| EN | 1B | gpt-5.6-sol :: gpt-5.6-terra | 0.638 |
| EN | 1B | gpt-6-astra :: gpt-6-sol | 0.807 |
| EN | 1B | gpt-6-sol :: gpt-6.2-sol | 0.804 |
| EN | 1B | kimi-k3 :: kimi-k3.1-pro | 0.907 |
| EN | 1B | kimi-k3 :: qwen3.8-2.4t-a95b | 0.823 |
| EN | 3B_mean_l42 | claude-haiku-5-5 :: glm-5.3 | 0.847 |
| EN | 3B_mean_l42 | deepseek-v4.1-flash :: claude-haiku-5-5 | 0.872 |
| EN | 3B_mean_l42 | deepseek-v4.1-flash :: glm-5.3 | 0.864 |
| EN | 3B_mean_l42 | qwen3.8-27b :: qwen3.8-flash | 0.705 |
| EN | 3B_mean_l42 | qwen3.8-max-0902 :: qwen4-max | 0.927 |
| EN | 3B_mean_l42 | gpt-5.6-sol :: gpt-5.6-terra | 0.707 |
| EN | 3B_mean_l42 | gpt-6-astra :: gpt-6-sol | 0.784 |
| EN | 3B_mean_l42 | gpt-6-sol :: gpt-6.2-sol | 0.845 |
| EN | 3B_mean_l42 | kimi-k3 :: kimi-k3.1-pro | 0.784 |
| EN | 3B_mean_l42 | kimi-k3 :: qwen3.8-2.4t-a95b | 0.761 |
| ZH | 0b | claude-haiku-5-5 :: glm-5.3 | 0.855 |
| ZH | 0b | deepseek-v4.1-flash :: claude-haiku-5-5 | 0.764 |
| ZH | 0b | deepseek-v4.1-flash :: glm-5.3 | 0.853 |
| ZH | 0b | qwen3.8-27b :: qwen3.8-flash | 0.624 |
| ZH | 0b | qwen3.8-max-0902 :: qwen4-max | 0.936 |
| ZH | 0b | gpt-5.6-sol :: gpt-5.6-terra | 0.724 |
| ZH | 0b | gpt-6-astra :: gpt-6-sol | 0.776 |
| ZH | 0b | gpt-6-sol :: gpt-6.2-sol | 0.859 |
| ZH | 0b | kimi-k3 :: kimi-k3.1-pro | 0.742 |
| ZH | 0b | kimi-k3 :: qwen3.8-2.4t-a95b | 0.845 |
| ZH | 1A | claude-haiku-5-5 :: glm-5.3 | 0.686 |
| ZH | 1A | deepseek-v4.1-flash :: claude-haiku-5-5 | 0.642 |
| ZH | 1A | deepseek-v4.1-flash :: glm-5.3 | 0.797 |
| ZH | 1A | qwen3.8-27b :: qwen3.8-flash | 0.600 |
| ZH | 1A | qwen3.8-max-0902 :: qwen4-max | 0.888 |
| ZH | 1A | gpt-5.6-sol :: gpt-5.6-terra | 0.617 |
| ZH | 1A | gpt-6-astra :: gpt-6-sol | 0.652 |
| ZH | 1A | gpt-6-sol :: gpt-6.2-sol | 0.710 |
| ZH | 1A | kimi-k3 :: kimi-k3.1-pro | 0.672 |
| ZH | 1A | kimi-k3 :: qwen3.8-2.4t-a95b | 0.707 |
| ZH | 1B | claude-haiku-5-5 :: glm-5.3 | 0.806 |
| ZH | 1B | deepseek-v4.1-flash :: claude-haiku-5-5 | 0.687 |
| ZH | 1B | deepseek-v4.1-flash :: glm-5.3 | 0.818 |
| ZH | 1B | qwen3.8-27b :: qwen3.8-flash | 0.646 |
| ZH | 1B | qwen3.8-max-0902 :: qwen4-max | 0.917 |
| ZH | 1B | gpt-5.6-sol :: gpt-5.6-terra | 0.706 |
| ZH | 1B | gpt-6-astra :: gpt-6-sol | 0.777 |
| ZH | 1B | gpt-6-sol :: gpt-6.2-sol | 0.776 |
| ZH | 1B | kimi-k3 :: kimi-k3.1-pro | 0.839 |
| ZH | 1B | kimi-k3 :: qwen3.8-2.4t-a95b | 0.881 |
| ZH | 3B_mean_l42 | claude-haiku-5-5 :: glm-5.3 | 0.889 |
| ZH | 3B_mean_l42 | deepseek-v4.1-flash :: claude-haiku-5-5 | 0.792 |
| ZH | 3B_mean_l42 | deepseek-v4.1-flash :: glm-5.3 | 0.869 |
| ZH | 3B_mean_l42 | qwen3.8-27b :: qwen3.8-flash | 0.592 |
| ZH | 3B_mean_l42 | qwen3.8-max-0902 :: qwen4-max | 0.844 |
| ZH | 3B_mean_l42 | gpt-5.6-sol :: gpt-5.6-terra | 0.670 |
| ZH | 3B_mean_l42 | gpt-6-astra :: gpt-6-sol | 0.729 |
| ZH | 3B_mean_l42 | gpt-6-sol :: gpt-6.2-sol | 0.888 |
| ZH | 3B_mean_l42 | kimi-k3 :: kimi-k3.1-pro | 0.762 |
| ZH | 3B_mean_l42 | kimi-k3 :: qwen3.8-2.4t-a95b | 0.764 |

## Notes

- Strict transfer never reads target statistics; adaptation reads only the independent unlabeled target fold.
- Every reported distance is prompt-centered; every classifier is fitted inside its training split.
- Permutation p-values are add-one upper-tail draws over frozen OOF scores.
