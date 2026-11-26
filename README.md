# llm-osteology

Single-passage typography, dependency syntax and frozen-model probes for studying language-model fingerprints under controlled prompts.

- [Study 1 findings](docs/STUDY1_KAGGLE_CLUES.md), [model-level aggregate](data/study1_aggregate.json) and [centroid figure](figures/study1_18model_centroid_matrix.png)
- [Study 2 probes](src/osteology) and [sampling and extraction tools](scripts)
- [Expository seed topics](data/seed_expository_prompts.json) and expository pilot responses ([English](data/pilot_expository_en.jsonl), [Chinese](data/pilot_expository_zh.jsonl))

## Local setup

```bash
python -m pip install -e '.[test]'
python -m pytest -q
```

The CPU tests use synthetic Gemma inputs. To parse real passages, pass a spaCy dependency pipeline to `extract_syntax`. The GPU worker uses the pinned `gemma` extra's Transformers version.

## Study 2 workflow

- `scripts/sample_api.py` accepts a JSON array of prompts with `prompt_id` and either complete `text` or `topic_en` / `topic_zh`. Topic fields use the original expository wrapper. The output is saved as resumable JSONL keyed by prompt, model and language. Copy a seed JSONL to a working output path to reuse its rows. `--thinking-models` enables thinking on selected models. `--disable-other-thinking` explicitly disables it on the rest for providers that support the flag.
- `scripts/run_colab_extract.py --input PANEL.jsonl --output FEATURES.npz` accepts a combined bilingual JSONL. Each row supplies `prompt_id`, `model`, `lang` and `text`. Use the Lab interpreter to launch the script. The runner uses the installed Colab CLI and its existing account login. It records the CU budget in an ignored local directory and publishes an archive after identity, CRC and teardown checks. The response text stays out of the archive.
- `distance_geometry` expects a matched model-by-prompt panel for each genre or language. Its raw view uses the original feature axes. The prompt-centered view removes each prompt's across-model mean and scales each axis by the study cohort's standard deviation. Pass `standardize=False` for centered hidden-state geometry in the original units. Use `cross_genre_invariance` with exact permutations for up to nine models or an explicit Monte Carlo draw count for larger panels. `shared_anchor_mantel` uses exact enumeration with the six-anchor aggregate, including when only five anchors are available.
