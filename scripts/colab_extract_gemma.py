#!/usr/bin/env python3
"""Extract both languages with one frozen Gemma checkpoint on A100 or L4."""

import argparse
import hashlib
import json
import re
from pathlib import Path
import sys
import time
from zipfile import ZipFile
from zlib import error as CompressionError

import numpy as np

if Path(__file__).with_name("gemma_probe.py").is_file():
    from gemma_probe import (EXTRA_SCALARS, HIDDEN_DEPTHS, HIDDEN_VIEWS, MODEL_ID, RADAR,
                             REVISION, ROLE_SCALARS, UNIVERSAL_CANDIDATES,
                             ZH_UNIVERSAL_CANDIDATES, candidate_manifest,
                             extract_passage_features, load_reference)
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from osteology.gemma_probe import (EXTRA_SCALARS, HIDDEN_DEPTHS, HIDDEN_VIEWS, MODEL_ID,
                                       RADAR, REVISION, ROLE_SCALARS, UNIVERSAL_CANDIDATES,
                                       ZH_UNIVERSAL_CANDIDATES, candidate_manifest,
                                       extract_passage_features, load_reference)

GPUS = ("A100", "L4", "G4", "H100")
HIDDEN_WIDTH = 2560
SCHEMA = 2
GEMMA_FAMILY = re.compile(r"(?:^|[/_:.-])gemma(?:[0-9]|[-_.:/]|$)", re.I)
IDENTITY_FIELDS = ("prompt_id", "model", "lang")
LANGS = ("en", "zh")
DROP_REASONS = {"non-single-token", "special-token", "duplicate-id", "non-reversible"}


def read_input(path):
    data = path.read_bytes()
    rows = [json.loads(line) for line in data.splitlines()]
    seen = set()
    for row in rows:
        key = tuple(row[field] for field in IDENTITY_FIELDS)
        if (not all(isinstance(value, str) and value.strip() for value in key)
                or key in seen or row["lang"] not in LANGS
                or not isinstance(row.get("text"), str) or not row["text"].strip()):
            raise ValueError("Expected unique nonempty prompt/model/language passage rows")
        if "genre" in row and not (isinstance(row["genre"], str) and row["genre"].strip()):
            raise ValueError("Optional genre must be a nonempty string")
        if GEMMA_FAMILY.search(row["model"]):
            raise ValueError("Study 2 authors must be outside the Gemma judge family")
        seen.add(key)
    if not rows:
        raise ValueError("Expected at least one passage")
    return rows, hashlib.sha256(data).hexdigest()


def verify_gpu(gpu):
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA runtime is required")
    gpu_name = torch.cuda.get_device_name(0)
    name_ok = (gpu == "G4") or (gpu in gpu_name)
    if gpu not in GPUS or not name_ok or not torch.cuda.is_bf16_supported():
        raise RuntimeError(f"Allocated GPU ({gpu_name}) must match the requested BF16 {gpu}")


def _block(name, count, width):
    dtype = np.float16 if name in HIDDEN_VIEWS else np.float32
    return np.empty((count, width), dtype=dtype)


def extract(input_path, path, gpu):
    verify_gpu(gpu)
    rows, digest = read_input(input_path)
    tokenizer, model = load_reference()
    config = model.config.text_config
    if config.num_hidden_layers != 42 or config.hidden_size != HIDDEN_WIDTH:
        raise ValueError("Gemma text architecture differs from the pinned checkpoint")
    manifests = {lang: candidate_manifest(tokenizer, lang) for lang in LANGS}
    blocks = {}
    for lang in LANGS:
        count = sum(row["lang"] == lang for row in rows)
        forms = manifests[lang][0]
        blocks[lang] = {
            "radar": _block("radar", count, len(RADAR)),
            "extra_scalars": _block("extra_scalars", count, len(EXTRA_SCALARS)),
            "role_scalars": _block("role_scalars", count, len(ROLE_SCALARS)),
            **{name: _block(name, count, HIDDEN_WIDTH) for name in HIDDEN_VIEWS},
            "opp_z": _block("opp_z", count, len(forms)),
            "opp_o": _block("opp_o", count, len(forms)),
            "opp_e": _block("opp_e", count, len(forms)),
            "opp_v": _block("opp_v", count, len(forms)),
        }
    counters = {lang: 0 for lang in LANGS}
    started = time.monotonic()
    for number, row in enumerate(rows, 1):
        lang = row["lang"]
        result = extract_passage_features(row["text"], tokenizer, model, lang=lang,
                                          candidates=manifests[lang])
        if ((tuple(result["candidate_forms"]), tuple(result["candidate_ids"]))
                != manifests[lang][:2]
                or list(result["candidate_dropped"]) != manifests[lang][2]):
            raise ValueError("Reference candidate schema changed between passages")
        for name, block in blocks[lang].items():
            block[counters[lang]] = result[name].numpy()
        counters[lang] += 1
        if number == 20:
            elapsed = time.monotonic() - started
            projected = elapsed / number * len(rows) / 60
            print(f"[canary] 20 passages in {elapsed:.1f}s; "
                  f"projected total {projected:.1f} min for {len(rows)} passages", flush=True)
        elif number % 200 == 0:
            elapsed = time.monotonic() - started
            print(f"[progress] {number}/{len(rows)} passages in {elapsed:.1f}s", flush=True)
    elapsed = time.monotonic() - started

    metadata = {
        "schema": SCHEMA, "model": MODEL_ID, "revision": REVISION, "gpu": gpu,
        "input_sha256": digest, "truncated_passages": 0,
        "hidden_layers": list(HIDDEN_DEPTHS), "hidden_views": list(HIDDEN_VIEWS),
        "radar_columns": list(RADAR), "extra_scalar_columns": list(EXTRA_SCALARS),
        "role_scalar_columns": list(ROLE_SCALARS),
        "total_passages": len(rows), "elapsed_s": round(elapsed, 3),
    }
    for lang in LANGS:
        forms, ids, dropped = manifests[lang]
        metadata[f"{lang}_candidate_forms"] = list(forms)
        metadata[f"{lang}_candidate_ids"] = list(ids)
        metadata[f"{lang}_candidate_dropped"] = dropped
    payload = {"metadata": json.dumps(metadata)}
    for lang, features in blocks.items():
        payload.update({f"{lang}_{name}": values for name, values in features.items()})
        selected = [row for row in rows if row["lang"] == lang]
        payload[f"{lang}_prompt_id"] = np.asarray([row["prompt_id"] for row in selected], dtype=str)
        payload[f"{lang}_model"] = np.asarray([row["model"] for row in selected], dtype=str)
        payload[f"{lang}_genre"] = np.asarray([row.get("genre", "unknown") for row in selected], dtype=str)
        payload[f"{lang}_text_sha256"] = np.asarray(
            [hashlib.sha256(row["text"].encode("utf-8")).hexdigest() for row in selected], dtype=str)
    temp = path.with_name(path.name + ".partial")
    try:
        with temp.open("wb") as stream:
            np.savez_compressed(stream, **payload)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def _check_candidates(metadata, lang):
    registered = UNIVERSAL_CANDIDATES if lang == "en" else ZH_UNIVERSAL_CANDIDATES
    forms = metadata[f"{lang}_candidate_forms"]
    ids = metadata[f"{lang}_candidate_ids"]
    dropped = metadata[f"{lang}_candidate_dropped"]
    if not isinstance(forms, list) or not isinstance(ids, list) or not isinstance(dropped, list):
        raise ValueError("Feature archive contains an invalid opportunity manifest")
    if len(forms) != len(ids) or len(set(forms)) != len(forms) or len(set(ids)) != len(ids):
        raise ValueError("Feature archive candidate forms and IDs are inconsistent")
    if not all(isinstance(tid, int) for tid in ids):
        raise ValueError("Feature archive candidate IDs must be integers")
    if forms != [form for form in registered if form in set(forms)]:
        raise ValueError("Feature archive candidate forms differ from registration order")
    dropped_forms = []
    for entry in dropped:
        if (not isinstance(entry, list) or len(entry) != 2 or entry[0] not in registered
                or entry[1] not in DROP_REASONS or entry[0] in set(forms)):
            raise ValueError("Feature archive candidate drop records are invalid")
        dropped_forms.append(entry[0])
    if len(set(dropped_forms)) != len(dropped_forms):
        raise ValueError("Feature archive repeats a dropped candidate form")
    if set(forms) | set(dropped_forms) != set(registered):
        raise ValueError("Feature archive does not account for every registered candidate")
    return forms, ids


def validate_archive(path, rows, digest, gpu=None):
    with ZipFile(path) as archive:
        try:
            damaged = archive.testzip()
        except CompressionError:
            raise ValueError("Feature archive has a damaged compressed member") from None
        if damaged is not None:
            raise ValueError("Feature archive failed CRC verification")
    with np.load(path, allow_pickle=False) as archive:
        metadata = json.loads(archive["metadata"].item())
        expected = {
            "schema": SCHEMA, "model": MODEL_ID, "revision": REVISION,
            "input_sha256": digest, "truncated_passages": 0, "total_passages": len(rows),
            "hidden_layers": list(HIDDEN_DEPTHS), "hidden_views": list(HIDDEN_VIEWS),
            "radar_columns": list(RADAR), "extra_scalar_columns": list(EXTRA_SCALARS),
            "role_scalar_columns": list(ROLE_SCALARS),
        }
        if (any(metadata.get(key) != value for key, value in expected.items())
                or metadata.get("gpu") not in GPUS or (gpu and metadata["gpu"] != gpu)
                or not isinstance(metadata.get("elapsed_s"), (int, float))
                or metadata["elapsed_s"] < 0):
            raise ValueError("Feature archive metadata differs from the extraction request")
        candidates = {lang: _check_candidates(metadata, lang) for lang in LANGS}
        keys = {"metadata"}
        for lang in LANGS:
            forms, _ = candidates[lang]
            subset = [row for row in rows if row["lang"] == lang]
            columns = {
                "prompt_id": np.asarray([row["prompt_id"] for row in subset], dtype=str),
                "model": np.asarray([row["model"] for row in subset], dtype=str),
                "genre": np.asarray([row.get("genre", "unknown") for row in subset], dtype=str),
                "text_sha256": np.asarray(
                    [hashlib.sha256(row["text"].encode("utf-8")).hexdigest() for row in subset],
                    dtype=str),
            }
            for field, expected_values in columns.items():
                key = f"{lang}_{field}"
                keys.add(key)
                if not np.array_equal(archive[key], expected_values):
                    raise ValueError("Feature archive row order differs from the extraction request")
            widths = {
                "radar": len(RADAR), "extra_scalars": len(EXTRA_SCALARS),
                "role_scalars": len(ROLE_SCALARS),
                **dict.fromkeys(HIDDEN_VIEWS, HIDDEN_WIDTH),
                "opp_z": len(forms), "opp_o": len(forms), "opp_e": len(forms),
                "opp_v": len(forms),
            }
            for name, width in widths.items():
                key = f"{lang}_{name}"
                keys.add(key)
                values = archive[key]
                dtype = np.float16 if name in HIDDEN_VIEWS else np.float32
                if (values.shape != (len(subset), width) or values.dtype != dtype
                        or not np.isfinite(values).all()):
                    raise ValueError("Feature block shape, dtype or values are invalid")
        if set(archive.files) != keys or len(archive.files) != len(keys):
            raise ValueError("Feature archive contains unexpected blocks")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpu", choices=GPUS, required=True)
    args = parser.parse_args()
    extract(args.input, args.output, args.gpu)


if __name__ == "__main__":
    main()