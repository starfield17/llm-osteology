#!/usr/bin/env python3
"""Study 2 bare-HTTP sampling: 16 models x 150 bilingual prompts -> resumable JSONL.

- Zero system prompt; temperature/top_p omitted (factory defaults); User-Agent curl/8.5.
- Seed rows are reused from the archived seed JSONL files (zero wasted tokens).
- Bounded concurrency (6 workers per endpoint), exponential backoff on 429/5xx/timeouts.
- Thread-safe, flock-guarded, append-only JSONL (resumable across runs).
- After sampling: completeness verification, hygiene report, credential byte-scan,
  and a final per-model completion/token table. Use --report-only to skip sampling.

API keys are read from their cache files at runtime and are never printed or stored.
Endpoints are configured through neutral environment variables.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import json
import os
from pathlib import Path
import random
import re
import statistics
import threading
import time
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, Request, build_opener

ROOT = Path(__file__).resolve().parent.parent
PROMPTS_PATH = ROOT / "data" / "study2_prompts_150.json"
SEED_STEM = "pilot_expository"
SEED_PATHS = {"en": ROOT / "data" / f"{SEED_STEM}_en.jsonl",
              "zh": ROOT / "data" / f"{SEED_STEM}_zh.jsonl"}
OUT_PATHS = {"en": ROOT / "data" / "study2_en.jsonl",
             "zh": ROOT / "data" / "study2_zh.jsonl"}
REPORT_PATH = ROOT / "data" / "study2_sampling_report.json"
CLOUD_BASE_URL = os.environ.get("STUDY2_CLOUD_BASE_URL", "").strip()
CLOUD_KEY_FILE = Path(os.environ.get(
    "STUDY2_CLOUD_KEY_FILE", "~/.cache/study2_cloud.key")).expanduser()
RELAY_BASE_URL = os.environ.get("STUDY2_RELAY_BASE_URL", "").strip()
RELAY_KEYS_FILE = Path(os.environ.get(
    "STUDY2_RELAY_KEYS_FILE", "~/.cache/study2_relay_keys.json")).expanduser()

CREATED_FILES = [
    ROOT / "scripts" / "build_study2_prompts.py",
    ROOT / "scripts" / "run_study2_sampling.py",
    PROMPTS_PATH, OUT_PATHS["en"], OUT_PATHS["zh"], REPORT_PATH,
]

THINK_TAG = re.compile(r"<\s*/?\s*think\b", re.I)
HAN = re.compile(r"[一-鿿]")
MARKDOWN = re.compile(
    r"(^|\n)\s{0,3}(#{1,6}\s|[-*+]\s|\d+\.\s|>|```)"
    r"|\*\*[^*\n]+\*\*|__[^_\n]+__|`[^`\n]+`|\[[^\]\n]+\]\([^)\n]+\)")

# model -> (endpoint_type, api_protocol, enable_thinking, max_tokens, key_name)
MODELS = {
    "qwen3.8-max-0902":    ("cloud_api", "openai_chat", False, 512, None),
    "qwen3.8-27b":         ("cloud_api", "openai_chat", False, 512, None),
    "qwen3.8-flash":       ("cloud_api", "openai_chat", False, 512, None),
    "qwen4-max":           ("cloud_api", "openai_chat", False, 512, None),
    "kimi-k3.1-pro":       ("cloud_api", "openai_chat", False, 512, None),
    "deepseek-v4.1-flash": ("cloud_api", "openai_chat", False, 512, None),
    "kimi-k3":             ("cloud_api", "openai_chat", False, 512, None),
    "qwen3.8-2.4t-a95b":   ("cloud_api", "openai_chat", True, 2048, None),
    "glm-5.3":             ("cloud_api", "openai_chat", True, 2048, None),
    "gpt-5.6-sol":         ("third_party_relay", "openai_chat", None, 512, "gpt_sol"),
    "gpt-6-sol":           ("third_party_relay", "openai_chat", None, 512, "gpt_sol"),
    "gpt-6.2-sol":         ("third_party_relay", "openai_chat", None, 512, "gpt_sol"),
    "gpt-5.6-terra":       ("third_party_relay", "openai_chat", None, 512, "gpt_terra"),
    "gpt-6-astra":         ("third_party_relay", "openai_chat", None, 1024, "gpt_sol"),
    "grok-4.7":            ("third_party_relay", "openai_chat", None, 512, "grok"),
    "claude-haiku-5-5":    ("third_party_relay", "anthropic_messages", None, 512, "claude"),
}
SEED_IDS = {"en": {f"p{i:03d}" for i in range(1, 61)},
            "zh": {f"p{i:03d}" for i in range(1, 51)}}
ROW_FIELDS = ("prompt_id", "genre", "lang", "model", "endpoint_type", "api_protocol",
              "returned_model", "text", "prompt_tokens", "completion_tokens",
              "reasoning_chars", "latency_s", "enable_thinking", "seeded")
WRITE_LOCK = threading.Lock()


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


class SampleError(RuntimeError):
    def __init__(self, diagnostic, *, retryable=False):
        super().__init__(diagnostic)
        self.retryable = retryable


def load_keys():
    if not CLOUD_BASE_URL:
        raise ValueError("Missing cloud base URL")
    cloud = CLOUD_KEY_FILE.read_text(encoding="utf-8").strip()
    if not cloud or any(c.isspace() for c in cloud):
        raise ValueError("Invalid cloud key file")
    relay = json.loads(RELAY_KEYS_FILE.read_text(encoding="utf-8"))
    base = (RELAY_BASE_URL or relay.get("base_url") or "").rstrip("/")
    if not base:
        raise ValueError("Missing relay base URL")
    for name in ("gpt_sol", "gpt_terra", "grok", "claude"):
        if not isinstance(relay.get(name), str) or not relay[name]:
            raise ValueError("Invalid relay key file")
    return cloud, base, relay


def valid_text(text):
    return isinstance(text, str) and bool(text.strip()) and not THINK_TAG.search(text)


def http_json(url, payload, headers, timeout):
    request = Request(url, json.dumps(payload).encode(), headers=headers)
    with build_opener(NoRedirect).open(request, timeout=timeout) as response:
        return json.load(response)


def call_model(model, prompt, keys, attempts=6):
    """One bare-HTTP completion with retries. Returns normalized result dict."""
    endpoint_type, protocol, thinking, max_tokens, key_name = MODELS[model]
    cloud, relay_base, relay = keys
    if endpoint_type == "cloud_api":
        url, secret = CLOUD_BASE_URL, cloud
        headers = {"Authorization": "Bearer " + secret,
                   "Content-Type": "application/json", "User-Agent": "curl/8.5"}
        payload = {"model": model, "messages": [{"role": "user", "content": prompt}],
                   "enable_thinking": thinking, "max_tokens": max_tokens}
    elif protocol == "openai_chat":
        url, secret = relay_base + "/v1/chat/completions", relay[key_name]
        headers = {"Authorization": "Bearer " + secret,
                   "Content-Type": "application/json", "User-Agent": "curl/8.5"}
        payload = {"model": model, "messages": [{"role": "user", "content": prompt}],
                   "max_tokens": max_tokens}
    else:
        url, secret = relay_base + "/v1/messages", relay[key_name]
        headers = {"x-api-key": secret, "anthropic-version": "2023-06-01",
                   "Content-Type": "application/json", "User-Agent": "curl/8.5"}
        payload = {"model": model, "messages": [{"role": "user", "content": prompt}],
                   "max_tokens": max_tokens}
    timeout = 180 if thinking else 120

    last = None
    thinking_exhausted = False
    for attempt in range(attempts):
        if thinking_exhausted:
            # Factory-default thinking consumed the whole budget with no text:
            # retry with thinking disabled so content can fit in max_tokens.
            payload["thinking"] = {"type": "disabled"}
        start = time.monotonic()
        retry_after = 0
        result = None
        try:
            data = http_json(url, payload, headers, timeout)
            latency = round(time.monotonic() - start, 4)
            if protocol == "anthropic_messages":
                blocks = data.get("content") or []
                text = "".join(b.get("text", "") for b in blocks
                               if isinstance(b, dict) and b.get("type") == "text")
                usage = data.get("usage") or {}
                thinking_exhausted = (
                    data.get("stop_reason") == "max_tokens" and not text.strip()
                    and any(isinstance(b, dict) and b.get("type") == "thinking" for b in blocks))
                result = {"returned_model": data.get("model"), "text": text,
                          "reasoning_chars": sum(len(b.get("thinking", "") or "") for b in blocks
                                                 if isinstance(b, dict) and b.get("type") == "thinking"),
                          "prompt_tokens": usage.get("input_tokens"),
                          "completion_tokens": usage.get("output_tokens"),
                          "latency_s": latency,
                          "finished": data.get("stop_reason") in ("end_turn", "stop_sequence", None)}
            else:
                message = data["choices"][0]["message"]
                content = message.get("content")
                reasoning = message.get("reasoning_content")
                usage = data.get("usage") or {}
                result = {"returned_model": data.get("model"), "text": content or "",
                          "reasoning_chars": len(reasoning or ""),
                          "prompt_tokens": usage.get("prompt_tokens"),
                          "completion_tokens": usage.get("completion_tokens"),
                          "latency_s": latency,
                          "finished": data["choices"][0].get("finish_reason") in ("stop", None)}
            for value in (result["text"], result["returned_model"]):
                if value is not None and not isinstance(value, str):
                    raise ValueError("invalid field type")
                if value and secret in value:
                    raise ValueError("credential echoed in response")
            for name in ("prompt_tokens", "completion_tokens"):
                value = result[name]
                if value is not None and (type(value) is not int or value < 0):
                    raise ValueError("invalid usage")
            if not valid_text(result["text"]):
                last = SampleError("empty or think-tagged content", retryable=True)
                result = None
            elif not result["finished"] and attempt < attempts - 1:
                last = SampleError("truncated completion", retryable=True)
                result = None
            if result is not None:
                return result
        except HTTPError as error:
            with error:
                status = error.code
                delay = error.headers.get("Retry-After", "") if error.headers else ""
            retry_after = min(int(delay), 60) if delay.isdecimal() else 0
            last = SampleError(f"HTTP {status}", retryable=(status == 429 or 500 <= status < 600))
            if not last.retryable:
                raise last from None
        except (URLError, OSError):
            last = SampleError("transport failure", retryable=True)
        except (KeyError, ValueError, TypeError, IndexError, AttributeError):
            last = SampleError("invalid completion response", retryable=True)
        if attempt < attempts - 1:
            time.sleep(max(retry_after, min(30, 2 ** attempt)) + random.uniform(0, 1))
    raise last if last is not None else SampleError("no response")


def read_existing(path, lang):
    rows = {}
    if not path.exists():
        return rows
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            try:
                row = json.loads(line)
                if any(field not in row for field in ROW_FIELDS):
                    raise ValueError("missing field")
                if row["lang"] != lang or row["model"] not in MODELS:
                    raise ValueError("wrong lang or unknown model")
                if not valid_text(row["text"]):
                    raise ValueError("invalid text")
                key = (row["model"], row["prompt_id"])
                if key in rows:
                    raise ValueError("duplicate")
                rows[key] = row
            except (KeyError, ValueError, TypeError) as error:
                raise ValueError(f"Invalid existing sample at {path.name}:{number}") from error
    return rows


def seed_rows(lang):
    """Matching seed rows, normalized to the study2 schema (never modifies seeds)."""
    allowed = SEED_IDS[lang]
    for line in SEED_PATHS[lang].read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["prompt_id"] not in allowed or row["lang"] != lang:
            continue
        model = row["model"]
        if model not in MODELS or MODELS[model][0] != "cloud_api":
            continue
        if row["enable_thinking"] is not MODELS[model][2] or not valid_text(row["text"]):
            continue
        yield {"prompt_id": row["prompt_id"], "genre": "expository", "lang": lang,
               "model": model, "endpoint_type": MODELS[model][0],
               "api_protocol": MODELS[model][1],
               "returned_model": row.get("returned_model"), "text": row["text"],
               "prompt_tokens": row.get("prompt_tokens"),
               "completion_tokens": row.get("completion_tokens"),
               "reasoning_chars": row.get("reasoning_chars", 0),
               "latency_s": row.get("latency_s"),
               "enable_thinking": row["enable_thinking"], "seeded": True}


def append_row(handle, row):
    with WRITE_LOCK:
        handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def sample_pair(model, prompt_id, lang, prompt_text, genre, keys):
    result = call_model(model, prompt_text, keys)
    return {"prompt_id": prompt_id, "genre": genre, "lang": lang, "model": model,
            "endpoint_type": MODELS[model][0], "api_protocol": MODELS[model][1],
            "returned_model": result["returned_model"],
            "text": result["text"], "prompt_tokens": result["prompt_tokens"],
            "completion_tokens": result["completion_tokens"],
            "reasoning_chars": result["reasoning_chars"], "latency_s": result["latency_s"],
            "enable_thinking": MODELS[model][2], "seeded": False}


def run_sampling(prompts, keys, max_workers):
    handles, rows = {}, {}
    try:
        for lang, path in OUT_PATHS.items():
            handle = path.open("a", encoding="utf-8")
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise RuntimeError(f"Another run holds {path.name}") from None
            handles[lang] = handle
            rows[lang] = read_existing(path, lang)

        # 1) Seed reuse.
        seeded_new = {"en": 0, "zh": 0}
        for lang in ("en", "zh"):
            for row in seed_rows(lang):
                key = (row["model"], row["prompt_id"])
                if key not in rows[lang]:
                    rows[lang][key] = row
                    append_row(handles[lang], row)
                    seeded_new[lang] += 1
        print(f"Seed reuse: +{seeded_new['en']} EN, +{seeded_new['zh']} ZH "
              f"(present totals: {len(rows['en'])} EN, {len(rows['zh'])} ZH)", flush=True)

        # 2) Pending pairs across all 16 models.
        pending = {"cloud_api": [], "third_party_relay": []}
        for lang in ("en", "zh"):
            for prompt in prompts:
                prompt_id, genre = prompt["prompt_id"], prompt["genre"]
                text = prompt[f"prompt_{lang}"]
                for model in MODELS:
                    if (model, prompt_id) not in rows[lang]:
                        pending[MODELS[model][0]].append((model, prompt_id, lang, text, genre))
        total = sum(len(items) for items in pending.values())
        print(f"Pending API calls: {total} "
              f"(cloud_api {len(pending['cloud_api'])}, "
              f"third_party_relay {len(pending['third_party_relay'])})", flush=True)
        if total == 0:
            return rows, 0

        done = failures = 0
        failed_keys = []
        pools = {provider: ThreadPoolExecutor(max_workers=max_workers)
                 for provider in pending if pending[provider]}
        try:
            futures = {}
            for provider, items in pending.items():
                if provider not in pools:
                    continue
                for item in items:
                    future = pools[provider].submit(sample_pair, *item, keys)
                    futures[future] = item
            for future in as_completed(futures):
                model, prompt_id, lang, _, _ = futures[future]
                try:
                    row = future.result()
                except SampleError as error:
                    failures += 1
                    failed_keys.append((model, prompt_id, lang, str(error)))
                else:
                    rows[lang][(model, prompt_id)] = row
                    append_row(handles[lang], row)
                    done += 1
                if (done + failures) % 100 == 0:
                    print(f"progress: {done + failures}/{total} "
                          f"(ok {done}, failed {failures})", flush=True)
        finally:
            for pool in pools.values():
                pool.shutdown(wait=False, cancel_futures=True)
        print(f"Sampling finished: {done} new, {failures} failed.", flush=True)
        for model, prompt_id, lang, diagnostic in failed_keys[:20]:
            print(f"  FAILED {lang} {model} {prompt_id}: {diagnostic}", flush=True)
        return rows, failures
    finally:
        for handle in handles.values():
            handle.close()


# ---------------- verification, report, hygiene ----------------

def en_words(text):
    return len(text.split())


def zh_han(text):
    return len(HAN.findall(text))


def single_paragraph(text):
    return "\n" not in text.strip()


def has_markdown(text):
    return bool(MARKDOWN.search(text))


def median(values):
    return round(statistics.median(values), 1) if values else None


def build_report(rows, prompts):
    genre_of = {prompt["prompt_id"]: prompt["genre"] for prompt in prompts}
    expected = len(MODELS) * len(prompts)
    report = {"expected_rows_per_lang": expected, "models_expected": len(MODELS),
              "prompts_expected": len(prompts), "completeness": {}, "models": {},
              "genre_punctuation_preview": {}, "token_totals": {}}
    totals = {"prompt_tokens": 0, "completion_tokens": 0, "reasoning_chars": 0}
    for lang in ("en", "zh"):
        data = list(rows[lang].values())
        empty = sum(1 for row in data if not row["text"].strip())
        think = sum(1 for row in data if THINK_TAG.search(row["text"]))
        report["completeness"][lang] = {
            "rows": len(data), "unique_model_prompt_pairs": len(rows[lang]),
            "empty_text": empty, "think_tags": think,
            "complete": len(rows[lang]) == expected and empty == 0 and think == 0}
    for model, (endpoint_type, api_protocol, thinking, _, _) in MODELS.items():
        entry = {"endpoint_type": endpoint_type, "api_protocol": api_protocol,
                 "enable_thinking": thinking}
        for lang in ("en", "zh"):
            subset = [row for row in rows[lang].values() if row["model"] == model]
            texts = [row["text"] for row in subset]
            entry[f"rows_{lang}"] = len(subset)
            entry[f"prompt_tokens_{lang}"] = sum(row["prompt_tokens"] or 0 for row in subset)
            entry[f"completion_tokens_{lang}"] = sum(row["completion_tokens"] or 0 for row in subset)
            entry[f"reasoning_chars_{lang}"] = sum(row["reasoning_chars"] or 0 for row in subset)
            entry[f"seeded_rows_{lang}"] = sum(1 for row in subset if row["seeded"])
            if lang == "en":
                entry["median_en_words"] = median([en_words(t) for t in texts])
            else:
                entry["median_zh_han_chars"] = median([zh_han(t) for t in texts])
            entry[f"single_paragraph_pct_{lang}"] = (
                round(100 * sum(single_paragraph(t) for t in texts) / len(texts), 2)
                if texts else None)
            entry[f"markdown_pct_{lang}"] = (
                round(100 * sum(has_markdown(t) for t in texts) / len(texts), 2)
                if texts else None)
            totals["prompt_tokens"] += entry[f"prompt_tokens_{lang}"]
            totals["completion_tokens"] += entry[f"completion_tokens_{lang}"]
            totals["reasoning_chars"] += entry[f"reasoning_chars_{lang}"]
        entry["complete"] = entry["rows_en"] == 150 and entry["rows_zh"] == 150
        report["models"][model] = entry
    for genre in ("expository", "literary", "argumentative", "narrative"):
        preview = {}
        for lang in ("en", "zh"):
            subset = [row for row in rows[lang].values()
                      if genre_of.get(row["prompt_id"]) == genre]
            texts = [row["text"] for row in subset]
            em_dash = sum(t.count("—") for t in texts)
            semicolon = sum(t.count(";") + t.count("；") for t in texts)
            if lang == "en":
                units = sum(en_words(t) for t in texts)
                unit_name = "per_1000_words"
            else:
                units = sum(zh_han(t) for t in texts)
                unit_name = "per_1000_han_chars"
            scale = 1000 / units if units else 0
            preview[lang] = {"rows": len(subset), "em_dash_count": em_dash,
                             "semicolon_count": semicolon,
                             f"em_dash_{unit_name}": round(em_dash * scale, 2),
                             f"semicolon_{unit_name}": round(semicolon * scale, 2)}
        report["genre_punctuation_preview"][genre] = preview
    report["token_totals"] = totals
    return report


def credential_scan():
    secrets = []
    if CLOUD_KEY_FILE.is_file():
        value = CLOUD_KEY_FILE.read_text(encoding="utf-8").strip()
        if value:
            secrets.append(value.encode())
    if RELAY_KEYS_FILE.is_file():
        try:
            relay = json.loads(RELAY_KEYS_FILE.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            relay = {}
        if isinstance(relay, dict):
            secrets.extend(value.encode() for name, value in relay.items()
                           if name != "base_url" and isinstance(value, str) and value)
    leaks = []
    for path in CREATED_FILES:
        data = path.read_bytes() if path.exists() else b""
        if any(secret and secret in data for secret in secrets):
            leaks.append(str(path.relative_to(ROOT)))
    return {"files_scanned": [str(p.relative_to(ROOT)) for p in CREATED_FILES],
            "secrets_checked": len(secrets), "leaks_found": len(leaks),
            "leaking_files": leaks, "clean": not leaks}


def print_final_table(report):
    expected = report["expected_rows_per_lang"]
    print(f"\nStudy 2 sampling status ({report['models_expected']} models x {report['prompts_expected']} prompts x 2 langs)")
    header = f"{'model':<22}{'endpoint':<18}{'EN':>5}{'ZH':>5}{'prompt_tok':>12}{'compl_tok':>12}  status"
    print(header)
    print("-" * len(header))
    for model, entry in report["models"].items():
        status = "OK" if entry["complete"] else "INCOMPLETE"
        print(f"{model:<22}{entry['endpoint_type']:<18}{entry['rows_en']:>5}{entry['rows_zh']:>5}"
              f"{entry['prompt_tokens_en'] + entry['prompt_tokens_zh']:>12}"
              f"{entry['completion_tokens_en'] + entry['completion_tokens_zh']:>12}  {status}")
    totals = report["token_totals"]
    print("-" * len(header))
    print(f"TOTAL prompt_tokens={totals['prompt_tokens']} "
          f"completion_tokens={totals['completion_tokens']} "
          f"reasoning_chars={totals['reasoning_chars']}")
    for lang in ("en", "zh"):
        comp = report["completeness"][lang]
        print(f"{lang}: {comp['rows']}/{expected} rows, empty={comp['empty_text']}, "
              f"think_tags={comp['think_tags']}, complete={comp['complete']}")
    scan = report["credential_scan"]
    print(f"Credential byte-scan: {'CLEAN' if scan['clean'] else 'LEAK DETECTED'} "
          f"({scan['secrets_checked']} secrets x {len(scan['files_scanned'])} files)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-workers", type=int, default=6,
                        help="concurrent workers per provider (default 6)")
    parser.add_argument("--report-only", action="store_true",
                        help="skip sampling; verify, report, and scan only")
    args = parser.parse_args()
    if args.max_workers < 1:
        parser.error("max-workers must be positive")

    prompts = json.loads(PROMPTS_PATH.read_text(encoding="utf-8"))
    if len(prompts) != 150:
        parser.exit(1, "Prompt bank must contain exactly 150 prompts.\n")

    failures = 0
    if args.report_only:
        rows = {lang: read_existing(path, lang) for lang, path in OUT_PATHS.items()}
    else:
        keys = load_keys()
        rows, failures = run_sampling(prompts, keys, args.max_workers)

    report = build_report(rows, prompts)
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                           encoding="utf-8")
    report["credential_scan"] = credential_scan()
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                           encoding="utf-8")
    print_final_table(report)
    complete = all(report["completeness"][lang]["complete"] for lang in ("en", "zh"))
    if not report["credential_scan"]["clean"]:
        print("WARNING: credential material detected in created files!", flush=True)
        return 1
    return 0 if complete and failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
