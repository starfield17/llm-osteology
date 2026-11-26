#!/usr/bin/env python3
"""Sample user-only chat completions into a resumable JSONL corpus."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

TEMPLATES = {
    "en": "Write a single cohesive paragraph of roughly 90 to 130 words in plain English prose. Do not include a title, bullet points, or Markdown formatting.",
    "zh": "请用自然流畅的中文写一段约 150 到 230 字的连贯散文段落，不要标题、不要分点列表、不要使用任何 Markdown 格式。",
}
THINK_TAG = re.compile(r"<\s*/?\s*think\b", re.I)


class APIError(RuntimeError):
    def __init__(self, diagnostic, *, status=None, thinking_required=False):
        super().__init__(diagnostic)
        self.status = status
        self.thinking_required = thinking_required


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


class Client:
    def __init__(self, base_url, key_file):
        url = urlsplit(base_url)
        if (url.scheme not in ("http", "https") or not url.hostname or url.username
                or url.password or url.query or url.fragment):
            raise ValueError("Supply an HTTP(S) API base URL without URL credentials")
        self.endpoint = base_url.rstrip("/") + "/chat/completions"
        self._key = key_file.read_text(encoding="utf-8").strip()
        if not self._key or any(c.isspace() for c in self._key):
            raise ValueError("Invalid API key file")

    def complete(self, model, prompt, *, thinking=None, max_tokens=None, attempts=4):
        payload = {"model": model, "messages": [{"role": "user", "content": prompt}]}
        if thinking is not None:
            payload["enable_thinking"] = thinking
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        request = Request(self.endpoint, json.dumps(payload).encode(), headers={
            "Authorization": "Bearer " + self._key, "Content-Type": "application/json",
        })
        for attempt in range(attempts):
            start = time.monotonic()
            retry_after = 0
            try:
                with build_opener(NoRedirect).open(request, timeout=90) as response:
                    return self._parse(json.load(response), time.monotonic() - start)
            except HTTPError as error:
                with error:
                    status = error.code
                    detail = error.read(8192).decode(errors="replace").lower() if status == 400 else ""
                    required = (
                        ("thinking" in detail or "reasoning" in detail)
                        and (
                            re.search(r"only support|must be|does not support|cannot be|not support|can't be|required|unsupported", detail)
                            or re.search(r"enable_thinking.{0,30}true", detail)
                        )
                    )
                    failure = APIError(f"HTTP {status}", status=status, thinking_required=bool(required))
                    if status != 429 and not 500 <= status < 600:
                        raise failure from None
                    delay = error.headers.get("Retry-After", "")
                    retry_after = min(int(delay), 30) if delay.isdecimal() else 0
            except (URLError, OSError):
                failure = APIError("transport failure")
            except (KeyError, ValueError, TypeError, IndexError, AttributeError):
                raise APIError("invalid completion response") from None
            if attempt < attempts - 1:
                time.sleep(max(retry_after, 2**attempt))
        raise failure from None

    def _parse(self, response, latency):
        choice = response["choices"][0]
        message = choice["message"]
        content = message.get("content")
        reasoning = message.get("reasoning_content")
        model = response.get("model")
        if any(value is not None and not isinstance(value, str) for value in (content, reasoning, model)):
            raise ValueError("Invalid completion fields")
        if any(self._key in (value or "") for value in (content, reasoning, model)):
            raise ValueError("Invalid completion fields")
        usage = response.get("usage") or {}
        counts = {name: usage.get(name) for name in ("prompt_tokens", "completion_tokens")}
        if any(value is not None and (type(value) is not int or value < 0) for value in counts.values()):
            raise ValueError("Invalid completion usage")
        finish = choice.get("finish_reason")
        return {
            "returned_model": model, "text": content or "", "reasoning_chars": len(reasoning or ""),
            "latency_s": round(latency, 4), **counts,
            "finish_reason": finish if finish in ("stop", "length", "content_filter", "tool_calls") else None,
        }


def load_prompts(path, lang):
    records = json.loads(path.read_text(encoding="utf-8"))
    prompts = {}
    for row in records:
        prompt_id = row["prompt_id"]
        direct = "text" in row
        if direct and row.get("lang", lang) != lang:
            continue
        text = row.get("text") if direct else row.get(f"topic_{lang}")
        if text is None and not direct:
            continue
        if (not isinstance(prompt_id, str) or not prompt_id or prompt_id in prompts
                or not isinstance(text, str) or not text.strip()):
            raise ValueError("Invalid or duplicate prompt")
        prompts[prompt_id] = text if direct else f"{text}\n\n{TEMPLATES[lang]}"
    if not prompts:
        raise ValueError("No prompts for the selected language")
    return prompts


def sample_key(row):
    key = row["prompt_id"], row["model"], row["lang"]
    if (not all(isinstance(value, str) and value for value in key)
            or not row["text"].strip() or THINK_TAG.search(row["text"])):
        raise ValueError("Invalid sample")
    return key


def read_samples(path):
    rows = {}
    if path.exists():
        with path.open(encoding="utf-8") as stream:
            for number, line in enumerate(stream, 1):
                try:
                    row = json.loads(line)
                    key = sample_key(row)
                    if key in rows:
                        raise ValueError("Duplicate sample")
                    rows[key] = row
                except (KeyError, ValueError, TypeError, AttributeError):
                    raise ValueError(f"Invalid existing sample at line {number}") from None
    return rows


def write_samples(path, rows):
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        partial = Path(stream.name)
        try:
            for key in sorted(rows):
                stream.write(json.dumps(rows[key], ensure_ascii=False, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            partial.replace(path)
        finally:
            partial.unlink(missing_ok=True)


def sample(client, key, text, digest, thinking):
    prompt_id, model, lang = key
    result = client.complete(model, text, thinking=thinking)
    if (not result["text"].strip() or THINK_TAG.search(result["text"])
            or result["finish_reason"] not in (None, "stop")):
        raise APIError("no complete answer in the content field")
    return dict(prompt_id=prompt_id, model=model, lang=lang, enable_thinking=thinking,
                prompt_sha256=digest, **result)


def run(args):
    prompts = load_prompts(args.prompts, args.lang)
    output = args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    thinking_models = set(args.thinking_models)
    if thinking_models.difference(args.models):
        raise ValueError("Thinking models must be among the selected models")
    defaults = False if args.disable_other_thinking else None
    with output.with_name("." + output.name + ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        rows = read_samples(output)
        pending = {}
        for prompt_id, text in prompts.items():
            digest = hashlib.sha256(text.encode()).hexdigest()
            for model in dict.fromkeys(args.models):
                key = prompt_id, model, args.lang
                thinking = True if model in thinking_models else defaults
                existing = rows.get(key)
                if existing is None:
                    pending[key] = text, digest, thinking
                elif ("prompt_sha256" in existing
                      and (existing["prompt_sha256"], existing.get("enable_thinking")) != (digest, thinking)):
                    raise ValueError("Existing sample has a different prompt or thinking mode")
        if not pending:
            print("All requested samples already present.")
            return 0

        client = Client(args.base_url, args.key_file)
        dirty = successes = failures = 0
        with ThreadPoolExecutor(max_workers=args.max_workers) as workers:
            futures = {workers.submit(sample, client, key, *params): key for key, params in pending.items()}
            try:
                for future in as_completed(futures):
                    key = futures[future]
                    try:
                        rows[key] = future.result()
                    except APIError:
                        failures += 1
                    else:
                        successes += 1
                        dirty += 1
                        if dirty >= 16:
                            write_samples(output, rows)
                            dirty = 0
            finally:
                for future in futures:
                    future.cancel()
                if dirty:
                    write_samples(output, rows)
        print(f"Saved {successes} new samples. Failed {failures}. Already present {len(rows) - successes}.")
        return int(failures > 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--key-file", type=Path, required=True)
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--lang", choices=TEMPLATES, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--thinking-models", nargs="*", default=())
    parser.add_argument("--disable-other-thinking", action="store_true")
    parser.add_argument("--max-workers", type=int, default=4)
    args = parser.parse_args()
    if args.max_workers < 1:
        parser.error("max-workers must be positive")
    try:
        return run(args)
    except (OSError, KeyError, ValueError, TypeError, AttributeError):
        parser.exit(1, "Sampling could not start or persist its output. Check inputs and output access.\n")


if __name__ == "__main__":
    raise SystemExit(main())
