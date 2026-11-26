#!/usr/bin/env python3
"""Report OpenAI-compatible one-token reachability without printing response bodies."""

import argparse
from pathlib import Path

if __package__:
    from .sample_api import APIError, Client
else:
    from sample_api import APIError, Client


def smoke(client, model, *, thinking=None):
    mode = "default" if thinking is None else str(thinking).lower()
    label = f"{model} enable_thinking={mode}"
    try:
        result = client.complete(model, "Reply with one word: Ready.", thinking=thinking,
                                 max_tokens=1, attempts=1)
    except APIError as error:
        suffix = " (thinking required)" if error.thinking_required else ""
        print(f"{label} {error}{suffix}", flush=True)
        return error
    print(f"{label} HTTP 200 "
          f"content_chars={len(result['text'])} reasoning_chars={result['reasoning_chars']} "
          f"completion_tokens={result['completion_tokens']} finish={result['finish_reason']}", flush=True)
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--key-file", type=Path, required=True)
    parser.add_argument("--models", nargs="+", required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--try-thinking", action="store_true", help="Start disabled and retry thinking-required HTTP 400 responses.")
    mode.add_argument("--enable-thinking", action="store_true")
    args = parser.parse_args()
    try:
        client = Client(args.base_url, args.key_file)
    except (OSError, ValueError):
        parser.exit(1, "Could not initialize API client.\n")
    failures = 0
    for model in dict.fromkeys(args.models):
        initial = True if args.enable_thinking else False if args.try_thinking else None
        error = smoke(client, model, thinking=initial)
        if args.try_thinking and error and error.status == 400 and error.thinking_required:
            error = smoke(client, model, thinking=True)
        failures += error is not None
    return int(failures > 0)


if __name__ == "__main__":
    raise SystemExit(main())
