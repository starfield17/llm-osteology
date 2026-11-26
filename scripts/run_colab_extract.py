#!/usr/bin/env python3
"""Manage a single budgeted Colab assignment for the bilingual Gemma probe."""

import argparse
from contextlib import contextmanager
from decimal import Decimal
import fcntl
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import time
from uuid import uuid4
from zipfile import BadZipFile

if __package__:
    from .colab_extract_gemma import read_input, validate_archive
else:
    from colab_extract_gemma import read_input, validate_archive

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / ".colab"
LAB = sys.executable
COLAB = shutil.which("colab") or str(Path(sys.executable).with_name("colab"))
SESSION = ("-s", "osteology-gemma")
NO_SESSIONS = "No active sessions found on server."
ZERO = re.compile(r"^Active assignments:[ \t]*0[ \t]*$", re.M)
BALANCE = re.compile(r"^Current balance:[ \t]*([\d.]+) compute units", re.M)
RATE = re.compile(r"^Usage rate:[ \t]*([\d.]+)/hr", re.M)
CAP = Decimal("3.0")
STOP_RESERVE_SECONDS = 240
CLI_ENTRY = """
import os
import runpy
import sys
from uuid import UUID

import rich.traceback
from colab_cli import common
from colab_cli.client import Assignment, Client, ColabRequestError
from colab_cli.commands.session import resolve_runtime_options
from colab_cli.utils import get_status_code

original_traceback = rich.traceback.install
def redacted_traceback(*args, **kwargs):
    kwargs["show_locals"] = False
    return original_traceback(*args, **kwargs)

class NoHistory:
    def log_event(self, *args, **kwargs):
        pass

rich.traceback.install = redacted_traceback
common.setup_logging = lambda *args, **kwargs: None
common.HistoryLogger = NoHistory
sys.argv = sys.argv[1:]
try:
    if "OSTEOLOGY_COLAB_NONCE" in os.environ:
        nonce = UUID(os.environ["OSTEOLOGY_COLAB_NONCE"])
        if sys.argv[-1] == "reconcile-owned-allocation":
            variant, accelerator, shape = resolve_runtime_options(os.environ["OSTEOLOGY_COLAB_GPU"])
            client = common.state.client
            assignment = client._get_assignment(nonce, variant, accelerator, shape)
            if isinstance(assignment, Assignment):
                client.unassign(assignment.endpoint)
            sys.exit(0)
        original_assign = Client.assign
        def assign_owned(client, _notebook, *args, **kwargs):
            return original_assign(client, nonce, *args, **kwargs)
        Client.assign = assign_owned
    runpy.run_path(sys.argv[0], run_name="__main__")
except ColabRequestError as error:
    print(f"Colab HTTP {get_status_code(error)}", file=sys.stderr)
    sys.exit(1)
"""


class ColabError(RuntimeError):
    pass


def colab(*args, timeout=35, code=None, allocation=None):
    allowed = {
        "HOME", "PATH", "LANG", "LC_ALL", "TMPDIR", "TZ",
        "SSL_CERT_FILE", "SSL_CERT_DIR",
        "DBUS_SESSION_BUS_ADDRESS", "XDG_RUNTIME_DIR", "XDG_CONFIG_HOME",
        "XDG_DATA_HOME", "USER", "LOGNAME", "DISPLAY",
    }
    env = {key: value for key, value in os.environ.items() if key in allowed}
    env.update(COLAB_CLI_ASSIGN_RETRIES="2", COLAB_CLI_RETRY_BACKOFF="8",
               COLAB_CLI_REQUEST_TIMEOUT="45" if args[0] == "new" else "30",
               NO_COLOR="1", TERM="dumb", _TYPER_STANDARD_TRACEBACK="1")
    if allocation:
        env["OSTEOLOGY_COLAB_NONCE"], env["OSTEOLOGY_COLAB_GPU"] = allocation
    try:
        result = subprocess.run(
            [LAB, "-B", "-c", CLI_ENTRY, COLAB, "--config", str(WORK / "sessions.json"), *map(str, args)],
            cwd=WORK, env=env, input=code, text=True, capture_output=True, check=False,
            timeout=timeout, start_new_session=True,
        )
    except (subprocess.SubprocessError, OSError) as error:
        raise ColabError(f"Colab {args[0]} failed ({type(error).__name__})") from None
    output = result.stdout + result.stderr
    if result.returncode:
        status = re.search(r"\bHTTP(?: Error)?[ :]+(\d{3})|\b(503)\s+Server Error", output, re.I)
        status_code = (status[1] or status[2]) if status else None
        if "Backend rejected accelerator" in output:
            status_code = "400"
        suffix = f" HTTP {status_code}" if status_code else ""
        raise ColabError(f"Colab {args[0]} exited {result.returncode}{suffix}")
    # Commands are consumed by status parsers. Caller-facing output uses only typed fields.
    return output


@contextmanager
def signals(handler):
    previous = {sig: signal.signal(sig, handler) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        yield
    finally:
        for sig, old in previous.items():
            signal.signal(sig, old)


def interrupt(signum, _frame):
    raise KeyboardInterrupt(f"Received signal {signum}")


def account(*, timeout=35):
    sessions = colab("sessions", timeout=timeout)
    usage = colab("usage", timeout=timeout)
    balance = BALANCE.search(usage)
    if not balance:
        raise ColabError("Colab usage did not include the CU balance")
    return NO_SESSIONS in sessions and ZERO.search(usage) is not None, Decimal(balance[1])


def release(allocation):
    """Shield teardown from interruption and require both server-side idle checks."""
    with signals(signal.SIG_IGN):
        for attempt in range(4):
            try:
                colab("stop", *SESSION, timeout=30)
            except ColabError:
                pass
            try:
                idle, balance = account()
                if idle:
                    return balance
                colab("reconcile-owned-allocation", timeout=30, allocation=allocation)
            except ColabError:
                pass
            if attempt < 3:
                time.sleep(5)
    raise ColabError("Could not verify zero Colab sessions and assignments after four attempts")


def save_state(state):
    path = WORK / "budget.json"
    partial = path.with_suffix(".tmp")
    with partial.open("w", encoding="utf-8") as stream:
        json.dump(state, stream)
        stream.flush()
        os.fsync(stream.fileno())
    partial.replace(path)


def finish_allocation(state):
    with signals(signal.SIG_IGN):
        active = state["active"]
        balance = release(tuple(active["allocation"]))
        spent = max(Decimal("0"), Decimal(active["balance"]) - balance)
        total = Decimal(state["spent"]) + spent
        state.update(spent=str(total), active=None)
        save_state(state)
    print(f"Colab teardown verified. Run used {spent:.2f} CU. Study total {total:.2f} CU.", flush=True)
    if total > CAP:
        raise ColabError("Observed study balance consumption exceeded 3.0 CU")


def bounded(deadline, seconds):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("Colab extraction reached the budget deadline")
    return min(seconds, remaining)


def retry(operation, deadline):
    for attempt in range(3):
        try:
            return operation()
        except (ColabError, BadZipFile, OSError, ValueError, KeyError):
            if attempt == 2:
                raise
            time.sleep(bounded(deadline, 3 * (attempt + 1)))


def allocate_and_extract(gpu, state, balance, input_path, partial, rows, digest, *, allow_fallback=False):
    available = min(balance, CAP - Decimal(state["spent"]))
    if available <= Decimal(".25"):
        raise ColabError("Insufficient CU remaining for a safe extraction allocation")
    allocation = (str(uuid4()), gpu)
    start = time.monotonic()
    allocated = False
    # Persist ownership before requesting the GPU so a later invocation can reconcile it.
    state["active"] = {"allocation": allocation, "balance": str(balance)}
    save_state(state)
    try:
        interrupted = []
        with signals(lambda sig, frame: interrupted.append(sig)):
            try:
                colab("new", "--gpu", gpu, *SESSION, timeout=120, allocation=allocation)
                allocated = True
            finally:
                if interrupted:
                    interrupt(interrupted[0], None)
        rate = RATE.search(colab("usage", timeout=30))
        if not rate or Decimal(rate[1]) <= 0:
            raise ColabError("Missing a positive quoted Colab CU rate")
        # Round the CLI's two-decimal quote upward and retain headroom for cleanup.
        hourly_upper = Decimal(rate[1]) + Decimal(".005")
        deadline = start + float(3600 * available / hourly_upper) - STOP_RESERVE_SECONDS
        transfer(input_path, partial, rows, digest, gpu, deadline)
    except ColabError as error:
        if (not allocated and allow_fallback
                and re.search(r"HTTP (400|50[234])$|\(TimeoutExpired\)$", str(error))):
            return False
        raise
    finally:
        finish_allocation(state)
    return True


def transfer(input_path, partial, rows, digest, gpu, deadline):
    paths = {
        "gemma_input.jsonl": input_path,
        "gemma_probe.py": ROOT / "src/osteology/gemma_probe.py",
        "colab_extract_gemma.py": ROOT / "scripts/colab_extract_gemma.py",
    }
    for name, path in paths.items():
        retry(lambda: colab("upload", path, f"/content/{name}", *SESSION,
                           timeout=bounded(deadline, 50)), deadline)
    bootstrap = """
import os
import subprocess
import sys

subprocess.run([sys.executable, "-m", "pip", "install", "--quiet",
                "--disable-pip-version-check", "transformers==5.12.0"], check=True)
os.execv(sys.executable, [sys.executable, "-B", "-u", *sys.argv[1:]])
"""
    launch = f"""
import os
from pathlib import Path
import subprocess
import sys

root = Path("/content")
pid = root / "osteology.pid"
if not pid.exists():
    allowed = {{"HOME", "PATH", "LANG", "LC_ALL", "LD_LIBRARY_PATH", "TMPDIR", "SSL_CERT_FILE"}}
    env = {{key: value for key, value in os.environ.items() if key in allowed}}
    env.update(HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_HUB_DISABLE_PROGRESS_BARS="1",
               PIP_CONFIG_FILE=os.devnull, TOKENIZERS_PARALLELISM="false")
    args = [sys.executable, "-B", "-u", "-c", {bootstrap!r},
            str(root / "colab_extract_gemma.py"), "--input", str(root / "gemma_input.jsonl"),
            "--output", str(root / "osteology.npz"), "--gpu", {gpu!r}]
    with (root / "osteology.log").open("wb") as log:
        child = subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=log,
                                 stderr=subprocess.STDOUT, env=env, start_new_session=True)
    pid.write_text(str(child.pid))
print("OSTEOLOGY launched")
"""
    poll = """
from pathlib import Path
root = Path("/content")
if (root / "osteology.npz").is_file():
    print("OSTEOLOGY complete")
else:
    try:
        pid = (root / "osteology.pid").read_text()
        proc = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
        print("OSTEOLOGY failed" if proc in ("Z", "X") else "OSTEOLOGY running")
    except FileNotFoundError:
        print("OSTEOLOGY failed")
"""

    def execute(code):
        return colab("exec", *SESSION, "--timeout", "30", code=code, timeout=bounded(deadline, 45))

    retry(lambda: execute(launch), deadline)
    while True:
        status = retry(lambda: execute(poll), deadline)
        if re.search(r"^OSTEOLOGY complete\s*$", status, re.M):
            break
        if not re.search(r"^OSTEOLOGY running\s*$", status, re.M):
            raise ColabError("Gemma worker exited or failed to report progress")
        time.sleep(bounded(deadline, 12))

    def download():
        partial.unlink(missing_ok=True)
        colab("download", "/content/osteology.npz", partial, *SESSION, timeout=bounded(deadline, 240))
        validate_archive(partial, rows, digest, gpu)

    retry(download, deadline)


def run(input_path, output, gpus=("A100", "L4")):
    rows, digest = read_input(input_path)
    WORK.mkdir(exist_ok=True, mode=0o700)
    output.parent.mkdir(parents=True, exist_ok=True)
    with (WORK / "runner.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ledger = WORK / "budget.json"
        state = json.loads(ledger.read_text()) if ledger.exists() else {"spent": "0", "active": None}
        if state["active"]:
            finish_allocation(state)
        if output.exists():
            validate_archive(output, rows, digest)
            print("Reusing the verified extraction archive.", flush=True)
            return
        idle, balance = account()
        if not idle:
            raise ColabError("A clean Colab account is required before creating the study assignment")
        partial = output.with_name(output.name + ".download")
        try:
            for idx, gpu in enumerate(gpus):
                has_next = idx < len(gpus) - 1
                if allocate_and_extract(gpu, state, balance, input_path, partial, rows, digest,
                                        allow_fallback=has_next):
                    break
                next_gpu = gpus[idx + 1]
                print(f"{gpu} unavailable. Trying {next_gpu}.", flush=True)
                idle, balance = account()
                if not idle:
                    raise ColabError(f"{gpu} teardown could not be confirmed before {next_gpu} allocation")
            partial.replace(output)
        finally:
            partial.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Combined English and Chinese sample JSONL")
    parser.add_argument("--output", type=Path, required=True, help="Destination for the verified NPZ")
    parser.add_argument("--gpus", nargs="+", default=["A100", "L4"],
                        choices=("A100", "L4", "G4", "H100"),
                        help="Ordered BF16 GPU fallback sequence")
    args = parser.parse_args()
    if args.input.resolve() == args.output.resolve():
        parser.error("Input and output must be different paths")
    try:
        with signals(interrupt):
            run(args.input.resolve(), args.output.resolve(), gpus=tuple(args.gpus))
    except KeyboardInterrupt:
        parser.exit(130, "Extraction interrupted.\n")
    except ColabError as error:
        parser.exit(1, f"{error}\n")
    except (OSError, ValueError, KeyError, BadZipFile, TypeError) as error:
        parser.exit(1, f"Extraction failed ({type(error).__name__}).\n")


if __name__ == "__main__":
    main()
