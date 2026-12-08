#!/usr/bin/env python3
"""One command, from a fresh copy to a verified result.

    python3 run.py               install what is missing, test, demo, evaluate, gate, package
    python3 run.py --quick       dependencies + tests + demo only (~1 min)
    python3 run.py --full        also rebuild the CPU training fixture and evaluate it (~10 min)
    python3 run.py --no-install  never touch pip; fail loudly if a dependency is missing
    python3 run.py --venv        run inside ./.venv (created on first use)

Exit code 0 means every step that ran succeeded. Per-step output goes to logs/<step>.log.
Python twin of run.sh: AI Studio's hub rejects `.sh`, and this file carries the whole logic.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LOG_DIR = ROOT / "logs"

BOLD, DIM, RED, GREEN, RESET = "", "", "", "", ""
if sys.stdout.isatty() and not os.environ.get("NO_COLOR"):
    BOLD, DIM, RED, GREEN, RESET = "\033[1m", "\033[2m", "\033[31m", "\033[32m", "\033[0m"

NEED = {"torch": "torch", "numpy": "numpy", "sympy": "sympy", "yaml": "pyyaml"}


class Result:
    def __init__(self, rows: list[tuple[str, str, str]], total: int) -> None:
        self.rows = rows
        self.total = total

    def print(self) -> None:
        print(f"\n{BOLD}Summary{RESET}")
        for label, state, dur in self.rows:
            print(f"  {label:<32} {state:<8} {dur}")


def run_step(py: str, label: str, argv: list[str], index: int, total: int,
             rows: list[tuple[str, str, str]]) -> tuple[bool, str]:
    """Execute one named step, tee-ing it to logs/<label>.log and reporting the duration."""
    slug = label.replace(" ", "-").lower()
    print(f"{BOLD}[{index}/{total}]{RESET} {label}", flush=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOG_DIR / f"{slug}.log"
    started = time.monotonic()
    with log_path.open("w") as log:
        code = subprocess.call(argv, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
    dur = f"{int(time.monotonic() - started)}s"
    if code == 0:
        print(f"      {GREEN}ok{RESET}  {dur}")
        rows.append((label, "ok", dur))
        return True, dur
    print(f"      {RED}FAILED{RESET}  see logs/{slug}.log")
    rows.append((label, "FAILED", dur))
    tail = "".join(log_path.read_text(errors="replace").splitlines(keepends=True)[-40:])
    print(f"\n{DIM}--- logs/{slug}.log (last 40 lines) ---{RESET}", file=sys.stderr)
    print(tail, file=sys.stderr)
    print(f"{DIM}--- full log: {log_path} ---{RESET}", file=sys.stderr)
    return False, dur


def missing_deps() -> list[str]:
    return [pkg for mod, pkg in NEED.items() if importlib.util.find_spec(mod) is None]


def main() -> int:
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--no-install", action="store_true")
    ap.add_argument("--venv", action="store_true")
    ap.add_argument("-h", "--help", action="store_true")
    args = ap.parse_args()

    if args.help:
        print(__doc__.strip())
        return 0
    if args.quick and args.full:
        print("--quick and --full are mutually exclusive", file=sys.stderr)
        return 2

    mode = "full" if args.full else "quick" if args.quick else "default"
    total = {"quick": 3, "full": 10, "default": 6}[mode]

    py = sys.executable
    if args.venv:
        venv_py = ROOT / ".venv" / "bin" / "python"
        if not venv_py.exists():
            print("creating .venv")
            subprocess.check_call([py, "-m", "venv", str(ROOT / ".venv")])
        py = str(venv_py)

    if sys.version_info < (3, 10):
        print(f"this project needs Python >= 3.10, found {sys.version.split()[0]}", file=sys.stderr)
        return 2

    print(f"{BOLD}Wuding-SMC{RESET}  {sys.version.split()[0]}   mode={mode}  "
          f"install={'no' if args.no_install else 'yes'}  venv={'yes' if args.venv else 'no'}\n")

    rows: list[tuple[str, str, str]] = []
    missing = missing_deps()

    # 1. dependencies -------------------------------------------------------
    print(f"{BOLD}[1/{total}]{RESET} dependencies", flush=True)
    if not missing:
        print(f"      {GREEN}ok{RESET}  nothing missing")
        rows.append(("dependencies", "ok", "-"))
    elif args.no_install:
        print(f"      {RED}FAILED{RESET}  missing: {' '.join(missing)}")
        rows.append(("dependencies", "FAILED", "-"))
        print(f"\nDrop --no-install, or run: {py} -m pip install -r requirements.txt",
              file=sys.stderr)
        Result(rows, total).print()
        return 1
    else:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        started = time.monotonic()
        code = subprocess.call([py, "-m", "pip", "install", "-q", *missing],
                               cwd=ROOT, stdout=(LOG_DIR / "deps.log").open("w"),
                               stderr=subprocess.STDOUT)
        if code == 0:
            dur = f"{int(time.monotonic() - started)}s"
            print(f"      {GREEN}ok{RESET}  installed {' '.join(missing)}  {dur}")
            rows.append(("dependencies", "ok", dur))
        else:
            print(f"      {RED}FAILED{RESET}  pip install failed (logs/deps.log)")
            rows.append(("dependencies", "FAILED", "-"))
            print("".join((LOG_DIR / "deps.log").read_text(errors='replace').splitlines(True)[-40:]),
                  file=sys.stderr)
            Result(rows, total).print()
            return 1

    # 2, 3. always ----------------------------------------------------------
    steps = [("test suite", [py, "-m", "pytest", "tests", "-q"]),
             ("smoke demo", [py, "scripts/smoke_demo.py", "--particles", "4"])]

    if mode != "quick":
        steps += [("phase 1 grid", [py, "scripts/run_phase1.py", "--items", "24", "--seeds", "1",
                                    "--particles", "8"]),
                  ("go/no-go gates", [py, "scripts/run_gates.py"])]
        if os.environ.get("CI"):
            print(f"      {DIM}--{RESET} package: skipped under CI", end="\n")
        else:
            steps.append(("package", [sys.executable, "scripts/package.py"]))

    if mode == "full":
        steps += [
            ("tiny tokenizer fixture",
             [py, "scripts/make_tiny_hf_fixture.py", "--out", "checkpoints/tiny_tok"]),
            ("train 1M Qwen2 (CPU)",
             [py, "training/train_hf_qlora.py", "--from-scratch", "qwen2",
              "--model", "checkpoints/tiny_tok", "--data", "data/cot_train.jsonl",
              "--out", "checkpoints/tiny_hf_cpu", "--tiny-hidden", "128", "--tiny-layers", "4",
              "--steps", "1600", "--batch-size", "24", "--lr", "0.003", "--max-len", "192",
              "--seed", "11", "--verify-save"]),
            ("evaluate trained checkpoint",
             [py, "scripts/run_phase1.py", "--backend", "hf", "--model-id", "checkpoints/tiny_hf_cpu",
              "--dataset", "jsonl", "--data-path", "data/cot_eval.jsonl", "--items", "24",
              "--seeds", "1", "--particles", "8", "--max-new-tokens", "48",
              "--out", "results/phase1_hf.md", "--json", "results/phase1_hf.json"]),
            ("export safetensors/gguf/wsmc",
             [py, "scripts/export_model.py", "--model", "checkpoints/tiny_hf_cpu",
              "--out", "dist", "--format", "all"]),
        ]

    for i, (label, argv) in enumerate(steps, start=2):
        ok, _ = run_step(py, label, argv, i, total, rows)
        if not ok:
            Result(rows, total).print()
            return 1

    Result(rows, total).print()
    print(f"\n{BOLD}What to read{RESET}")
    print("  results/phase1_report.md   the grid, config hashes in the header")
    print("  results/gates.md           §12.5 verdicts")
    if mode == "full":
        print("  results/phase1_hf.md       the 1M backbone, scored")
        print("  dist/                      exported model files")
    print("  logs/                      one log per step")
    print(f"\n{BOLD}Next{RESET}  python3 run.py --full    rebuild the CPU training run, then score it")
    print("       docs/TRAINING.md     the path to your own GPU run")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
