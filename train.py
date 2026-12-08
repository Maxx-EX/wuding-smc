#!/usr/bin/env python3
"""One command on a GPU box: preflight -> train -> evaluate -> export.

    python3 train.py medium                      # 7B 4-bit on 24 GB, the default plan
    python3 train.py small --data data/my.jsonl  # 1.5B, your own corpus
    python3 train.py medium --steps 1200         # override any preset value
    python3 train.py medium --resume             # continue from the newest stepN/
    python3 train.py --list                      # show the presets and what they assume

Anything after the preset name is passed through to training/train_hf_qlora.py verbatim, so the
preset is a starting point, never a cage. This is the Python twin of train.sh, kept in sync, because
AI Studio's model hub refuses to host `.sh` files but happily hosts `.py`.

Exit code 0 means every stage that ran succeeded. Each stage writes logs/<stage>.log.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PRESET_DIR = ROOT / "configs" / "presets"
LOG_DIR = ROOT / "logs"


BOLD, DIM, RED, GREEN, RESET = "", "", "", "", ""
if sys.stdout.isatty() and not os.environ.get("NO_COLOR"):
    BOLD, DIM, RED, GREEN, RESET = "\033[1m", "\033[2m", "\033[31m", "\033[32m", "\033[0m"


def say(msg: str) -> None:
    print(f"{BOLD}==>{RESET} {msg}", flush=True)


def die(msg: str, code: int = 1) -> None:
    print(f"{RED}FAILED{RESET} {msg}", file=sys.stderr, flush=True)
    raise SystemExit(code)


def preset_value(name: str, key: str) -> str:
    """Read a scalar out of a preset yaml without importing yaml (works before deps exist)."""
    path = PRESET_DIR / f"{name}.yaml"
    for line in path.read_text().splitlines():
        if line.startswith(f"{key}:"):
            raw = line.split(":", 1)[1].strip()
            return raw.split("#", 1)[0].strip().strip("'\"")
    return ""


def list_presets() -> None:
    print(f"{BOLD}Presets{RESET} (configs/presets/*.yaml)")
    for path in sorted(PRESET_DIR.glob("*.yaml")):
        first = path.read_text().splitlines()[0]
        print(f"  {path.stem:<8} {first.lstrip('# ')}")


def run_stage(argv: list[str], log_name: str, echo: bool = True, tail: int = 0) -> int:
    """Run a child, mirroring its output to the terminal and to logs/<log_name>.log."""
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOG_DIR / f"{log_name}.log"
    lines: list[str] = []
    with log_path.open("w") as log:
        proc = subprocess.Popen(argv, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, bufsize=1)
        assert proc.stdout is not None
        for line in proc.stdout:
            log.write(line)
            lines.append(line)
            if echo:
                sys.stdout.write(line)
                sys.stdout.flush()
        code = proc.wait()
    if not echo:
        sys.stdout.write("".join(lines[-tail:]))
    return code


def machine_report() -> None:
    say("machine")
    print(f"  python {sys.version.split()[0]}")
    try:
        import torch

        print(f"  torch {torch.__version__}  cuda={torch.cuda.is_available()}")
        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info()
            cc = ".".join(map(str, torch.cuda.get_device_capability()))
            print(f"  gpu  {torch.cuda.get_device_name(0)}  cc={cc}"
                  f"  vram {total / 2**30:.1f} GB (free {free / 2**30:.1f})")
            print(f"  bf16={torch.cuda.is_bf16_supported()}")
    except Exception as exc:
        print(f"  torch missing or broken: {type(exc).__name__}: {exc}")


def preflight(preset: str, data: Path) -> None:
    say(f"preflight: {data}")
    model = preset_value(preset, "model")
    max_len = preset_value(preset, "max-len") or "512"
    code = run_stage([sys.executable, "scripts/check_training_data.py", "--data", str(data),
                      "--model", model, "--max-len", max_len], "preflight", echo=True)
    text = (LOG_DIR / "preflight.log").read_text()
    if code != 0 or re.search(r"FAIL", text):
        die("preflight flagged the corpus (see logs/preflight.log)")
    if re.search(r"truncat\w*\s*[:=]?\s*100", text, re.I):
        die("preflight: 100% of rows truncate — lower --max-len loss or trim the corpus")


def newest_step(out: Path) -> Path | None:
    steps = [p for p in out.glob("step*") if re.fullmatch(r"step\d+", p.name)]
    if not steps:
        return None
    return sorted(steps, key=lambda p: int(p.name[4:]))[-1]


def split_consumed(passthru: list[str]) -> tuple[Path | None, Path | None, list[str]]:
    """Strip the flags this script consumes *and their values*, so the trainer never sees them."""
    data = out = None
    rest: list[str] = []
    i = 0
    while i < len(passthru):
        token = passthru[i]
        if token in ("--data", "--out") and i + 1 < len(passthru):
            if token == "--data":
                data = Path(passthru[i + 1])
            else:
                out = Path(passthru[i + 1])
            i += 2
            continue
        rest.append(token)
        i += 1
    return data, out, rest


def main() -> int:
    if len(sys.argv) == 1 or sys.argv[1] in ("-h", "--help"):
        print(__doc__.strip())
        return 0
    if sys.argv[1] == "--list":
        list_presets()
        return 0

    preset = sys.argv[1]
    passthru = sys.argv[2:]
    if not preset.startswith("-") and not (PRESET_DIR / f"{preset}.yaml").exists():
        die(f"no preset {preset} (try --list)", 2)
    if preset.startswith("-"):
        die("usage: python3 train.py <preset> [flags...]   (--list to see presets)", 2)

    data_cli, out_cli, passthru = split_consumed(passthru)
    data = data_cli or Path("data/cot_train.jsonl")
    out = out_cli or Path(f"checkpoints/{preset}_cot")
    resume = "--resume" in passthru
    passthru = [t for t in passthru if t != "--resume"]

    if not data.exists():
        die(f"data file not found: {data}")

    machine_report()
    preflight(preset, data)

    train_args = ["--preset", preset, "--data", str(data), "--out", str(out), *passthru]
    if resume:
        last = newest_step(out)
        if last is None:
            die(f"--resume: no stepN/ under {out}")
        train_args += ["--resume-from", str(last)]
        say(f"resuming from {last}")

    say(f"train -> {out}")
    say("command: python3 training/train_hf_qlora.py " + " ".join(train_args))
    code = run_stage([sys.executable, "training/train_hf_qlora.py", *train_args], "train")

    if code != 0:
        log = (LOG_DIR / "train.log").read_text()
        if "out of memory" not in log.lower():
            print("".join(log.splitlines(keepends=True)[-25:]), file=sys.stderr)
            die("training failed (logs/train.log)")
        bs = int(float(preset_value(preset, "batch-size") or 1))
        ga = int(float(preset_value(preset, "grad-accum") or 1))
        if bs <= 1:
            say("OOM at batch 1 -> add --max-len 384 (or 256), or use a smaller preset")
            die("training failed")
        new_bs, new_ga = bs // 2, ga * 2
        say(f"OOM at batch {bs} -> retrying at batch {new_bs} / grad-accum {new_ga} (same effective batch)")
        code = run_stage([sys.executable, "training/train_hf_qlora.py", *train_args,
                          "--batch-size", str(new_bs), "--grad-accum", str(new_ga)], "train")
        if code != 0:
            print("".join((LOG_DIR / "train.log").read_text().splitlines(keepends=True)[-25:]),
                  file=sys.stderr)
            die("training failed even after halving the batch (logs/train.log)")

    say("saved-checkpoint self-check")
    report_path = out / "train_report.json"
    if not report_path.exists():
        die(f"missing {report_path} — the trainer did not finish cleanly")
    r = json.loads(report_path.read_text())
    print(f"  params {r['parameters']:,}  steps {r['steps']} x batch {r['batch_size']} "
          f"(accum {r['grad_accum']})  mode {r['mode']}")
    print(f"  loss {r['first_loss']:.4f} -> {r['last_loss']:.4f}   final probe {r['final_probe']:.4f}")
    print(f"  prompt fingerprint {r['prompt_fingerprint']}")
    if not (out / "prompt_format.json").exists():
        die("missing prompt_format.json — evaluation would refuse this checkpoint; do not proceed")

    eval_data = Path(str(data).replace("_train.jsonl", "_eval.jsonl"))
    if eval_data.exists() and eval_data != data:
        say(f"evaluate on {eval_data}")
        run_stage([sys.executable, "scripts/run_phase1.py", "--backend", "hf",
                   "--model-id", str(out), "--dataset", "jsonl", "--data-path", str(eval_data),
                   "--items", "20", "--seeds", "1", "--particles", "8",
                   "--max-new-tokens", "512"], "eval", echo=False, tail=20)
        print(f"  {DIM}full log: logs/eval.log{RESET}")
    else:
        say(f"evaluate: skipped (no {eval_data})")

    say("export safetensors + gguf + .wsmc")
    run_stage([sys.executable, "scripts/export_model.py", "--model", str(out),
               "--out", str(out / "export"), "--format", "all"], "export", echo=False, tail=6)

    print(f"\n{GREEN}Done.{RESET} checkpoint: {out}   export: {out}/export")
    print("Read results/phase1_report.md for the grid; logs/ has one file per step.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
