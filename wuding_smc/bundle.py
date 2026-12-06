"""`.wsmc` — a single-file model bundle for this framework.

Why a custom container when `.safetensors` and HF directories exist: a checkpoint is only half
of a decoder's contract. The other half is the prompt format, and the failure it prevents
(training on one prompt, evaluating on another) is silent. `.wsmc` puts weights, tokenizer,
config and the recorded prompt fingerprint in one hash-verified file, so a model that moves
between machines either arrives intact and self-describing, or refuses to load.

Layout (zip container, no compression on weights):

    manifest.json          format/version, sha256 + size of every member, prompt fingerprint
    model.safetensors      merged weights (no adapter needed at load time)
    config.json            model config
    generation_config.json optional
    tokenizer.json         tokenizer
    tokenizer_config.json
    chat_template.jinja    optional
    prompt_format.json     the recorded prompt contract
    train_report.json      optional provenance

This is deliberately *not* a new weight format: the tensors stay safetensors, so `safetensors`
tooling still reads them once extracted, and a bundle can always be unpacked by hand.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
import zipfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

__all__ = ["BundleError", "BundleManifest", "save_bundle", "verify_bundle", "extract_bundle", "BUNDLE_SUFFIX"]

BUNDLE_SUFFIX = ".wsmc"
FORMAT_NAME = "wuding-smc-bundle"
FORMAT_VERSION = 1

# Members copied verbatim when present. `model.safetensors.index.json` is intentionally absent:
# a bundle holds one merged weight file, never a shard index that can point outside the archive.
MEMBERS = (
    "model.safetensors",
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "prompt_format.json",
    "train_report.json",
)
REQUIRED = ("model.safetensors", "config.json", "tokenizer.json", "prompt_format.json")


class BundleError(RuntimeError):
    """Raised when a bundle is malformed, incomplete, or fails its hash check."""


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class BundleManifest:
    version: int
    created: str
    members: dict[str, dict] = field(default_factory=dict)
    prompt_fingerprint: str | None = None
    model_type: str | None = None
    parameters: int | None = None
    notes: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "format": FORMAT_NAME,
            "version": self.version,
            "created": self.created,
            "prompt_fingerprint": self.prompt_fingerprint,
            "model_type": self.model_type,
            "parameters": self.parameters,
            "members": self.members,
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "BundleManifest":
        if data.get("format") != FORMAT_NAME:
            raise BundleError(f"not a {FORMAT_NAME}: format={data.get('format')!r}")
        if int(data.get("version", 0)) > FORMAT_VERSION:
            raise BundleError(
                f"bundle version {data.get('version')} is newer than this loader ({FORMAT_VERSION})"
            )
        return cls(
            version=int(data["version"]),
            created=str(data.get("created", "")),
            members=dict(data.get("members", {})),
            prompt_fingerprint=data.get("prompt_fingerprint"),
            model_type=data.get("model_type"),
            parameters=data.get("parameters"),
            notes=dict(data.get("notes", {})),
        )


def save_bundle(
    source: str | Path,
    path: str | Path,
    *,
    members: Iterable[str] = MEMBERS,
    notes: dict | None = None,
) -> Path:
    """Pack a model directory (HF layout) into one `.wsmc` file."""
    source = Path(source)
    path = Path(path)
    if path.suffix != BUNDLE_SUFFIX:
        path = path.with_suffix(BUNDLE_SUFFIX)

    missing = [m for m in REQUIRED if not (source / m).exists()]
    if missing:
        raise BundleError(
            f"{source} is missing {missing}. A bundle requires merged weights plus the recorded "
            "prompt format; run training with merge enabled (default) before exporting."
        )

    entries: dict[str, dict] = {}
    for name in members:
        f = source / name
        if f.exists():
            entries[name] = {"sha256": _sha256(f), "bytes": f.stat().st_size}

    fmt = json.loads((source / "prompt_format.json").read_text(encoding="utf-8"))
    cfg_path = source / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

    manifest = BundleManifest(
        version=FORMAT_VERSION,
        created=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        members=entries,
        prompt_fingerprint=fmt.get("fingerprint"),
        model_type=cfg.get("model_type"),
        parameters=cfg.get("_parameters"),
        notes=dict(notes or {}),
    )

    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as zf:
        zf.writestr("manifest.json", json.dumps(manifest.to_dict(), indent=2))
        for name in entries:
            zf.write(source / name, arcname=name)
    return path


def verify_bundle(path: str | Path, *, strict_members: bool = True) -> BundleManifest:
    """Check the container and every member hash without extracting weights to disk."""
    path = Path(path)
    if not path.exists():
        raise BundleError(f"bundle not found: {path}")
    try:
        with zipfile.ZipFile(path) as zf:
            if "manifest.json" not in zf.namelist():
                raise BundleError("bundle has no manifest.json")
            manifest = BundleManifest.from_dict(json.loads(zf.read("manifest.json")))
            names = set(zf.namelist())
            for name, meta in manifest.members.items():
                if name not in names:
                    raise BundleError(f"manifest lists {name} but the archive does not contain it")
                digest = hashlib.sha256(zf.read(name)).hexdigest()
                if digest != meta.get("sha256"):
                    raise BundleError(f"hash mismatch for {name}: {digest} != {meta.get('sha256')}")
                if "bytes" in meta and len(zf.read(name)) != meta["bytes"]:
                    raise BundleError(f"size mismatch for {name}")
            if strict_members:
                unknown = names - set(manifest.members) - {"manifest.json"}
                if unknown:
                    raise BundleError(f"archive contains members absent from the manifest: {sorted(unknown)}")
    except zipfile.BadZipFile as exc:
        raise BundleError(f"{path} is not a valid {BUNDLE_SUFFIX} archive") from exc
    return manifest


def extract_bundle(path: str | Path, dest: str | Path | None = None, *, verify: bool = True) -> Path:
    """Unpack to a directory and return it. Verification happens before weights are written."""
    path = Path(path)
    manifest = verify_bundle(path) if verify else None
    target = Path(dest) if dest is not None else Path(tempfile.mkdtemp(prefix="wsmc-"))
    target.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path) as zf:
        for name in (manifest.members if manifest else zf.namelist()):
            if name == "manifest.json":
                continue
            zf.extract(name, target)
    return target


def describe(path: str | Path) -> str:
    """One-line summary for logs and CLIs."""
    manifest = verify_bundle(path)
    size = Path(path).stat().st_size / 1e6
    return (
        f"{Path(path).name}: {manifest.model_type} · {len(manifest.members)} members · "
        f"{size:.1f} MB · prompt {manifest.prompt_fingerprint}"
    )


def cleanup(directory: str | Path) -> None:
    shutil.rmtree(directory, ignore_errors=True)