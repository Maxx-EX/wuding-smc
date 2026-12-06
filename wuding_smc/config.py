"""Configuration loading, validation and the reproducibility registry (SPEC §9.5).

Every quantity the specification fixes by configuration lives in a versioned file; every
results table cites the revision hash of the files it used. `ConfigRegistry` is the only
supported way to read them, so a table can never be produced without a hash.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import yaml

from .utils import short_sha

CONFIG_FILES = (
    "verifier.yaml",
    "mmlu_stem.yaml",
    "distortion_probe.jsonl",
    "decoding.yaml",
    "seeds.yaml",
)

PACKAGE_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_DIR = PACKAGE_ROOT / "configs"


@dataclass(frozen=True)
class StreamingSpec:
    enabled: bool = True
    policy: str = "free"          # free | rollback_notice | output_lock
    log_divergence: bool = True


@dataclass(frozen=True)
class PotentialSpec:
    kind: str = "identity"
    beta: float = 1.0
    delta_clip: float | None = 2.0
    signal_source_declared: bool = False


@dataclass(frozen=True)
class DiversitySpec:
    post_hoc_filter: bool = False
    metric: str = "ngram"
    ngram_n: int = 3
    similarity_threshold: float = 0.9


@dataclass(frozen=True)
class RouterSpec:
    mode: str = "max_weight"
    top_k: int = 8


@dataclass(frozen=True)
class KVCacheSpec:
    mode: str = "full_copy"
    model_params_min: float = 7e9
    context_len_min: int = 2048
    n_particles_min: int = 32


@dataclass(frozen=True)
class DecodeSpec:
    """Parsed, validated view of configs/decoding.yaml.

    `phase` gates mechanism availability: the twisted potential may only be constructed
    when phase == '2b', which is what keeps Phase 2a results from being mislabeled (§1, §8.2).
    """

    phase: str = "1"
    max_new_tokens: int = 512
    temperature: float = 1.0
    top_k: int | None = None
    top_p: float = 1.0
    stop_on_eos: bool = True
    n_particles: int = 8
    ess_tau: float = 0.5
    resample_method: str = "systematic"
    resample_enabled_at_n1: bool = False
    forward_dtype: str = "fp16"
    weight_dtype: str = "fp32"
    weight_mode: str = "likelihood"   # likelihood: increment = log p (SPEC §2.1 literal)
                                      # ratio:      increment = log p - log q (target/proposal)
    proposal: str = "model"           # model: q = the (tempered/truncated) model
                                      # uniform_support: q = uniform over the retained support
    potential: PotentialSpec = field(default_factory=PotentialSpec)
    streaming: StreamingSpec = field(default_factory=StreamingSpec)
    diversity: DiversitySpec = field(default_factory=DiversitySpec)
    router: RouterSpec = field(default_factory=RouterSpec)
    kv: KVCacheSpec = field(default_factory=KVCacheSpec)
    ablation_n: tuple[int, ...] = (1, 4, 8, 16)

    # -- construction -----------------------------------------------------------------
    @classmethod
    def from_dict(cls, cfg: dict[str, Any]) -> "DecodeSpec":
        gen = cfg.get("generation", {}) or {}
        res = cfg.get("resampling", {}) or {}
        par = cfg.get("particles", {}) or {}
        prec = cfg.get("precision", {}) or {}
        wcfg = cfg.get("weights", {}) or {}
        pot = cfg.get("potential", {}) or {}
        stream = cfg.get("streaming", {}) or {}
        div = cfg.get("diversity", {}) or {}
        router = cfg.get("router", {}) or {}
        kv = cfg.get("kv_cache", {}) or {}
        trig = kv.get("lazy_copy_triggers", {}) or {}

        spec = cls(
            phase=str(cfg.get("phase", "1")),
            max_new_tokens=int(gen.get("max_new_tokens", 512)),
            temperature=float(gen.get("temperature", 1.0)),
            top_k=(None if gen.get("top_k") in (None, "null") else int(gen["top_k"])),
            top_p=float(gen.get("top_p", 1.0)),
            stop_on_eos=bool(gen.get("stop_on_eos", True)),
            n_particles=int(par.get("n", 8)),
            ess_tau=float(res.get("ess_threshold_tau", 0.5)),
            resample_method=str(res.get("method", "systematic")),
            resample_enabled_at_n1=bool(res.get("enabled_when_n_equals_1", False)),
            forward_dtype=str(prec.get("forward", "fp16")),
            weight_dtype=str(prec.get("weight_accumulation", "fp32")),
            weight_mode=str(wcfg.get("mode", "likelihood")),
            proposal=str(wcfg.get("proposal", "model")),
            potential=PotentialSpec(
                kind=str(pot.get("kind", "identity")),
                beta=float(pot.get("beta", 1.0)),
                delta_clip=(None if pot.get("delta_clip") in (None, "null") else float(pot["delta_clip"])),
                signal_source_declared=bool(pot.get("signal_source_declared", False)),
            ),
            streaming=StreamingSpec(
                enabled=bool(stream.get("enabled", True)),
                policy=str(stream.get("policy", "free")),
                log_divergence=bool(stream.get("log_divergence", True)),
            ),
            diversity=DiversitySpec(
                post_hoc_filter=bool(div.get("post_hoc_filter", False)),
                metric=str(div.get("metric", "ngram")),
                ngram_n=int(div.get("ngram_n", 3)),
                similarity_threshold=float(div.get("similarity_threshold", 0.9)),
            ),
            router=RouterSpec(
                mode=str(router.get("mode", "max_weight")),
                top_k=int(router.get("top_k", 8)),
            ),
            kv=KVCacheSpec(
                mode=str(kv.get("mode", "full_copy")),
                model_params_min=float(trig.get("model_params_min", 7e9)),
                context_len_min=int(trig.get("context_len_min", 2048)),
                n_particles_min=int(trig.get("n_particles_min", 32)),
            ),
            ablation_n=tuple(int(x) for x in par.get("ablation_n", [1, 4, 8, 16])),
        )
        spec.validate()
        return spec

    # -- validation -------------------------------------------------------------------
    def validate(self) -> None:
        if self.phase not in {"1", "2a", "2b", "3"}:
            raise ValueError(f"unknown phase {self.phase!r}")
        if self.n_particles < 1:
            raise ValueError("n_particles must be >= 1")
        if not (0.0 < self.ess_tau <= 1.0):
            raise ValueError("ess_threshold_tau must be in (0, 1]")
        if self.resample_method not in {"systematic", "multinomial"}:
            raise ValueError("resample_method must be 'systematic' or 'multinomial'")
        if self.weight_dtype != "fp32":
            raise ValueError("weight_accumulation must be fp32 (§2.4, non-negotiable)")
        if self.temperature <= 0:
            raise ValueError("temperature must be > 0")
        if self.weight_mode not in {"likelihood", "ratio"}:
            raise ValueError("weights.mode must be 'likelihood' or 'ratio'")
        if self.proposal not in {"model", "uniform_support"}:
            raise ValueError("weights.proposal must be 'model' or 'uniform_support'")
        if self.phase in {"1", "2a"} and self.potential.kind != "identity":
            raise ValueError(
                "twisted potential is only permitted in Phase 2b (§8.2); "
                f"phase={self.phase} with potential.kind={self.potential.kind}"
            )
        if self.potential.kind != "identity" and not self.potential.signal_source_declared:
            raise ValueError("psi != 1 requires potential.signal_source_declared = true (§8.3)")
        if self.streaming.policy not in {"free", "rollback_notice", "output_lock"}:
            raise ValueError(f"unknown streaming policy {self.streaming.policy!r}")
        if self.router.mode not in {"max_weight", "prob_weighted_sample", "top_k", "weighted_fusion"}:
            raise ValueError(f"unknown router mode {self.router.mode!r}")
        if self.diversity.metric not in {"ngram", "hidden_cosine"}:
            raise ValueError(f"unknown diversity metric {self.diversity.metric!r}")

    # -- derived ----------------------------------------------------------------------
    @property
    def resampling_active(self) -> bool:
        """§2.5 / §5.2: resampling is unconditionally disabled at N = 1."""
        return self.n_particles > 1 or self.resample_enabled_at_n1

    def lazy_copy_triggered(self, model_params: float, context_len: int) -> bool:
        """§6.2: lazy copy only above a quantified threshold, never by default."""
        return (
            model_params >= self.kv.model_params_min
            or context_len >= self.kv.context_len_min
            or self.n_particles >= self.kv.n_particles_min
        )

    def kv_bytes_per_sequence(self, n_layers: int, n_kv_heads: int, head_dim: int,
                              seq_len: int, bytes_per_elem: int = 2) -> int:
        """§6.1: 2 * L * H_kv * d_head * S * bytes_per_elem."""
        return 2 * n_layers * n_kv_heads * head_dim * seq_len * bytes_per_elem

    def to_dict(self) -> dict[str, Any]:
        return {
            "phase": self.phase,
            "generation": {
                "max_new_tokens": self.max_new_tokens,
                "temperature": self.temperature,
                "top_k": self.top_k,
                "top_p": self.top_p,
                "stop_on_eos": self.stop_on_eos,
            },
            "resampling": {
                "method": self.resample_method,
                "ess_threshold_tau": self.ess_tau,
                "enabled_when_n_equals_1": self.resample_enabled_at_n1,
            },
            "particles": {"n": self.n_particles, "ablation_n": list(self.ablation_n)},
            "precision": {"forward": self.forward_dtype, "weight_accumulation": self.weight_dtype},
            "weights": {"mode": self.weight_mode, "proposal": self.proposal},
            "potential": {
                "kind": self.potential.kind,
                "beta": self.potential.beta,
                "delta_clip": self.potential.delta_clip,
                "signal_source_declared": self.potential.signal_source_declared,
            },
            "router": {"mode": self.router.mode, "top_k": self.router.top_k},
            "streaming": {"policy": self.streaming.policy, "enabled": self.streaming.enabled},
            "diversity": {
                "post_hoc_filter": self.diversity.post_hoc_filter,
                "metric": self.diversity.metric,
            },
        }

    def replace(self, **kwargs: Any) -> "DecodeSpec":
        data = self.to_dict()
        flat = {
            "phase": data["phase"],
            "max_new_tokens": data["generation"]["max_new_tokens"],
            "temperature": data["generation"]["temperature"],
            "top_k": data["generation"]["top_k"],
            "top_p": data["generation"]["top_p"],
            "stop_on_eos": data["generation"]["stop_on_eos"],
            "n_particles": data["particles"]["n"],
            "ess_tau": data["resampling"]["ess_threshold_tau"],
            "resample_method": data["resampling"]["method"],
            "forward_dtype": data["precision"]["forward"],
            "weight_mode": data["weights"]["mode"],
            "proposal": data["weights"]["proposal"],
            "router": RouterSpec(mode=data["router"]["mode"], top_k=data["router"]["top_k"]),
            "streaming": self.streaming,
            "diversity": self.diversity,
            "potential": self.potential,
            "kv": self.kv,
            "ablation_n": self.ablation_n,
        }
        flat.update(kwargs)
        new = DecodeSpec(**flat)
        new.validate()
        return new


@dataclass
class ConfigRegistry:
    """Holds the five versioned config files and their revision hashes."""

    root: Path
    raw: dict[str, Any]

    @classmethod
    def load(cls, config_dir: str | Path | None = None) -> "ConfigRegistry":
        root = Path(config_dir) if config_dir is not None else DEFAULT_CONFIG_DIR
        raw: dict[str, Any] = {}
        missing = [f for f in CONFIG_FILES if not (root / f).exists()]
        if missing:
            raise FileNotFoundError(f"missing config files in {root}: {missing}")
        for name in CONFIG_FILES:
            path = root / name
            if name.endswith(".jsonl"):
                raw[name] = [
                    json.loads(line)
                    for line in path.read_text(encoding="utf-8").splitlines()
                    if line.strip()
                ]
            else:
                raw[name] = yaml.safe_load(path.read_text(encoding="utf-8"))
        return cls(root=root, raw=raw)

    # -- hashes -----------------------------------------------------------------------
    @property
    def hashes(self) -> dict[str, str]:
        return {name.rsplit(".", 1)[0]: short_sha(self.root / name) for name in CONFIG_FILES}

    def header(self, seeds: int | None = None, temperature: float | None = None,
               l_max: int | None = None, n_particles: int | None = None) -> str:
        """The mandatory results-table header (§9.5, results/README.md)."""
        h = self.hashes
        line1 = (
            "configs: "
            + " ".join(f"{k}@{h[k]}" for k in
                       ("decoding", "verifier", "mmlu_stem", "distortion_probe", "seeds"))
        )
        spec = self.decoding
        seed_count = seeds if seeds is not None else self.seeds_cfg["n_seeds"]
        line2 = (
            f"seeds: N={seed_count}  temperature={temperature if temperature is not None else spec.temperature}"
            f"  L_max={l_max if l_max is not None else spec.max_new_tokens}"
            f"  N_particles={n_particles if n_particles is not None else spec.n_particles}"
        )
        return line1 + "\n" + line2

    # -- accessors --------------------------------------------------------------------
    @property
    def decoding(self) -> DecodeSpec:
        return DecodeSpec.from_dict(self.raw["decoding.yaml"])

    @property
    def seeds_cfg(self) -> dict[str, Any]:
        return self.raw["seeds.yaml"]

    @property
    def seeds(self) -> list[int]:
        return [int(s) for s in self.seeds_cfg["seeds"]]

    @property
    def reduced_seeds(self) -> list[int]:
        return [int(s) for s in self.seeds_cfg.get("reduced", {}).get("seeds", self.seeds[:3])]

    @property
    def mmlu_subjects(self) -> list[str]:
        return list(self.raw["mmlu_stem.yaml"]["subjects"])

    @property
    def probe_set(self) -> list[dict[str, Any]]:
        return list(self.raw["distortion_probe.jsonl"])

    @property
    def verifier_yaml(self) -> dict[str, Any]:
        return self.raw["verifier.yaml"]

    def assert_frozen(self, expected: dict[str, str] | None = None) -> None:
        """Raise if a config file changed since the results that quote its hash were made."""
        if not expected:
            return
        current = self.hashes
        drift = {k: (expected.get(k), v) for k, v in current.items() if expected.get(k) != v}
        if drift:
            raise RuntimeError(f"config drift detected, cached results invalid: {drift}")