"""Wuding-SMC — unified SMC decoding framework for autoregressive LLMs.

Baseline layer: NQPD (ancestral SMC, psi == 1, unbiased reference).
Variant layer:  PRMC (twisted SMC potential, psi != 1, Phase 2b only, gated).

See SPEC.md (v1.0-final) for the normative definition of every behaviour.
"""

from .config import ConfigRegistry, DecodeSpec
from .decoder import GenerationOutput, SMCDecoder
from .potential import IdentityPotential, RuleRelaxationPotential, HiddenConsistencyPotential
from .resampling import systematic_resample, multinomial_resample, ess_from_logw
from .router import GenerationRouter
from .verifier import TrajectoryVerifier, VerifierConfig
from .baselines import greedy_decode, beam_search, self_consistency, ancestral_n1

__all__ = [
    "ConfigRegistry",
    "DecodeSpec",
    "SMCDecoder",
    "GenerationOutput",
    "IdentityPotential",
    "RuleRelaxationPotential",
    "HiddenConsistencyPotential",
    "systematic_resample",
    "multinomial_resample",
    "ess_from_logw",
    "GenerationRouter",
    "TrajectoryVerifier",
    "VerifierConfig",
    "greedy_decode",
    "beam_search",
    "self_consistency",
    "ancestral_n1",
]

__version__ = "1.0.0"