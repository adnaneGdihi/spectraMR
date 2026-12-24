"""The reader classes of the novel_architectures family name what they read: no `**kwargs`, the declared defaults."""

import inspect

import pytest

from spectramr.models.experimental.clifford_gan import CliffordGANGenerator
from spectramr.models.generators.capsule_network import CapsuleNetworkGenerator
from spectramr.models.generators.causal_discovery import CausalDiscoveryGenerator
from spectramr.models.generators.conditional_continual_vae import ConditionalContinualVAEGenerator
from spectramr.models.generators.dino_trellis import DINOTrellisGenerator
from spectramr.models.generators.efficient_unet import EfficientUNetGenerator
from spectramr.models.generators.ensemble_disagreement import EnsembleDisagreementGenerator
from spectramr.models.generators.isotonic_constrained import IsotonicConstrainedGenerator
from spectramr.models.generators.neural_cache import NeuralCacheGenerator
from spectramr.models.generators.probabilistic_graphical import ProbabilisticGraphicalGenerator
from spectramr.models.generators.temporal_coherence_4d import TemporalCoherence4DGenerator
from spectramr.models.generators.x_diffusion_latent import XDiffusionLatentGenerator

READERS = {
    CapsuleNetworkGenerator: {
        "feature_dim": 32,
        "num_capsules": 8,
        "capsule_dim": 16,
        "routing_iterations": 3,
    },
    CausalDiscoveryGenerator: {"feature_dim": 64, "num_variables": 6, "latent_dim": 16},
    CliffordGANGenerator: {"num_layers": 6, "hidden_dim": None},
    ConditionalContinualVAEGenerator: {
        "features": None,
        "encoder_blocks": 3,
        "decoder_blocks": 3,
        "num_tasks": 5,
    },
    DINOTrellisGenerator: {"dino_encoder": None, "num_stages": 3, "refinement_channels": 64},
    EfficientUNetGenerator: {"features": None},
    EnsembleDisagreementGenerator: {
        "feature_dim": 64,
        "num_layers": 8,
        "num_ensemble_members": 5,
        "disagreement_weight": 0.5,
    },
    IsotonicConstrainedGenerator: {"feature_dim": 64, "num_layers": 8, "num_constraints": 4},
    NeuralCacheGenerator: {
        "feature_dim": 64,
        "num_layers": 8,
        "cache_size": 1024,
        "key_value_dim": 64,
        "cache_mode": "off",
        "cache_pool_size": 16,
        "cache_window": None,
        "spatial_dims": None,
    },
    ProbabilisticGraphicalGenerator: {"feature_dim": 64, "num_factors": 8, "inference_steps": 5},
    TemporalCoherence4DGenerator: {
        "feature_dim": 64,
        "num_3d_layers": 4,
        "temporal_dim": 32,
        "frame_stack": 3,
    },
    XDiffusionLatentGenerator: {"features": None},
}


@pytest.mark.parametrize(("cls", "defaults"), READERS.items())
def test_reader_names_its_parameters_and_keeps_its_defaults(cls, defaults):
    params = inspect.signature(cls.__init__).parameters
    assert all(p.kind is not p.VAR_KEYWORD for p in params.values())
    for name, default in defaults.items():
        assert params[name].default == default, name
