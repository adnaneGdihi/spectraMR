"""Kwargs rescope 2c: every attention, convolution, domain-adaptation, MoE and multi-task generator constructor names its parameters and takes no ``**kwargs``."""

from __future__ import annotations

import pytest

from spectramr.models.constructor_schema import model_constructor_schema
from spectramr.models.init_registry import populate_model_registry

MODEL_TYPES = (
    "attention_cross_modality",
    "batch_harmonization",
    "conditional_batch_norm",
    "contrastive_divergence",
    "convnext",
    "densenet_plus",
    "domain_adversarial",
    "energy_based_gan",
    "ensemble_unet",
    "federated_adapter",
    "federated_learning",
    "foundation_model_adapter",
    "fpn_unet",
    "hierarchical_softmax_attention",
    "hierarchical_window_transformer",
    "hypernetwork_unet",
    "joint_recon_seg",
    "knowledge_distillation",
    "linformer",
    "llm_guided_reconstruction",
    "llm_mri_foundation",
    "lottery_ticket_network",
    "lottery_ticket_unet",
    "maml_meta_learning",
    "mixture_of_experts",
    "moe_kan",
    "moe_kan_generator",
    "moe_sparse_routing",
    "motion_robust_unet",
    "multi_branch_residual",
    "multi_task_shared",
    "parametric_instance_norm",
    "perceiver",
    "prompt_based_adaptation",
    "rotation_prediction_unet",
    "sagan",
    "se_residual_unet",
    "semantic_adaptive_norm",
    "vision_transformer_ssl",
)


@pytest.fixture(scope="module", autouse=True)
def _registry() -> None:
    populate_model_registry()


@pytest.mark.parametrize("model_type", MODEL_TYPES)
def test_constructor_takes_no_var_kwargs(model_type: str) -> None:
    schema = model_constructor_schema(model_type)
    assert not schema.accepts_var_kwargs and schema.strict, schema.source
