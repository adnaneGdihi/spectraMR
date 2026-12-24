"""Hand-built arm facts for the ``PLAN.bend`` tests: a clean arm and plants that each break one intent."""

from __future__ import annotations

from dataclasses import replace

from spectramr.infrastructure.physics.calibration_core import CoreReading
from spectramr.infrastructure.validation.plan_facts.attention import AttentionFact, NameFacts
from spectramr.infrastructure.validation.plan_facts.dc import DCFact
from spectramr.infrastructure.validation.plan_facts.facts import (
    ArmFacts,
    CalibrationFact,
    CoilBasisFact,
    LossFact,
    MetricFact,
    OutputDomainFact,
    SeatFact,
    StrategyFact,
    UndersamplingFact,
)
from spectramr.infrastructure.validation.plan_facts.metric_transform import MetricTransformFact
from spectramr.infrastructure.validation.plan_facts.model_kwargs import KeyFacts, ModelKwargsFact


def clean() -> ArmFacts:
    return ArmFacts(
        strategy=StrategyFact(
            strategy_class="ssdu",
            training_mode=None,
            in_table=frozenset({"ssdu"}),
            table_imports=frozenset({"ssdu"}),
            plugins=frozenset(),
            plugin_imports=frozenset(),
            importable_paths=frozenset(),
            agree=False,
            resolved="pkg.SSDUStrategy",
        ),
        losses=LossFact(
            entries=(
                ("image_losses", "l1", "l1", True, True),
                ("kspace_losses", "ssdu_normalized", "ssdu_normalized", True, True),
            ),
            inline=frozenset({"l1"}),
        ),
        metrics=MetricFact(
            compute=(("psnr", "psnr", True), ("ssim", "ssim", True)),
            flags=(("nmse", True, True),),
            selected=("psnr", "ssim"),
        ),
        coil_basis=_coil_basis(sub=False, wh=False, src=False, ekf=False),
        # C0's seat: complex_unet in k-space with the network's own log1p.
        seat=SeatFact(
            units="none",
            pure=True,
            log_compress=True,
            sigma_supplied=True,
            backbone=(False, False, False, False, True, True),
            seats=("log1p",),
        ),
    )


def _coil_basis(**flags: bool) -> CoilBasisFact:
    """Admitted flags of a k-space cold-diffusion arm, overridden by ``flags``."""
    base = dict.fromkeys(("sub", "wh", "src", "kcd", "ag", "pn", "ekf", "sa"), True)
    return CoilBasisFact(flags=tuple((base | flags).items()), refusals=())


#: C0's guaranteed core: a 5-line density_nested core at 256 x 256.
_C0_CORE = CoreReading("kept", height=256, width=256, side=5)

#: C0's output-domain facts: kspace_cold_diffusion registers k-space (tier 2).
C0_OUTPUT_DOMAIN = OutputDomainFact(
    None, "kspace", True, False, False, True, False, "kspace", "kspace", 2
)


def kspace() -> ArmFacts:
    """The clean arm as a k-space cold-diffusion arm, so every registered intent applies.

    The DC declaration is C0's (a whitened guard in the committed basis).
    """
    surfaces = (
        ("mask_type", "density_nested", None, "density_nested", "variable_density"),
        ("schedule_type", "step", None, "step", "power_law"),
        ("mask_direction", "phase", None, "phase", None),
        ("enforce_nested", True, None, True, False),
        ("phase_encode_axis", -1, None, None, None),
    )
    built = tuple((k, b) for k, b, *_ in surfaces)
    fact = UndersamplingFact(surfaces, built, family="density_nested", has_core=True)
    return replace(
        clean(),
        dc=DCFact(
            use_dc=True,
            declared="whitened_guard",
            has_declaration=True,
            default="hard",
            backbone_owns_dc=False,
            log_scaled=False,
            guard_radius_declared=True,
            sigma_source="committed",
            plan=("whitened_guard", "committed", False),
        ),
        undersampling=fact,
        calibration=CalibrationFact("guaranteed_core", "power_iter", 5, _C0_CORE, "admitted"),
        output_domain=C0_OUTPUT_DOMAIN,
        metric_transform=MetricTransformFact(
            "ifft_sense_adjoint",
            "ifft_sense_adjoint",
            False,
            None,
            ("ifft_magnitude", "ifft_sense_adjoint", "magnitude"),
            ("declared", "ifft_sense_adjoint"),
        ),
        attention=AttentionFact(
            "complex_unet",
            "none",
            True,
            False,
            8,
            NameFacts("none", True, True, frozenset({"down", "up"}), False),
            ("none", "declared", "none", "none", False, "attention_type is none"),
        ),
        # C0 delivers every key it declares; one stands for them.
        model_kwargs=ModelKwargsFact(
            (KeyFacts("backbone_type", "NoRecord", "Unclaimed", "DeclaredParam"),)
        ),
    )


# Planted DC declarations, each one the DC intent must refuse.
PLANTED_DC = {
    "guard_with_an_estimated_sigma": lambda f: replace(
        f, dc=replace(f.dc, sigma_source="estimate")
    ),
    "guard_on_log_kspace": lambda f: replace(f, dc=replace(f.dc, log_scaled=True)),
    "blend_on_a_dc_owning_backbone": lambda f: replace(
        f, dc=replace(f.dc, declared="wiener_gain", backbone_owns_dc=True)
    ),
    "unknown_method": lambda f: replace(f, dc=replace(f.dc, declared="whitened_gaurd")),
    "off_grid_method_on_a_grid_process": lambda f: replace(
        f, dc=replace(f.dc, declared="nufft_sample", off_grid=False)
    ),
    "grid_method_on_an_off_grid_process": lambda f: replace(f, dc=replace(f.dc, off_grid=True)),
    "wiener_trust_knob_under_the_guard": lambda f: replace(
        f, dc=replace(f.dc, wiener_learnable_beta=False)
    ),
}


# One planted arm per fact, each breaking only that fact.
PLANTED = {
    "strategy_resolves_to_declared": lambda f: replace(
        f, strategy=replace(f.strategy, table_imports=frozenset(), resolved=None)
    ),
    "declared_losses_reach": lambda f: replace(
        f, losses=replace(f.losses, entries=(("kspace_losses", "l2", "l2", True, False),))
    ),
    "declared_metrics_measured": lambda f: replace(
        f,
        metrics=replace(
            f.metrics, compute=(("psnr", "psnr", True), ("pnsr", "pnsr", False)), selected=None
        ),
    ),
    # Whitened k-space with a raw-basis noise level.
    "noise_basis_matches_served_coils": lambda f: replace(
        f, coil_basis=_coil_basis(sub=False, src=False, ekf=False)
    ),
    "network_units_inverted_once_before_dc": lambda f: replace(
        f, seat=replace(f.seat, seats=None, refusal=("LogcLoader",), loader_log=True)
    ),
}

# Inputs the models gained later, each planted on its own fact.
PLANTED_INPUTS = {
    "a_training_mode_naming_another_class": (
        "strategy_resolves_to_declared",
        lambda f: replace(
            f,
            strategy=replace(
                f.strategy, training_mode="gan", in_table=frozenset({"ssdu", "gan"}), agree=False
            ),
        ),
    ),
    "one_metric_under_two_spellings": (
        "declared_metrics_measured",
        lambda f: replace(
            f,
            metrics=replace(
                f.metrics, compute=(("psnr", "psnr", True), ("PSNR", "psnr", True)), selected=None
            ),
        ),
    ),
}


# One arm per intent the facts cannot state, each leaving only that intent unverified.
UNSTATED = {
    "declared_losses_reach": lambda f: replace(
        f,
        losses=replace(
            f.losses, entries=(*f.losses.entries, ("complex_losses", "l2", "l2", True, None))
        ),
    ),
}
