"""A registered name resolves to its own class, under the role it was registered with."""

from __future__ import annotations

import subprocess
import sys

import pytest

from spectramr.models.construction.lookup import (
    discriminator_class,
    generator_class,
    generator_classes,
)


class TestRoleDeclaredNotGuessed:
    """The lookup splits names on the declared role (#1932).

    It used to guess with ``issubclass(cls, IDiscriminator)`` and fall through
    to ``# Default to generator for backward compatibility``. Only 10 of the
    framework's discriminators subclass that interface, so 9 more landed in the
    generator bucket and ``construct_discriminator`` reported each as "not
    registered" -- a live build failure for any GAN arm naming one of them.
    """

    def test_every_discriminator_named_model_is_in_the_discriminator_bucket(self):
        """Name-heuristic oracle, independent of the mechanism it checks.

        This deliberately does NOT ask the registry how it classified anything;
        it asks whether a model *called* a discriminator can be *built* as one.
        A test written against ``role`` would pass for any consistent wiring,
        including a wiring that files everything as a generator.
        """
        from spectramr.models.init_registry import populate_model_registry
        from spectramr.models.registry import MODEL_REGISTRY

        populate_model_registry()
        named = {
            n
            for n in MODEL_REGISTRY
            if any(tok in n for tok in ("discriminator", "critic", "patchgan"))
        }
        assert named, "name heuristic matched nothing -- the oracle is vacuous"
        misfiled = sorted(n for n in named if discriminator_class(n) is None)
        assert misfiled == [], (
            f"{len(misfiled)} discriminator-named models are in the generator "
            f"bucket, so construct_discriminator() reports them as not "
            f"registered: {misfiled}"
        )

    def test_the_nine_formerly_misfiled_discriminators_are_reachable(self):
        """The exact names #1932 reports, pinned so a regression names itself."""

        for name in (
            "domain_discriminator",
            "frequency_domain_discriminator",
            "kan_discriminator",
            "kspace_discriminator",
            "ldm_latent_discriminator",
            "ldm_multiscale_latent_discriminator",
            "ldm_patch_latent_discriminator",
            "stargan_v2_discriminator",
            "wasserstein_discriminator",
        ):
            assert discriminator_class(name) is not None, (
                f"{name!r} is not in the discriminator bucket; "
                f"construct_discriminator({name!r}) would raise ModelCreationError"
            )

    def test_registration_stamps_the_role(self):
        from spectramr.models.registry import MODEL_REGISTRY, register_model

        backup = dict(MODEL_REGISTRY)
        MODEL_REGISTRY.clear()
        try:
            register_model(name="g", training_mode="gan")(type("G", (), {}))
            register_model(name="d", training_mode="gan", role="discriminator")(type("D", (), {}))
            assert MODEL_REGISTRY["g"]["role"] == "generator"
            assert MODEL_REGISTRY["d"]["role"] == "discriminator"
        finally:
            MODEL_REGISTRY.clear()
            MODEL_REGISTRY.update(backup)

    def test_idiscriminator_subclass_without_role_raises_at_registration(self):
        """The default must not be able to go silently wrong.

        A class that implements the discriminator interface but is filed as a
        generator is always a mistake. Registration refuses it, where the fix
        is one keyword away -- rather than letting construct_discriminator report
        the name as unregistered much later.
        """
        import torch.nn as nn

        from spectramr.models.interfaces import IDiscriminator
        from spectramr.models.registry import MODEL_REGISTRY, register_model

        backup = dict(MODEL_REGISTRY)
        MODEL_REGISTRY.clear()
        try:

            class _Critic(IDiscriminator, nn.Module):
                def forward(self, x):
                    return x

                def discriminate(self, x):
                    return x

                def get_feature_maps(self, x):
                    return [x]

            with pytest.raises(ValueError, match="role='discriminator'"):
                register_model(name="oops", training_mode="gan")(_Critic)

            # and it registers cleanly once it declares the role
            register_model(name="fine", training_mode="gan", role="discriminator")(_Critic)
            assert MODEL_REGISTRY["fine"]["role"] == "discriminator"
        finally:
            MODEL_REGISTRY.clear()
            MODEL_REGISTRY.update(backup)

    def test_undeclared_discriminator_lands_in_generators_and_cannot_be_built(self):
        """Characterization of the residue, NOT a regression detector.

        This test passes on both refs by construction and was watched doing
        so: a class that neither subclasses IDiscriminator nor declares a
        role lands in the generators before AND after #1932, because the
        ``role="generator"`` signature default is deliberate (declaring a
        role on all 602 register_model sites is a mechanical rewrite this
        change refuses to make). So a green here is not evidence #1932 is
        fixed -- the four sibling tests are, and they were watched red.

        What it pins is the exact boundary of what the fix can see. The
        detectable shape -- IDiscriminator subclass, no role -- raises at
        registration; this undetectable one is why that guard exists. The
        observable failure is not an error but a wrong bucket, and then
        ``construct_discriminator`` reporting a registered name as unregistered.
        """
        from spectramr.models.registry import MODEL_REGISTRY, register_model

        backup = dict(MODEL_REGISTRY)
        MODEL_REGISTRY.clear()
        try:
            register_model(name="silent_critic", training_mode="gan")(type("SilentCritic", (), {}))
            assert "silent_critic" in generator_classes()
            assert discriminator_class("silent_critic") is None
        finally:
            MODEL_REGISTRY.clear()
            MODEL_REGISTRY.update(backup)


def test_every_registered_name_is_in_exactly_one_role() -> None:
    from spectramr.models.registry import MODEL_REGISTRY

    generators = generator_classes()
    assert generators
    for name, meta in MODEL_REGISTRY.items():
        roles = {"generator": generators.get(name), "discriminator": discriminator_class(name)}
        assert {r: c for r, c in roles.items() if c} == {meta["role"]: meta["class"]}


def test_a_name_has_no_class_under_the_other_role() -> None:
    assert generator_class("patchgan") is None and discriminator_class("patchgan") is not None
    assert discriminator_class("unet") is None and generator_class("unet") is not None
    assert generator_class("no_such_model") is None and discriminator_class("no_such_model") is None


def test_a_model_registered_after_the_first_lookup_is_visible(monkeypatch) -> None:
    from spectramr.models.registry import MODEL_REGISTRY

    generator_classes()
    late = type("Late", (), {})
    monkeypatch.setitem(MODEL_REGISTRY, "late_model", {"class": late, "role": "generator"})
    assert generator_class("late_model") is late


def test_pggs_pipeline_is_the_pipeline_its_arms_configure() -> None:
    """A CNN of the same name once stood in the registry while training built the pipeline."""
    from spectramr.models.registry import get_model_class

    assert generator_class("pggs_pipeline") is get_model_class("pggs_pipeline")
    assert generator_class("pggs_pipeline").__name__ == "PGGSReconstructionPipeline"


def test_a_cold_lookup_populates_the_registry() -> None:
    code = (
        "from spectramr.models.construction.lookup import discriminator_class, generator_class;"
        "print(all(generator_class(n) for n in ('vqvae', 'kan', 'swin', 'pggs_pipeline')),"
        " discriminator_class('patchgan') is not None)"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.split()[-2:] == ["True", "True"], out.stderr[-2000:]
