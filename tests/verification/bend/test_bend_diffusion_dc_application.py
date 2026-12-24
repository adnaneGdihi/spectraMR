"""DC on the k-space cold-diffusion path matches the proven execute/diffusion_dc_application model.

The generator forward with its guard in both modes, the clip's gate, ``operators_in_training``,
the generator's entry, the sampler's model call (``denoise``, for real, ending in the real
``apply_dc``) and the sampler's two per-step DC functions run on stubs over every fact
combination; each answer is compared with the model's, and one planted Python mutant per route
must disagree.
"""

from __future__ import annotations

from contextlib import ExitStack

import diffusion_dc_application_harness as h
import pytest
from bend_toolchain import BEND_ROOT, assert_covers, cases_program, plant

from spectramr.models.diffusion import reverse_operators as ro
from spectramr.models.diffusion import reverse_training as rt
from spectramr.models.diffusion.kspace_process import sampler_step as ss
from spectramr.models.generators.kspace_cold_diffusion import forward_clip as fc
from spectramr.models.generators.kspace_cold_diffusion import forward_dc as fd
from spectramr.models.generators.kspace_cold_diffusion import forward_inputs as fi
from spectramr.models.generators.kspace_cold_diffusion import guards as gd

pytestmark = pytest.mark.formal

MODEL = BEND_ROOT / "execute" / "diffusion_dc_application" / "model.bend"
CHUNK = 600


def _denoise_call(c: tuple) -> str:
    layer, clip, cons, cd, pt, cfg = c
    ops = "M.ops_in_training(" + ", ".join(h.b(v) for v in h.OPS_CONFIGS[cfg]) + ")"
    args = ", ".join([h.b(layer), h.b(clip), h.b(cons), ops, "True{}", h.b(cd), h.b(pt)])
    return f"fwd(M.denoise({args}))"


def _sections() -> dict[str, tuple[list, callable, callable]]:
    return {
        "ops": (h.OPS_CONFIGS_ALL, h.ops_observation, lambda c: f"bit(M.ops_in_training({', '.join(map(h.b, c))}), 1)"),
        "forward": (h.forward_cases(), h.forward_observation, lambda c: h.forward_call(h.facts(c))),
        "denoise": (h.denoise_cases(), h.denoise_observation, lambda c: _denoise_call(c)),
        "entry": (h.entry_cases(), h.entry_observation,
                  lambda c: "bit(M.entry({}, {}), 1)".format(*map(h.b, c))),
        "sampler": (h.sampler_cases(), lambda c: h.sampler_observation(c, "p_sample"),
                    lambda c: "sd(M.sampler_dc({}, {}))".format(*map(h.b, h.sampler_facts(c, "p_sample")))),
        "observed": (h.sampler_cases(), lambda c: h.sampler_observation(c, "observed"),
                     lambda c: "sd(M.observed_dc({}, {}, {}))".format(*map(h.b, h.sampler_facts(c, "observed")))),
    }  # fmt: skip


SECTIONS = _sections()


@pytest.fixture(scope="module")
def bend_side(bend_cases) -> dict[str, list[int]]:
    out = {}
    for name, (cases, _, call) in SECTIONS.items():
        calls = [call(c) for c in cases]
        programs = [
            cases_program(calls[i : i + CHUNK], defs=h.DEFS) for i in range(0, len(calls), CHUNK)
        ]
        out[name] = bend_cases(f"dc_{name}", programs, model=MODEL)
    return out


def _observed(section: str) -> list[int]:
    cases, observe, _ = SECTIONS[section]
    return [observe(c) for c in cases]


@pytest.mark.parametrize("section", sorted(SECTIONS))
def test_python_matches_the_proven_model(section: str, bend_side) -> None:
    cases = SECTIONS[section][0]
    bad = [
        (c, p, b)
        for c, p, b in zip(cases, _observed(section), bend_side[section], strict=True)
        if p != b
    ]
    assert not bad, f"{section}: {len(bad)} of {len(cases)} disagree: {bad[:4]}"


def test_cases_cover_every_route(bend_side) -> None:
    fwd = bend_side["forward"]
    assert_covers(fwd, [*range(1, 8), 9, 10], "refusal")  # every guard and route refusal fires
    ran = {(c - 100) // 8 for c in fwd if c >= 100}
    assert ran == {0, 1, 2}, "each mechanism (layer, operators, none) runs"
    for bit in (4, 2, 1):  # passthrough applied, generator_dc handed on, clip applied: both ways
        assert {bool((c - 100) % 8 & bit) for c in fwd if c >= 100} == {True, False}, bit
    assert {c for c in fwd if c >= 100 and (c - 100) // 8 == 1} == {108}, (
        "operators hand nothing on"
    )
    assert set(bend_side["ops"]) == {0, 1}
    # the sampler's model call runs nothing of the generator's own, whatever the arm builds
    assert set(bend_side["denoise"]) == {116}
    assert set(bend_side["entry"]) == {0, 1} and bend_side["entry"] == [0, 1, 0, 0]
    assert_covers(bend_side["sampler"], [8, 11, 20], "sampler outcome")
    assert_covers(bend_side["observed"], [0, 8, 11, 20], "observed outcome")
    assert len(h.forward_cases()) >= 4000


def test_the_operator_table_is_the_one_the_model_assumes() -> None:
    train = {op for op, place in ro.SAMPLER_OPERATORS.items() if place == "train"}
    assert train == {"data_consistency", "decay_envelope", "projection", "fitted_trust"}
    assert {op for op, p in ro.SAMPLER_OPERATORS.items() if p == "inference_only"} == {"step_noise"}


_FWD, _OPS, _SAM, _OBS = "forward", "ops", "sampler", "observed"
_AD = (fd, "apply_dc")
_SD = (ss, "denoise")
_FI = (fi, "forward")
_GD = (gd, "_assert_measurement_reaches_declared_mechanisms")
_OT = (rt, "operators_in_training")
#: name -> (section, module, old, new, function, installs): one edit of a production function per route.
MUTANTS = {
    "eval_layer_skipped_in_silence": (_FWD, gd, "        if self.dc_layer is not None and generator_dc:\n", "        if False:\n", _GD[1], [_GD]),
    "eval_layer_refused_with_generator_dc_off": (_FWD, gd, "        if self.dc_layer is not None and generator_dc:\n", "        if self.dc_layer is not None:\n", _GD[1], [_GD]),
    "passthrough_left_unpinned_in_silence": (_FWD, fd, '        missing = [k for k, v in (("kspace_measured", _measured), ("mask", _mask)) if v is None]\n', "        missing = []\n", "apply_dc", [_AD]),
    "passthrough_checks_only_the_measurement": (_FWD, fd, '        missing = [k for k, v in (("kspace_measured", _measured), ("mask", _mask)) if v is None]\n', '        missing = [k for k, v in (("kspace_measured", _measured),) if v is None]\n', "apply_dc", [_AD]),
    "sampler_call_leaves_generator_dc_on": ("denoise", ss, '    extra: dict[str, Any] = {"generator_dc": False}\n', "    extra: dict[str, Any] = {}\n", "denoise", [_SD]),
    "sampler_call_turns_generator_dc_off_for_a_consuming_backbone_only": ("denoise", ss, '    extra: dict[str, Any] = {"generator_dc": False}\n', '    extra: dict[str, Any] = {}\n    if getattr(getattr(self.model, "module", self.model), "consumes_measurement", False):\n        extra["generator_dc"] = False\n', "denoise", [_SD]),
    "sampler_call_withholds_the_measurement_from_a_consuming_backbone": ("denoise", ss, '        extra["kspace_measured"] = x * plane\n', "        pass\n", "denoise", [_SD]),
    "a_sampler_owning_dc_leaves_generator_dc_on": ("entry", fi, '    generator_dc = generator_dc and not getattr(self, "_sampler_owns_dc", False)\n', "    pass\n", "forward", [_FI]),
    "dc_applied_when_generator_dc_is_off": (_FWD, fd, "    if self.dc_layer is not None and generator_dc:", "    if self.dc_layer is not None:", "apply_dc", [_AD]),
    "layer_and_operators_both_applied": (_FWD, fd, "        generator_dc = False\n", "        pass\n", "apply_dc", [_AD]),
    "operators_never_taken": (_FWD, fd, "    if generator_dc and operators_in_training(self):", "    if False:", "apply_dc", [_AD]),
    "misaligned_inputs_skip_silently": (_FWD, fd, "            if x_out.shape != measured_kspace.shape:", "            if False:", "apply_dc", [_AD]),
    "passthrough_runs_without_generator_dc": (_FWD, fd, "    if self._dc_passthrough_size is not None and generator_dc:", "    if self._dc_passthrough_size is not None:", "apply_dc", [_AD]),
    "operators_hand_generator_dc_on": (_FWD, fd, "    return dc_support, generator_dc, x_out", "    return dc_support, True, x_out", "apply_dc", [_AD]),
    "clip_runs_without_generator_dc": (_FWD, fc, "    if self._output_kspace_clip_ratio is not None and generator_dc:", "    if self._output_kspace_clip_ratio is not None:", "clip_and_return", [(fc, "clip_and_return")]),
    "guard_passes_a_missing_measurement": (_FWD, gd, "    if measured is None:", "    if False:", _GD[1], [_GD]),
    "guard_passes_a_missing_mask": (_FWD, gd, '    if self.dc_layer is not None and kwargs.get("mask") is None:', "    if False:", _GD[1], [_GD]),
    "guard_passes_a_clip_without_a_measurement": (_FWD, gd, "    if self._output_kspace_clip_ratio is not None:\n        declared.append(", "    if False:\n        declared.append(", _GD[1], [_GD]),
    "eval_refuses_where_production_skips": (_FWD, gd, "    if not self.training:", "    if False:", _GD[1], [_GD]),
    "training_skips_where_production_refuses": (_FWD, gd, "    if not self.training:", "    if True:", _GD[1], [_GD]),
    "eval_consuming_backbone_passes": (_FWD, gd, '        if self.consumes_measurement and kwargs.get("kspace_measured") is None:', "        if False:", _GD[1], [_GD]),
    "operators_ignore_the_flag": (_OPS, rt, '    if not generator._train_reverse_operators or generator._sampler_name != "cold_mri":', '    if generator._sampler_name != "cold_mri":', "operators_in_training", [_OT, (fd, "operators_in_training")]),
    "operators_ignore_the_sampler": (_OPS, rt, '    if not generator._train_reverse_operators or generator._sampler_name != "cold_mri":', "    if not generator._train_reverse_operators:", "operators_in_training", [_OT, (fd, "operators_in_training")]),
    "inference_only_operator_trained": (_OPS, ro, '"step_noise": "inference_only",', '"step_noise": "train",', "trained_operators", [(rt, "trained_operators")]),
    "operators_run_beside_a_passthrough": (_FWD, rt, "    if generator._dc_passthrough_size is not None:", "    if False:", "refuse_divergent_training", [(rt, "refuse_divergent_training")]),
    "operators_run_with_a_diverging_clip": (_FWD, rt, "    if ratio is not None and ratio != generator._reverse_clip_ratio:", "    if False:", "refuse_divergent_training", [(rt, "refuse_divergent_training")]),
    "operators_run_without_their_inputs": (_FWD, rt, "    if measured is None or mask is None or x_out.dim() != 4 or x_out.is_complex():", "    if False:", "train_through_call_operators", [(fd, "train_through_call_operators")]),
    "hard_mask_inverted": (_SAM, ss, "        x_0_pred = x_0_pred * (1.0 - mask) + measurement * mask", "        x_0_pred = x_0_pred * mask + measurement * (1.0 - mask)", "p_sample", [(ss, "p_sample")]),
    "layer_gets_the_prediction_as_measurement": (_SAM, ss, "            x_0_pred, measurement, mask, is_kspace_domain=True, **self._dc_noise_kwargs()", "            x_0_pred, x_0_pred, mask, is_kspace_domain=True, **self._dc_noise_kwargs()", "p_sample", [(ss, "p_sample")]),
    "layer_gets_a_substituted_mask": (_SAM, ss, "            x_0_pred, measurement, mask, is_kspace_domain=True, **self._dc_noise_kwargs()", "            x_0_pred, measurement, torch.ones_like(mask), is_kspace_domain=True, **self._dc_noise_kwargs()", "p_sample", [(ss, "p_sample")]),
    "missing_layer_is_skipped": (_SAM, ss, "        if dc_layer is None:\n            raise ValueError(", "        if dc_layer is None:\n            return x_0_pred\n        if False:\n            raise ValueError(", "p_sample", [(ss, "p_sample")]),
    "observed_hard_mask_inverted": (_OBS, ss, "        return x0 * (1.0 - obs) + measurement * obs", "        return x0 * obs + measurement * (1.0 - obs)", "_apply_observed_dc", [(ss, "_apply_observed_dc")]),
    "observed_layer_gets_the_prediction": (_OBS, ss, "    dc_out = dc_layer(x0, measurement, obs,", "    dc_out = dc_layer(x0, x0, obs,", "_apply_observed_dc", [(ss, "_apply_observed_dc")]),
    "observed_layer_gets_a_substituted_mask": (_OBS, ss, "    dc_out = dc_layer(x0, measurement, obs,", "    dc_out = dc_layer(x0, measurement, torch.ones_like(obs),", "_apply_observed_dc", [(ss, "_apply_observed_dc")]),
    "observed_missing_layer_is_skipped": (_OBS, ss, "    if dc_layer is None:\n        raise ValueError(", "    if dc_layer is None:\n        return x0\n    if False:\n        raise ValueError(", "_apply_observed_dc", [(ss, "_apply_observed_dc")]),
    "unconstrained_still_applies_dc": (_OBS, ss, '    if self.physics.reverse_dc == "unconstrained":\n        return x0', '    if False:\n        return x0', "_apply_observed_dc", [(ss, "_apply_observed_dc")]),
}  # fmt: skip


@pytest.mark.parametrize("name", sorted(MUTANTS))
def test_planted_python_mutant_is_caught(name: str, bend_side) -> None:
    section, module, old, new, fn, installs = MUTANTS[name]
    mutant = plant(module, old, new, fn)
    h.EXTRA_NAMESPACES[:] = [mutant.__globals__] if module is rt else []
    try:
        with ExitStack() as stack:
            for target, attr in installs:
                stack.enter_context(h.patched(target, **{attr: mutant}))
            got = _observed(section)
    finally:
        h.EXTRA_NAMESPACES.clear()
    assert got != bend_side[section], f"{name} agrees with the proven model"
