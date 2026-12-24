"""Cases, the Python observation and the Bend program for DC on the k-space cold-diffusion path.

Production functions are bound onto stubs that carry only the attributes they read, and every
tensor is a sentinel value, so the outcome is read back by value: which mechanism ran (the
layer stub or the per-call pipeline's recorder was entered), whether the real centre
passthrough changed the output, whether the clip's gate fired (the clip refuses a measurement
of another batch, the sentinel), the returned ``generator_dc``, and, for the sampler, which
source each bin and each layer argument came from. Heavy numerics (the per-call pipeline and
its host) are replaced by recorders; its own entry refusals run for real. The sampler's ``denoise`` runs for real with the
real ``apply_dc`` as its model call, and the generator's entry (``forward_inputs.forward``) runs
for real with its stages recorded.
"""

from __future__ import annotations

import itertools
from contextlib import ExitStack, contextmanager
from types import MethodType, SimpleNamespace
from typing import Any

import torch

from spectramr.infrastructure.physics.data_consistency import DISABLED_DC_METHOD, VALID_DC_METHODS
from spectramr.models.diffusion import reverse_training
from spectramr.models.diffusion.kspace_process import sampler_step
from spectramr.models.diffusion.reverse_physics import ReversePhysics
from spectramr.models.diffusion.reverse_physics_constants import VALID_REVERSE_DC
from spectramr.models.generators.kspace_cold_diffusion import (
    forward_clip,
    forward_dc,
    forward_inputs,
    guards,
)

WHY = ["KNoMeasurement", "KNoMask", "KEvalNoMeasurement", "KShape", "KClipDiffers",
       "KPassthroughOps", "KOpsInputs", "KNoLayer", "KEvalLayerInputs",
       "KPassthroughInputs"]  # fmt: skip
#: A phrase of each refusal message; the specific ones first (the evaluation layer message
#: also says "received no `kspace_measured`").
MESSAGES = {
    "generator_dc on but received no": "KEvalLayerInputs",
    "centre patch would be left unpinned": "KPassthroughInputs",
    "received no `kspace_measured`": "KNoMeasurement",
    "but no `mask`": "KNoMask",
    "evaluation forward received none": "KEvalNoMeasurement",
    "do not align": "KShape",
    "differs from reverse_clip_ratio": "KClipDiffers",
    "dc_passthrough_center_size runs after": "KPassthroughOps",
    "per-call operators on a real-interleaved": "KOpsInputs",
    "needs the model's learned": "KNoLayer",
}  # fmt: skip
ROUTES = ["LayerDc", "CallOps", "NoDc", "Both"]
B = (True, False)
#: (train_reverse_operators, cold_mri, envelope, projection, trust, step noise): each way the
#: per-call operators are or are not in the training forward.
OPS_CONFIGS = [(False, False, False, False, False, False), (True, True, True, False, False, False),
               (True, True, False, False, False, True), (True, False, True, False, False, False)]  # fmt: skip
OPS_CONFIGS_ALL = list(itertools.product(B, repeat=6))
X, Y, PRED = 7.0, 3.0, 7.0  # prediction, measurement (sentinels)
#: Namespaces of planted copies of reverse_training functions, which resolve their collaborators there.
EXTRA_NAMESPACES: list[dict] = []


def code_of(message: str) -> int:
    for phrase, why in MESSAGES.items():
        if phrase in message:
            return 1 + WHY.index(why)
    return 99


@contextmanager
def patched(module: Any, **attrs: Any):
    old = {k: getattr(module, k) for k in attrs}
    for k, v in attrs.items():
        setattr(module, k, v)
    try:
        yield
    finally:
        for k, v in old.items():
            setattr(module, k, v)


@contextmanager
def overridden(space: dict, **attrs: Any):
    old = {k: space[k] for k in attrs if k in space}
    space.update(attrs)
    try:
        yield
    finally:
        space.update(old)


class Layer:
    """A DC layer stub: counts calls and records what it was handed."""

    def __init__(self) -> None:
        self.calls, self.args = 0, None

    def __call__(self, x, measured, mask, **kw):
        self.calls, self.args = self.calls + 1, (measured, mask)
        return x


def operator_stub(cfg: tuple) -> SimpleNamespace:
    flag, cold, env, proj, trust, noise = cfg
    physics = ReversePhysics(
        decay_envelope="per_sample" if env else "off",
        projection="spirit" if proj else "none",
        dc_trust="fitted_decay" if trust else "measured",
    )
    return SimpleNamespace(
        _train_reverse_operators=flag, _sampler_name="cold_mri" if cold else "ddim",
        _reverse_physics=physics, _dc_method="hard", _sampler_sigma=0.1 if noise else 0.0,
    )  # fmt: skip


def ops_observation(cfg: tuple) -> int:
    return int(bool(reverse_training.operators_in_training(operator_stub(cfg))))


def forward_cases() -> list[tuple]:
    flags = itertools.product(B, B, B, B, B, B, B, B, B, B)
    return [
        (*f, c) for f in flags for c in range(len(OPS_CONFIGS))
    ]  # tr layer clip cons gdc meas mask shape cd pt, cfg


def forward_stub(case: tuple) -> tuple[SimpleNamespace, Layer | None]:
    tr, layer, clip, cons, _, _, _, _, cd, pt, cfg = case
    stub = operator_stub(OPS_CONFIGS[cfg])
    lay = Layer() if layer else None
    stub.__dict__.update(
        training=tr, consumes_measurement=cons, backbone_type="stub", dc_layer=lay,
        dc_method="hard", _output_kspace_clip_ratio=2.0 if clip else None,
        _reverse_clip_ratio=3.0 if cd else 2.0, _warned_measurement_batch=False,
        _dc_passthrough_size=1 if pt else None, _dc_noise_kwargs=lambda sigma, n: {},
        _sampling_steps=4, _sampler_kwargs=lambda *a: {}, last_clip_stats=None,
    )  # fmt: skip
    stub._assert_measurement_reaches_declared_mechanisms = MethodType(
        guards._assert_measurement_reaches_declared_mechanisms, stub
    )
    return stub, lay


def _apply_dc(stub, gdc, kw, x):
    return forward_dc.apply_dc(stub, gdc, kw, x)


def forward_observation(case: tuple, call=_apply_dc) -> int:
    """What ``call`` (``apply_dc`` or a path that ends in it) did on the stub the case builds."""
    gdc, meas, mask, shape_ok = case[4], case[5], case[6], case[7]
    stub, lay = forward_stub(case)
    x = torch.full((1, 2, 8, 8), X)
    kw: dict[str, Any] = {}
    if meas:
        kw["kspace_measured"] = torch.full((1, 2, 8, 8) if shape_ok else (1, 2, 8, 9), Y)
    if mask:
        kw["mask"] = torch.ones(1, 1, 8, 8)
    entered = []
    host = SimpleNamespace(_observed_support=lambda m, k, e: k, last_call_clip_stats=None)
    record = lambda host_, x_, *a, **k: entered.append(1) or x_  # noqa: E731
    stubs = {"_training_host": lambda g, k: host, "prepare_reverse": lambda *a, **k: None,
             "call_operators": record}  # fmt: skip
    with ExitStack() as stack:
        stack.enter_context(patched(reverse_training, **stubs))
        for space in EXTRA_NAMESPACES:
            stack.enter_context(overridden(space, **stubs))
        try:
            support, flag, out = call(stub, gdc, kw, x.clone())
        except Exception as err:  # a mutant that crashes disagrees too
            return code_of(str(err))
    route = ROUTES.index("Both" if lay and lay.calls and entered else "LayerDc" if lay and lay.calls
                         else "CallOps" if entered else "NoDc")  # fmt: skip
    passed = not torch.equal(out, x)
    big = {"kspace_measured": torch.full((2, 2, 8, 8), Y)} if meas else {}
    try:
        forward_clip.clip_and_return(stub, False, flag, support, big, x.clone(), None)
        clipped = False
    except ValueError:
        clipped = True  # the gate fired: the clip refuses a measurement of another batch
    return 100 + route * 8 + int(passed) * 4 + int(bool(flag)) * 2 + int(clipped)


def denoise_cases() -> list[tuple]:
    """The sampler's model call: (layer, clip, consumes, cd, pt, ops config), evaluation."""
    flags = itertools.product(B, B, B, B, B)
    return [(*f, c) for f in flags for c in range(len(OPS_CONFIGS))]


def _via_denoise(stub, gdc, kw, x):
    """``sampler_step.denoise`` for real; its model call is the real ``apply_dc`` on the stub."""
    box: dict[str, Any] = {}

    def model(xx, t, mask=None, acquired=None, **extra):
        flag = extra.pop("generator_dc", True)
        support, flag, out = forward_dc.apply_dc(stub, flag, {"mask": mask, **extra}, xx)
        box.update(support=support, flag=flag)
        return out

    model.consumes_measurement = stub.consumes_measurement
    sampler = SimpleNamespace(
        process=SimpleNamespace(forward_noise_sigma=0.0), acquirable_plane=lambda shape: None,
        model=model,
    )  # fmt: skip
    out = sampler_step.denoise(sampler, x, torch.zeros(1), torch.ones(1, 2, 8, 8))
    return box["support"], box["flag"], out


def denoise_observation(case: tuple) -> int:
    layer, clip, cons, cd, pt, cfg = case
    full = (False, layer, clip, cons, False, cons, True, True, cd, pt, cfg)
    return forward_observation(full, call=_via_denoise)


def entry_cases() -> list[tuple]:
    return list(itertools.product(B, B))  # generator_dc, the sampler owns DC


def entry_observation(case: tuple) -> int:
    """The ``generator_dc`` ``apply_dc`` receives from the real ``forward_inputs.forward``."""
    gdc, owns = case
    seen: list[bool] = []
    stub = SimpleNamespace(
        _sampler_owns_dc=owns, _current_smaps=None, _mask_scope_active=False,
        _current_contrast_idx=None, _current_reference=None, supports_repetition_fusion=False,
        in_channels=2, seat_plan=(), _backbone_reads_coil_maps=False,
        _backbone_reads_measurement=False, num_timesteps=4, _timestep_embedding_scale=1.0,
        contrast_conditioning="off", num_contrasts=0, set_current_smaps=lambda s: None,
        set_current_reference=lambda r: None,
    )  # fmt: skip
    x = torch.zeros(1, 2, 4, 4)
    stages = {
        "condition_and_run": lambda *a, **k: (1, 1, False, torch.zeros(1), x),
        "project_smaps": lambda *a, **k: (x, x),
        "apply_dc": lambda self, g, kw, xo: (seen.append(bool(g)), (None, g, xo))[1],
        "clip_and_return": lambda *a, **k: x,
    }
    with ExitStack() as stack:
        for name, fn in stages.items():
            module = {"apply_dc": forward_dc}.get(name)
            if module is None:
                module = (
                    forward_inputs.forward_conditioning
                    if name == "condition_and_run"
                    else (forward_inputs.forward_smaps if name == "project_smaps" else forward_clip)
                )
            stack.enter_context(patched(module, **{name: fn}))
        forward_inputs.forward(stub, x, torch.zeros(1), generator_dc=gdc)
    return int(seen[0])


def facts(case: tuple) -> tuple:
    tr, layer, clip, cons, gdc, meas, mask, shape_ok, cd, pt, cfg = case
    return (tr, layer, clip, cons, gdc, meas, mask, shape_ok, cd, pt, OPS_CONFIGS[cfg])


def sampler_cases() -> list[tuple]:
    methods = sorted({*VALID_DC_METHODS, DISABLED_DC_METHOD})
    return [(m, layer, unc) for m in methods for layer in B for unc in sorted(VALID_REVERSE_DC)]


def sampler_stub(method: str, layer: bool, unc: str) -> tuple[SimpleNamespace, Layer | None]:
    lay = Layer() if layer else None
    stub = SimpleNamespace(
        dc_method=method, physics=SimpleNamespace(reverse_dc=unc), sampler_sigma=0.0,
        integrity_check="off", _measurement_noise_sigma=None,
        model=SimpleNamespace(**({"dc_layer": lay} if lay else {})),
        denoise=lambda x, t, support: torch.full((1, 1, 1, 2), PRED),
    )  # fmt: skip
    stub._model_dc_layer = MethodType(sampler_step._model_dc_layer, stub)
    stub._dc_noise_kwargs = MethodType(sampler_step._dc_noise_kwargs, stub)
    return stub, lay


def sampler_observation(case: tuple, which: str) -> int:
    method, layer, unc = case
    stub, lay = sampler_stub(method, layer, unc)
    x0 = torch.full((1, 1, 1, 2), PRED)
    meas, mask = torch.full((1, 1, 1, 2), Y), torch.tensor([[[[1.0, 0.0]]]])
    try:
        if which == "p_sample":
            out = sampler_step.p_sample(stub, x0, torch.zeros(1), meas, mask, is_final=True)
        else:
            out = sampler_step._apply_observed_dc(stub, x0, meas, mask)
    except Exception as err:  # a mutant that crashes disagrees too
        return code_of(str(err)) if "learned" in str(err) else 99
    if lay and lay.calls:
        y, m = lay.args
        return 20 + 2 * int(not torch.equal(y, meas)) + int(m is not mask)
    if torch.equal(out, x0):
        return 0  # skipped
    at, elsewhere = (float(out[0, 0, 0, 0]), float(out[0, 0, 0, 1]))
    src = lambda v: 0 if v == Y else 1  # noqa: E731
    return 10 + 2 * src(at) + src(elsewhere)


def sampler_facts(case: tuple, which: str) -> tuple:
    method, layer, unc = case
    return (
        (unc == "unconstrained", method == "hard", layer)
        if which == "observed"
        else (method == "hard", layer)
    )


def b(x: bool) -> str:
    return "True{}" if x else "False{}"


def forward_call(f: tuple) -> str:
    tr, layer, clip, cons, gdc, meas, mask, shape_ok, cd, pt, cfg = f
    ops = "M.ops_in_training(" + ", ".join(b(v) for v in cfg) + ")"
    args = ", ".join([b(tr), b(layer), b(clip), b(cons), b(gdc), ops, b(meas), b(mask), b(shape_ok),
                      b(cd), b(pt)])  # fmt: skip
    return f"fwd(M.forward({args}))"


DEFS = (
    "def why(k: M.Why) -> U32:\n  match k:\n"
    + "".join(f"    case M.{w}{{}}:\n      {i + 1}\n" for i, w in enumerate(WHY))
    + "\ndef route(r: M.Route) -> U32:\n  match r:\n"
    + "".join(f"    case M.{r}{{}}:\n      {i * 8}\n" for i, r in enumerate(ROUTES))
    + "\ndef bit(x: Bool, n: U32) -> U32:\n  match x:\n    case True{}:\n      n\n    case False{}:\n      0\n"
    "\ndef fwd(f: M.Fwd) -> U32:\n  match f:\n    case M.Refused{+k}:\n      why(k)\n"
    "    case M.Ran{+r, +p, +fl, +c}:\n      U32.add(100, U32.add(route(r), U32.add(bit(p, 4), U32.add(bit(fl, 2), bit(c, 1)))))\n\n"
    "def src(s: M.Src) -> U32:\n  match s:\n    case M.Measurement{}:\n      0\n    case M.Prediction{}:\n      1\n\n"
    "def mk(m: M.Mk) -> U32:\n  match m:\n    case M.Acquired{}:\n      0\n    case M.Other{}:\n      1\n\n"
    "def sd(s: M.Sd) -> U32:\n  match s:\n    case M.Skipped{}:\n      0\n    case M.SRefused{+k}:\n      why(k)\n"
    "    case M.Pinned{+a, +e}:\n      U32.add(10, U32.add(U32.mul(2, src(a)), src(e)))\n"
    "    case M.Delegated{+y, +m}:\n      U32.add(20, U32.add(U32.mul(2, src(y)), mk(m)))\n\n"
)
