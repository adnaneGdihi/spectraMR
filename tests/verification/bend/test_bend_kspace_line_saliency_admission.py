"""The k-space line saliency launch and batch tables match the proven model.

The test classifies each argument itself (world size 0, 1, 2; forward kind incl. an unknown
one; phase_encode_axis None, -1, -2, 0, True; mask_line_dim None, -1, -2) and enumerates
four layered products of the launch facts (the gate rows, the sampler rows under every
forward kind, the axis rows, the tail rows) and every batch case. A launch verdict is
compared as (admitted, REASONS key); a batch verdict as both / drop-one only / refused-key.
"""

from __future__ import annotations

import itertools
from types import SimpleNamespace as Ns

import kspace_line_saliency_mutants as mutants
import pytest
from bend_toolchain import BEND_ROOT, bend_bool, cases_program, caught, mismatches, plant

from spectramr.infrastructure.training import kspace_line_saliency_admission as adm
from spectramr.infrastructure.training import kspace_line_saliency_settings as settings

pytestmark = pytest.mark.formal

MODEL = BEND_ROOT / "wire" / "kspace_line_saliency_admission" / "model.bend"
BOOL = [False, True]
FWDS = [*sorted(adm.FORWARD_KINDS), "ensemble_sampler"]
# (world, sanity, test, test_pass_infer, validate_only, forward, seam, ensemble, full_coil,
#  rung_on_ladder, kspace, axis, line_dim, multislice, adapters, recorrupted, coil_manifold,
#  compile)
# The passing seam, ensemble, full-coil, rung, k-space, axis and line-dim values.
OK = (True, False, False, True, True, -1, -1)


def _case(ws, sanity, test, tpi, vo, fwd, seam, ens, fcr, rung, ks, axis, line, tail):
    return (ws, sanity, test, tpi, vo, fwd, seam, ens, fcr, rung, ks, axis, line, *tail)


_CLEAN = (False,) * 5
LAUNCH = list(
    dict.fromkeys(
        [
            _case(ws, s, t, i, v, f, *OK, _CLEAN)
            for ws, s, t, i, v, f in itertools.product([0, 1, 2], BOOL, BOOL, BOOL, BOOL, FWDS)
        ]
        + [
            _case(1, False, True, False, False, f, se, en, fc, ru, ks, -1, -1, _CLEAN)
            for f, se, en, fc, ru, ks in itertools.product(FWDS, *[BOOL] * 5)
        ]
        + [
            _case(1, False, True, False, False, f, True, False, False, True, ks, ax, ln, _CLEAN)
            for f, ks, ax, ln in itertools.product(
                ["single", "sampler"], BOOL, [None, -1, -2, 0, True], [None, -1, -2]
            )
        ]
        + [
            _case(1, False, True, False, False, f, True, False, False, True, True, ax, ax, tail)
            for f, ax, tail in itertools.product(
                ["single", "sampler"], [-1, -2], itertools.product(BOOL, repeat=5)
            )
        ]
    )
)
BATCHES = list(itertools.product(BOOL, repeat=7))

LAUNCH_KEYS = [
    None, "world_size", "sanity_check", "no_test_set", "test_pass_infer", "multi_rank",
    "forward_unknown", "strategy_undeclared", "sampler_seam_absent", "ensemble",
    "full_coil_reference", "cascade_rung_off_ladder", "input_not_kspace", "axis_undeclared",
    "axis_invalid", "mask_direction_undeclared", "mask_not_on_pe_axis", "multislice",
    "adapters", "recorrupted_inference", "coil_manifold_projection", "compile",
]  # fmt: skip
BATCH_KEYS = ["mask_absent", "full_kspace_absent", "layout_mismatch", "not_a_line_mask",
              "rung_unusable", "nondeterministic"]  # fmt: skip
PARTIAL = "addone_reference_mismatch"
WORLD = {0: "M.WZero{}", 1: "M.WOne{}", 2: "M.WMany{}"}
FWD = {"undeclared": "M.Undeclared{}", "single": "M.Single{}", "sampler": "M.Sampler{}"}
AXIS = {None: "M.ANone{}", -1: "M.AM1{}", -2: "M.AM2{}"}
LINE = {None: "M.LNone{}", -1: "M.LM1{}", -2: "M.LM2{}"}


def _ctor(key: str | None) -> str:
    """The model's constructor for a REASONS key: ``mask_not_on_pe_axis`` -> MaskNotOnPeAxis."""
    return "Clear" if key is None else "".join(part.capitalize() for part in key.split("_"))


_b = bend_bool


def _launch_call(c) -> str:
    ws, sanity, test, tpi, vo, fwd, seam, ens, fcr, rung, ks, axis, line, *tail = c
    axis_ctor = "M.AxisOther{}" if isinstance(axis, bool) else AXIS.get(axis, "M.AxisOther{}")
    flags = ", ".join(map(_b, (sanity, test, tpi, vo)))
    sampler = ", ".join(map(_b, (seam, ens, fcr, rung, ks)))
    return (
        f"lout(M.decide({WORLD[ws]}, {flags}, {FWD.get(fwd, 'M.FwdOther{}')}, {sampler}, "
        f"{axis_ctor}, {LINE[line]}, {', '.join(map(_b, tail))}))"
    )


def _bend_program() -> str:
    whys = "".join(
        f"    case M.{n}{{}}:\n      {i}\n" for i, n in enumerate(map(_ctor, LAUNCH_KEYS))
    )
    bwhys = "".join(
        f"        case M.{n}{{}}:\n          {2 + i}\n"
        for i, n in enumerate(map(_ctor, BATCH_KEYS))
    )
    batches = [f"bout(M.batch({', '.join(map(_b, c))}))" for c in BATCHES]
    defs = (
        f"def why_index(w: M.Why) -> U32:\n  match w:\n{whys}\n"
        "def flag(b: Bool) -> U32:\n  match b:\n    case True{}:\n      1\n    case False{}:\n      0\n\n"
        "def lout(a: M.Adm) -> U32:\n  match a:\n    case M.Adm{+o, +w}:\n"
        "      U32.add(flag(o), U32.mul(2, why_index(w)))\n\n"
        "def bout(a: M.BAdm) -> U32:\n  match a:\n    case M.Both{}:\n      0\n"
        f"    case M.DropOnly{{}}:\n      1\n    case M.BRefused{{+w}}:\n      match w:\n{bwhys}"
    )
    return cases_program([*map(_launch_call, LAUNCH), *batches], defs=defs)


def _launch_code(v) -> int:
    assert v.reason == (None if v.key is None else adm.REASONS[v.key])
    return int(v.admitted) + 2 * LAUNCH_KEYS.index(v.key)


def _launch_python(c, decide=adm.kspace_line_saliency_admissibility) -> int:
    names = ["world_size", "sanity_check", "test_set_declared", "test_pass_infer", "validate_only",
             "forward_kind", "sampler_line_seam", "ensemble", "full_coil_reference",
             "cascade_rung_on_ladder", "loader_serves_kspace", "phase_encode_axis",
             "mask_line_dim", "multislice", "adapters", "recorrupted_inference",
             "coil_manifold_projection", "compile_"]  # fmt: skip
    return _launch_code(decide(**dict(zip(names, c, strict=True))))


def _batch_python(c, decide=adm.kspace_line_saliency_batch_admissibility) -> int:
    names = ["mask_present", "full_kspace_present", "layouts_match", "line_mask", "rung_usable",
             "deterministic", "reference_matches"]  # fmt: skip
    v = decide(**dict(zip(names, c, strict=True)))
    if v.admitted:
        return {None: 0, PARTIAL: 1}[v.key]
    return 2 + BATCH_KEYS.index(v.key)


@pytest.fixture(scope="module")
def bend_side(bend_cases) -> tuple[dict, dict]:
    codes = bend_cases("kspace_line_saliency", _bend_program(), model=MODEL)
    return dict(zip(LAUNCH, codes[: len(LAUNCH)], strict=True)), dict(
        zip(BATCHES, codes[len(LAUNCH) :], strict=True)
    )


def test_the_model_names_every_reason() -> None:
    assert set(LAUNCH_KEYS[1:]) | set(BATCH_KEYS) | {PARTIAL} == set(adm.REASONS)


def test_python_matches_the_proven_model(bend_side) -> None:
    launch, batch = bend_side
    bad = mismatches(launch, _launch_python, launch.values())
    bad += mismatches(batch, _batch_python, batch.values())
    assert not bad, (len(bad), bad[:5])


def test_cases_cover_every_route(bend_side) -> None:
    launch, batch = bend_side
    assert {c // 2 for c in launch.values()} == set(range(len(LAUNCH_KEYS)))
    assert set(batch.values()) == set(range(2 + len(BATCH_KEYS)))
    for fwd in ("single", "sampler"):
        assert {launch[c] % 2 for c in LAUNCH if c[5] == fwd} == {0, 1}, fwd


def _config(c) -> tuple[Ns, Ns, dict]:
    (
        ws,
        sanity,
        _test,
        tpi,
        vo,
        fwd,
        seam,
        ens,
        fcr,
        _rung,
        _ks,
        axis,
        line,
        ms,
        ad,
        rec,
        cmp,
        comp,
    ) = c
    config = Ns(
        data=Ns(
            acquisition=Ns(phase_encode_axis=axis),
            source=Ns(test_pass="infer" if tpi else "train_end"),
            coils=Ns(eval_keep=4, eval_keep_reference="full" if fcr else "kept"),
            multislice_enabled=ms,
        ),
        undersampling=Ns(mask_direction={None: None, -1: "x", -2: "y"}[line]),
        adapters=Ns(pre_model=ad, post_model=False, pre_loss_target=False),
        validation=Ns(
            scoring=Ns(recorrupted_inference=Ns() if rec else None, coil_manifold_projection=cmp),
            sampling=Ns(ensemble_samples=4 if ens else 1),
        ),
        logging=Ns(diagnostics=Ns(kspace_line_saliency=Ns(cascade_rung=None))),
        model=Ns(model_type="stub"),
        optimization=Ns(compile=Ns(enabled=comp)),
    )
    strategy = Ns(kspace_line_saliency_forward=fwd, kspace_line_saliency_sampler_seam=seam)
    return config, strategy, {"world_size": ws, "sanity_check": sanity, "validate_only": vo}


@pytest.fixture
def stub_facts(monkeypatch):
    """The adapter's fact helpers answer from the case; the adapter's own wiring is real."""
    from spectramr.config.schemas import model
    from spectramr.infrastructure.builders.directors import test_split
    from spectramr.infrastructure.training import embedding_rung
    from spectramr.infrastructure.training.utils import domain_inference

    def rung(config, declared, knob):
        if config.ladder_ok:
            return 2.0, "pinned"
        raise ValueError("off the ladder")

    monkeypatch.setattr(test_split, "declares_test_set", lambda config: config.test_ok)
    monkeypatch.setattr(domain_inference, "loader_serves_kspace", lambda config: config.ks_ok)
    monkeypatch.setattr(model, "is_kspace_cold_diffusion", lambda model_type: True)
    monkeypatch.setattr(embedding_rung, "pinned_rung", rung)


def _adapter_python(c, admission=settings.kspace_line_saliency_admission) -> int:
    config, strategy, kw = _config(c)
    config.test_ok, config.ks_ok, config.ladder_ok = c[2], c[10], c[9]
    return _launch_code(admission(config, strategy, **kw))


# Off a sampler the adapter blanks the sampler facts; the irrelevance law proves the model
# ignores them there, so the unblanked case is the oracle.
ADAPTER_CASES = [c for c in LAUNCH if c[5] in adm.FORWARD_KINDS and not isinstance(c[11], bool)]


def test_the_settings_adapter_matches_the_proven_model(bend_side, stub_facts) -> None:
    launch, _ = bend_side
    bad = [c for c in ADAPTER_CASES if _adapter_python(c) != launch[c]]
    assert not bad, (len(bad), bad[:5])


@pytest.mark.parametrize("name", sorted(mutants.LAUNCH))
def test_planted_launch_mutation_is_caught(name, bend_side) -> None:
    fn = plant(adm, *mutants.LAUNCH[name], "kspace_line_saliency_admissibility")
    assert caught(_launch_python, bend_side[0].items(), decide=fn), name


@pytest.mark.parametrize("name", sorted(mutants.BATCH))
def test_planted_batch_mutation_is_caught(name, bend_side) -> None:
    fn = plant(adm, *mutants.BATCH[name], "kspace_line_saliency_batch_admissibility")
    assert caught(_batch_python, bend_side[1].items(), decide=fn), name


@pytest.mark.parametrize("name", sorted(mutants.ADAPTER))
def test_planted_adapter_mutation_is_caught(name, bend_side, stub_facts) -> None:
    fn = plant(settings, *mutants.ADAPTER[name], "kspace_line_saliency_admission")
    launch = bend_side[0]
    assert caught(_adapter_python, ((c, launch[c]) for c in ADAPTER_CASES), admission=fn), name
