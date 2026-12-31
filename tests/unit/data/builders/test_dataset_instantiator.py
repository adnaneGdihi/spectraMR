"""Unit tests for DatasetInstantiator dispatch.

Regression cover for BD-003: an unknown ``dataset_type`` used to fall through
every named dispatch branch (m4raw, contrast_aware_paired, nifti/*,
preprocessed, synthetic, ..., image/folder) and silently land on the
FastMRI/Universal K-Space loader (step 9). A YAML typo or an unregistered new
type therefore produced wrong data loading with no error — a NN#3 / pitfall #9
silent fallback. The fix guards step 9 with an explicit ``_KSPACE_TYPES`` set
and raises ``ValueError`` for anything else.
"""

from pathlib import Path
from types import SimpleNamespace

import pytest

from spectramr.config.schemas.data import DataConfigSchema as _DataSchema
from spectramr.core.seeding import SeedPlan
from spectramr.data.builders.dataset_instantiator import DatasetInstantiator
from spectramr.data.staging.routes import has_manifest_roles
from tests.utils.data_config_stub import DataConfigStub as _Cfg
from tests.utils.plane_datasets import stub_dataset


def _stub_config(dataset_type: str) -> SimpleNamespace:
    """Minimal config stub touching only the attributes ``create_datasets``
    reads before reaching the step-9 dispatch guard."""
    return _Cfg(
        dataset_type=dataset_type,
        # has_manifest_roles → False (no manifest_roles attr present)
        index_path=None,
    )


def test_create_datasets_unknown_type_raises() -> None:
    """An unrecognised dataset_type must raise ValueError with the offending
    type name in the message — never silently fall through to FastMRI."""
    config = _stub_config("unknown_xyz")
    with pytest.raises(ValueError, match="unknown_xyz"):
        DatasetInstantiator.create_datasets(
            config,
            train_index=[],
            val_index=[],
            train_transforms=None,
            val_transforms=None, seed_plan=SeedPlan(master=0),
        )


def test_create_datasets_unknown_type_message_is_actionable() -> None:
    """The raised message must enumerate known types so a misconfigured YAML
    is fixable from the error alone."""
    config = _stub_config("kSpace")  # casing typo of a known type
    with pytest.raises(ValueError, match="is not recognised"):
        DatasetInstantiator.create_datasets(
            config,
            train_index=[],
            val_index=[],
            train_transforms=None,
            val_transforms=None, seed_plan=SeedPlan(master=0),
        )


# ── target_mode threading (M4Raw NEX averaging) ───────────────────────────────


class _StubDS:
    def __len__(self) -> int:
        return 0


def _make_root(path: Path) -> str:
    """A real (empty) store directory: the loader resolves declared roots and they must exist."""
    path.mkdir(parents=True, exist_ok=True)
    return str(path)


@pytest.fixture(autouse=True)
def _default_seed_plan(monkeypatch) -> None:
    """The M4Raw route requires a plan; a test that asserts the refusal sets None itself."""
    monkeypatch.setattr(DatasetInstantiator, "_seed_plan", SeedPlan(master=0), raising=False)


def _m4raw_cfg(**overrides) -> SimpleNamespace:
    # The two NEX defaults are sourced FROM the schema, never restated. A stub
    # that omits a field the schema declares is the `SimpleNamespace` trap that
    # kept `rule_spatial_rank` and the SFC wrapper green while both were dead
    # (PR #644): the stub agrees with whatever the reader asks for, so it can
    # certify a branch a real config can never take.
    base = {
        "kspace_percentile": 0.99,
        "normalize_kspace": True,
        "single_contrast": True,
        "log_scaling": False,
        "validation_split": 0,
        "target_mode": _DataSchema.model_fields["target_mode"].default,
        "val_target_mode": _DataSchema.model_fields["val_target_mode"].default,
        "r2r_alpha": _DataSchema.model_fields["r2r_alpha"].default,
        "r2r_covariance_source": _DataSchema.model_fields["r2r_covariance_source"].default,
        "r2r_split_angle_deg": _DataSchema.model_fields["r2r_split_angle_deg"].default,
        "r2r_whitening": _DataSchema.model_fields["r2r_whitening"].default,
        "emit_alternate_input": _DataSchema.model_fields["emit_alternate_input"].default,
        "emit_heldout_repetitions": _DataSchema.model_fields["emit_heldout_repetitions"].default,
        "n2n_pairing": _DataSchema.model_fields["n2n_pairing"].default,
        "nex_target_exclude_input": _DataSchema.model_fields["nex_target_exclude_input"].default,
        "nex_fallback": _DataSchema.model_fields["nex_fallback"].default,
        "nex_registration": _DataSchema.model_fields["nex_registration"].default,
        "input_repetition": _DataSchema.model_fields["input_repetition"].default,
        "use_repetitions": _DataSchema.model_fields["use_repetitions"].default,
        "slice_level_records": _DataSchema.model_fields["slice_level_records"].default,
        "nex_shift_root": _DataSchema.model_fields["nex_shift_root"].default,
        "nex_shifts_missing": _DataSchema.model_fields["nex_shifts_missing"].default,
        "coil_maps_root": _DataSchema.model_fields["coil_maps_root"].default,
        "coil_maps_missing": _DataSchema.model_fields["coil_maps_missing"].default,
        "coil_maps_recipe": _DataSchema.model_fields["coil_maps_recipe"].default,
        "coil_maps_acs_size": _DataSchema.model_fields["coil_maps_acs_size"].default,
        "noise_fit_support_policy": _DataSchema.model_fields["noise_fit_support_policy"].default,
        "noise_covariance_root": _DataSchema.model_fields["noise_covariance_root"].default,
        "noise_covariance_missing": _DataSchema.model_fields["noise_covariance_missing"].default,
        "staging": _DataSchema.model_fields["staging"].default_factory(),
    }
    base.update(overrides)
    return _Cfg(**base)


def _capture_m4raw(monkeypatch) -> dict:

    cap: dict = {}
    stub_dataset(monkeypatch, "M4RawRepetitionDataset", lambda _h5, **kw: (cap.update(kw), _StubDS())[1])
    return cap


def test_m4raw_threads_target_mode(monkeypatch) -> None:
    cap = _capture_m4raw(monkeypatch)
    DatasetInstantiator._create_m4raw_repetition(
        _m4raw_cfg(target_mode="phase_aligned_mean"),
        [{"primary_path": "/x/a.h5"}],
        [{"primary_path": "/x/b.h5"}],
        None,
        None,
    )
    assert cap["target_mode"] == "phase_aligned_mean"


def test_m4raw_threads_the_schema_default_when_the_arm_is_silent(monkeypatch) -> None:
    """An arm that declares nothing gets the SCHEMA default, read from the schema.

    This replaces a test that passed a stub with no ``target_mode`` attribute at
    all and asserted the reader's ``getattr(..., "complex_mean")`` fallback. That
    fallback is unreachable in production -- ``target_mode`` is a declared field,
    so every real ``DataConfigSchema`` has it -- which made the test pin a branch
    only a test double could take. Worse, the fallback restated ``complex_mean``
    as a literal, so a future schema default change would have left the reader
    silently disagreeing with the schema.
    """
    cap = _capture_m4raw(monkeypatch)
    DatasetInstantiator._create_m4raw_repetition(
        _m4raw_cfg(),  # declares neither NEX knob -> schema defaults
        [{"primary_path": "/x/a.h5"}],
        [{"primary_path": "/x/b.h5"}],
        None,
        None,
    )
    assert cap["target_mode"] == _DataSchema.model_fields["target_mode"].default
    assert cap["target_mode"] == "complex_mean"  # anti-vacuity: pin today's value


def test_m4raw_threads_nex_target_exclude_input(monkeypatch) -> None:
    """The leave-one-out NEX flag reaches the dataset, not just the schema."""
    cap = _capture_m4raw(monkeypatch)
    DatasetInstantiator._create_m4raw_repetition(
        _m4raw_cfg(nex_target_exclude_input=True),
        [{"primary_path": "/x/a.h5"}],
        [{"primary_path": "/x/b.h5"}],
        None,
        None,
    )
    assert cap["nex_target_exclude_input"] is True


@pytest.mark.parametrize("axis", [-1, -2, None])
def test_m4raw_threads_the_declared_phase_encode_axis(monkeypatch, axis) -> None:
    """``data.acquisition.phase_encode_axis`` orients the acquired-support field."""
    from spectramr.config.schemas.data_acquisition import DataAcquisitionSchema

    acquisition = (
        None if axis is None else DataAcquisitionSchema(phase_encode_axis=axis, acquired_pe_lines=195)
    )
    cap = _capture_m4raw(monkeypatch)
    DatasetInstantiator._create_m4raw_repetition(
        _m4raw_cfg(acquisition=acquisition),
        [{"primary_path": "/x/a.h5"}],
        [{"primary_path": "/x/b.h5"}],
        None,
        None,
    )
    assert cap["phase_encode_axis"] == axis


def test_m4raw_threads_nex_fallback(monkeypatch) -> None:
    """The leave-one-out fallback policy reaches the dataset (cohort review T0.1)."""
    cap = _capture_m4raw(monkeypatch)
    DatasetInstantiator._create_m4raw_repetition(
        _m4raw_cfg(nex_target_exclude_input=True, nex_fallback="all_reps"),
        [{"primary_path": "/x/a.h5"}],
        [{"primary_path": "/x/b.h5"}],
        None,
        None,
    )
    assert cap["nex_fallback"] == "all_reps"


def test_m4raw_threads_nex_registration(monkeypatch) -> None:
    """Repetition registration reaches both splits' datasets (#2849)."""
    cap = _capture_m4raw(monkeypatch)
    DatasetInstantiator._create_m4raw_repetition(
        _m4raw_cfg(nex_registration="translation"),
        [{"primary_path": "/x/a.h5"}],
        [{"primary_path": "/x/b.h5"}],
        None,
        None,
    )
    assert cap["nex_registration"] == "translation"


def test_m4raw_threads_slice_level_records(monkeypatch) -> None:
    """The slice-level index knob reaches the dataset (#1757)."""
    cap = _capture_m4raw(monkeypatch)
    DatasetInstantiator._create_m4raw_repetition(
        _m4raw_cfg(slice_level_records=True),
        [{"primary_path": "/x/a.h5"}],
        [{"primary_path": "/x/b.h5"}],
        None,
        None,
    )
    assert cap["slice_level_records"] is True


def test_m4raw_slice_level_records_reaches_both_splits(monkeypatch) -> None:
    """Validation is indexed like training: one record per slice on both, so the
    k-space scale is per slice on both and the val rows keep their slice keys
    (#2673). A split left on groups would grade on a per-volume scale."""

    calls: list[dict] = []
    stub_dataset(monkeypatch, "M4RawRepetitionDataset", lambda _h5, **kw: (calls.append(kw), _StubDS())[1])
    DatasetInstantiator._create_m4raw_repetition(
        _m4raw_cfg(slice_level_records=True),
        [{"primary_path": "/x/a.h5"}],
        [{"primary_path": "/x/b.h5"}],
        None,
        None,
    )
    assert [kw["slice_level_records"] for kw in calls] == [True, True]


def test_m4raw_slice_level_records_defaults_off_from_the_schema(monkeypatch) -> None:
    """An arm that says nothing keeps the per-group index: the value threaded
    is the schema default, read from the schema."""
    cap = _capture_m4raw(monkeypatch)
    DatasetInstantiator._create_m4raw_repetition(
        _m4raw_cfg(),
        [{"primary_path": "/x/a.h5"}],
        [{"primary_path": "/x/b.h5"}],
        None,
        None,
    )
    assert cap["slice_level_records"] == _DataSchema.model_fields["slice_level_records"].default
    assert cap["slice_level_records"] is False  # anti-vacuity: pin today's value


def test_m4raw_use_repetitions_none_means_the_route_default_true(monkeypatch) -> None:
    """The schema default is None ("the route decides"); on the m4raw route that
    is True. This pins the zero-behaviour-change contract for the 46 corpus arms
    that never declare the knob: before the wiring the literal was ``True``."""
    cap = _capture_m4raw(monkeypatch)
    DatasetInstantiator._create_m4raw_repetition(
        _m4raw_cfg(),  # use_repetitions absent -> schema default None
        [{"primary_path": "/x/a.h5"}],
        [{"primary_path": "/x/b.h5"}],
        None,
        None,
    )
    assert _DataSchema.model_fields["use_repetitions"].default is None  # anti-vacuity
    assert cap["use_repetitions"] is True


@pytest.mark.parametrize("declared", [True, False])
def test_m4raw_honours_an_explicit_use_repetitions(monkeypatch, declared) -> None:
    """An explicit value is read, not overwritten by the old literal (#668)."""
    cap = _capture_m4raw(monkeypatch)
    DatasetInstantiator._create_m4raw_repetition(
        _m4raw_cfg(use_repetitions=declared),
        [{"primary_path": "/x/a.h5"}],
        [{"primary_path": "/x/b.h5"}],
        None,
        None,
    )
    assert cap["use_repetitions"] is declared


@pytest.mark.parametrize(
    "missing",
    [
        "target_mode",
        "val_target_mode",
        "nex_target_exclude_input",
        "nex_fallback",
        "nex_registration",
        "use_repetitions",
    ],
)
def test_m4raw_nex_knob_missing_from_receiver_fails_loud(monkeypatch, missing) -> None:
    """A receiver without the field must RAISE, never resolve to a default.

    The reader used to be ``getattr(config, "target_mode", "complex_mean")``. If a
    later phase decomposes these leaves into a sub-block (``data.nex.*``), that
    form hands back ``complex_mean`` -- which ``.claude/rules/data.md`` documents
    as destructive for M4Raw, because complex-averaging phase-incoherent
    repetitions cancels signal rather than averaging it. The run would train, and
    smoke-pass, against a corrupted reference. This is the same silent-reader
    shape that killed ``rule_spatial_rank`` and the SFC wrapper on this branch;
    the guard is that the attribute read now raises instead.
    """
    _capture_m4raw(monkeypatch)
    cfg = _m4raw_cfg()
    delattr(cfg, missing)
    with pytest.raises(AttributeError, match=missing):
        DatasetInstantiator._create_m4raw_repetition(
            cfg,
            [{"primary_path": "/x/a.h5"}],
            [{"primary_path": "/x/b.h5"}],
            None,
            None,
        )


def _capture_m4raw_both(monkeypatch) -> list[dict]:
    """Record BOTH constructions, in order: train first, val second.

    ``_capture_m4raw`` keeps only the last kwargs, so it cannot see the two
    splits diverging -- which is exactly what ``val_target_mode`` does.
    """

    calls: list[dict] = []
    stub_dataset(monkeypatch, "M4RawRepetitionDataset", lambda _h5, **kw: (calls.append(kw), _StubDS())[1])
    return calls


def test_m4raw_does_not_pass_the_strategy_owned_split_knobs(monkeypatch) -> None:
    """NoiseToNoiseStrategy reads ``r2r_alpha`` / ``r2r_split_angle_deg`` from config; the loader takes neither."""
    calls = _capture_m4raw_both(monkeypatch)
    DatasetInstantiator._create_m4raw_repetition(
        _m4raw_cfg(target_mode="r2r", r2r_alpha=0.25, val_target_mode="phase_aligned_mean"),
        [{"primary_path": "/x/a.h5"}],
        [{"primary_path": "/x/b.h5"}],
        None,
        None,
    )
    assert len(calls) == 2
    assert all("r2r_alpha" not in kw and "r2r_split_angle_deg" not in kw for kw in calls)


def test_val_target_mode_reaches_the_val_split_only(monkeypatch) -> None:
    """The training split trains on r2r; the validation split scores against NEX.

    This is the whole point of the knob. An r2r validation target is redrawn
    every ``__getitem__``, so validating against it scores the noise draw and
    ``track_best_metric`` keeps the luckiest epoch. If this forward were dropped
    the run would still train, still log a falling loss, and still write
    checkpoints -- picked on noise. Nothing downstream raises.
    """
    calls = _capture_m4raw_both(monkeypatch)
    DatasetInstantiator._create_m4raw_repetition(
        _m4raw_cfg(target_mode="r2r", val_target_mode="phase_aligned_mean"),
        [{"primary_path": "/x/a.h5"}],
        [{"primary_path": "/x/b.h5"}],
        None,
        None,
    )
    assert len(calls) == 2, "expected one train and one val construction"
    train_kw, val_kw = calls
    assert train_kw["target_mode"] == "r2r"
    assert val_kw["target_mode"] == "phase_aligned_mean"


def test_registration_reaches_only_the_split_that_averages(monkeypatch, tmp_path) -> None:
    """The n2n r2r arms register their NEX reference; the r2r training split has one repetition.

    Handing it the registration too made the dataset refuse it, so 10 of the 12 arms
    could not build their loaders (cluster profile array, 2026-10-21).
    """
    calls = _capture_m4raw_both(monkeypatch)
    DatasetInstantiator._create_m4raw_repetition(
        _m4raw_cfg(
            target_mode="r2r",
            val_target_mode="phase_aligned_mean",
            nex_registration="translation",
            nex_shift_root=_make_root(tmp_path / "shifts"),
        ),
        [{"primary_path": "/x/a.h5"}],
        [{"primary_path": "/x/b.h5"}],
        None,
        None,
    )
    train_kw, val_kw = calls
    assert (train_kw["nex_registration"], train_kw["nex_shift_root"]) == ("none", None)
    assert val_kw["nex_registration"] == "translation"
    assert val_kw["nex_shift_root"] is not None


def test_registration_skips_a_same_repetition_training_split(monkeypatch, tmp_path) -> None:
    """The target is the input repetition itself, so only the rep_pair reference registers."""
    calls = _capture_m4raw_both(monkeypatch)
    DatasetInstantiator._create_m4raw_repetition(
        _m4raw_cfg(
            target_mode="same_repetition",
            val_target_mode="rep_pair",
            nex_target_exclude_input=True,
            nex_registration="translation",
            nex_shift_root=_make_root(tmp_path / "shifts"),
        ),
        [{"primary_path": "/x/a.h5"}],
        [{"primary_path": "/x/b.h5"}],
        None,
        None,
    )
    train_kw, val_kw = calls
    assert (train_kw["nex_registration"], train_kw["nex_shift_root"]) == ("none", None)
    assert val_kw["nex_registration"] == "translation"


def test_registration_still_reaches_an_averaging_training_split(monkeypatch) -> None:
    calls = _capture_m4raw_both(monkeypatch)
    DatasetInstantiator._create_m4raw_repetition(
        _m4raw_cfg(target_mode="rep_pair", nex_registration="translation"),
        [{"primary_path": "/x/a.h5"}],
        [{"primary_path": "/x/b.h5"}],
        None,
        None,
    )
    assert [kw["nex_registration"] for kw in calls] == ["translation", "translation"]


def test_val_target_mode_none_serves_the_training_mode_to_both_splits(monkeypatch) -> None:
    """The default must not silently change what every existing arm validates on.

    111 M4Raw arms declare ``target_mode`` and none declares the new knob, so
    ``None`` has to mean exactly "what it did before".
    """
    calls = _capture_m4raw_both(monkeypatch)
    DatasetInstantiator._create_m4raw_repetition(
        _m4raw_cfg(target_mode="phase_aligned_mean"),  # val_target_mode -> schema default
        [{"primary_path": "/x/a.h5"}],
        [{"primary_path": "/x/b.h5"}],
        None,
        None,
    )
    assert len(calls) == 2
    train_kw, val_kw = calls
    assert train_kw["target_mode"] == "phase_aligned_mean"
    assert val_kw["target_mode"] == "phase_aligned_mean"
    assert _DataSchema.model_fields["val_target_mode"].default is None  # anti-vacuity


@pytest.mark.parametrize(
    ("knob", "value"),
    [
        ("r2r_whitening", "self_calibrated"),
        ("emit_alternate_input", True),
    ],
)
def test_m4raw_threads_the_split_and_alternate_knobs_to_both_splits(
    monkeypatch, knob, value
) -> None:
    """A declared value that stopped at the instantiator would leave the YAML lying."""
    calls = _capture_m4raw_both(monkeypatch)
    DatasetInstantiator._create_m4raw_repetition(
        _m4raw_cfg(**{knob: value}),
        [{"primary_path": "/x/a.h5"}],
        [{"primary_path": "/x/b.h5"}],
        None,
        None,
    )
    assert [kw[knob] for kw in calls] == [value, value]
    assert value != _DataSchema.model_fields[knob].default  # anti-vacuity


def test_input_repetition_reaches_the_training_split_only(monkeypatch) -> None:
    """Validation serves repetition 0 whatever the arm declares, so its scores stay
    comparable; the guarantee is the literal at the val call site, not the YAML."""
    calls = _capture_m4raw_both(monkeypatch)
    DatasetInstantiator._create_m4raw_repetition(
        _m4raw_cfg(target_mode="phase_aligned_mean", input_repetition="random"),
        [{"primary_path": "/x/a.h5"}],
        [{"primary_path": "/x/b.h5"}],
        None,
        None,
    )
    assert [kw["input_repetition"] for kw in calls] == ["random", "first"]


def test_heldout_repetitions_reach_the_validation_split_only(monkeypatch) -> None:
    """The judge scores the validation pass; a training split never serves them."""
    calls = _capture_m4raw_both(monkeypatch)
    DatasetInstantiator._create_m4raw_repetition(
        _m4raw_cfg(target_mode="rep_pair", emit_heldout_repetitions=True),
        [{"primary_path": "/x/a.h5"}],
        [{"primary_path": "/x/b.h5"}],
        None,
        None,
    )
    assert calls[0].get("emit_heldout_repetitions") in (None, False)
    assert calls[1]["emit_heldout_repetitions"] is True


def test_n2n_pairing_reaches_the_training_split_only(monkeypatch) -> None:
    """Validation scores against val_target_mode, so its split never serves a stack."""
    calls = _capture_m4raw_both(monkeypatch)
    DatasetInstantiator._create_m4raw_repetition(
        _m4raw_cfg(target_mode="rep_pair", n2n_pairing="random_pair"),
        [{"primary_path": "/x/a.h5"}],
        [{"primary_path": "/x/b.h5"}],
        None,
        None,
    )
    assert calls[0]["n2n_pairing"] == "random_pair"
    assert "n2n_pairing" not in calls[1] or calls[1]["n2n_pairing"] is None


def test_input_repetition_default_is_first_on_both_splits(monkeypatch) -> None:
    calls = _capture_m4raw_both(monkeypatch)
    DatasetInstantiator._create_m4raw_repetition(
        _m4raw_cfg(), [{"primary_path": "/x/a.h5"}], [{"primary_path": "/x/b.h5"}], None, None
    )
    assert [kw["input_repetition"] for kw in calls] == ["first", "first"]
    assert _DataSchema.model_fields["input_repetition"].default == "first"  # anti-vacuity


def test_input_repetition_missing_from_receiver_fails_loud(monkeypatch) -> None:
    _capture_m4raw(monkeypatch)
    cfg = _m4raw_cfg()
    delattr(cfg, "input_repetition")
    with pytest.raises(AttributeError, match="input_repetition"):
        DatasetInstantiator._create_m4raw_repetition(
            cfg, [{"primary_path": "/x/a.h5"}], [{"primary_path": "/x/b.h5"}], None, None
        )


def test_the_m4raw_stub_declares_every_nex_field_the_schema_declares() -> None:
    """The stub must not omit a field a real config always carries (anti-F16).

    Without this, ``_m4raw_cfg`` could drift back to omitting a NEX knob and the
    threading tests above would certify a code path production cannot reach.
    """
    cfg = _m4raw_cfg()
    for field in (
        "target_mode",
        "val_target_mode",
        "r2r_alpha",
        "r2r_covariance_source",
        "r2r_split_angle_deg",
        "r2r_whitening",
        "emit_alternate_input",
        "emit_heldout_repetitions",
        "nex_target_exclude_input",
        "input_repetition",
    ):
        assert field in _DataSchema.model_fields, f"{field} left the schema"
        assert hasattr(cfg, field), (
            f"the m4raw stub omits `{field}`, which DataConfigSchema declares -- "
            "a stub that is missing a real field lets a dead branch test green"
        )


# ── spec E2: bart_kspace dispatch ─────────────────────────────────────────────


def _write_bart(directory, name, arr):
    import numpy as np

    dims = list(arr.shape)
    (directory / f"{name}.hdr").write_text("# Dimensions\n" + " ".join(str(d) for d in dims) + "\n")
    arr.astype(np.complex64).flatten(order="F").tofile(directory / f"{name}.cfl")


def test_bart_kspace_requires_enabled() -> None:
    """dataset_type='bart_kspace' with data.bart.enabled=False must raise."""
    config = _Cfg(
        dataset_type="bart_kspace",
        index_path=None,
        bart=SimpleNamespace(enabled=False),
    )
    with pytest.raises(ValueError, match=r"data\.bart\.enabled"):
        DatasetInstantiator.create_datasets(
            config,
            train_index=[],
            val_index=[],
            train_transforms=None,
            val_transforms=None, seed_plan=SeedPlan(master=0),
        )


def test_bart_kspace_builds_train_val_datasets(tmp_path) -> None:
    """A valid bart config + on-disk .cfl/.hdr yields two BartKspaceDataset."""
    import numpy as np

    from spectramr.config.schemas.data import BartConfigSchema
    from spectramr.data.plane.datasets import BartKspaceDataset

    for name in ("a", "b"):
        _write_bart(tmp_path, name, np.ones((4, 4, 1), dtype=np.complex64))

    config = _Cfg(
        dataset_type="bart_kspace",
        index_path=None,
        data_root=str(tmp_path),
        split_strategy="random",
        validation_split=0.5,
        bart=BartConfigSchema(
            enabled=True,
            bart_dim_map={"readout": 0, "phase": 1, "coil": 2},
            sampling="cartesian",
        ),
    )
    train_ds, val_ds = DatasetInstantiator.create_datasets(
        config,
        train_index=[],
        val_index=[],
        train_transforms=None,
        val_transforms=None, seed_plan=SeedPlan(master=0),
    )
    assert isinstance(train_ds, BartKspaceDataset)
    assert isinstance(val_ds, BartKspaceDataset)
    assert len(train_ds) >= 1 and len(val_ds) >= 1


def test_bart_kspace_opens_the_files_of_a_relative_root(tmp_path, monkeypatch) -> None:
    """A relative ``data.source.root`` keeps its declaration and the reader still opens its files,
    whatever the working directory is when they are opened."""
    import numpy as np

    from spectramr.config.schemas.data import BartConfigSchema, DataSourceConfigSchema
    from spectramr.data.plane.datasets import BartKspaceDataset

    (tmp_path / "rel").mkdir()
    for name in ("a", "b"):
        _write_bart(tmp_path / "rel", name, np.ones((4, 4, 1), dtype=np.complex64))
    monkeypatch.delenv("SPECTRAMR_ROOT", raising=False)
    monkeypatch.delenv("SPECTRAMR_LEGACY_CLUSTER_PREFIX", raising=False)
    monkeypatch.chdir(tmp_path)
    root = DataSourceConfigSchema(root="rel").root
    assert (root.declared, root.base) == ("rel", "cwd")
    monkeypatch.chdir(tmp_path.parent)

    config = _Cfg(
        dataset_type="bart_kspace",
        index_path=None,
        data_root=root,
        split_strategy="random",
        validation_split=0.5,
        bart=BartConfigSchema(
            enabled=True,
            bart_dim_map={"readout": 0, "phase": 1, "coil": 2},
            sampling="cartesian",
        ),
    )
    train_ds, val_ds = DatasetInstantiator.create_datasets(
        config, train_index=[], val_index=[], train_transforms=None, val_transforms=None, seed_plan=SeedPlan(master=0)
    )
    assert isinstance(train_ds, BartKspaceDataset) and isinstance(val_ds, BartKspaceDataset)
    assert len(train_ds) + len(val_ds) == 2
    assert train_ds[0] is not None


def test_bart_kspace_manifest_branch_honors_file_pattern(tmp_path) -> None:
    """F3: ``dataset_type='bart_kspace'`` with ``index_path`` + ``bart.file_pattern``
    loads ONLY the matching arrays from the manifest, not the radial siblings."""
    from pathlib import Path

    import numpy as np

    from spectramr.config.schemas.data import BartConfigSchema

    root = tmp_path / "raw"
    root.mkdir()
    for name in ("scan_05_kspace", "scan_05_b1map", "scan_06_b1map"):
        _write_bart(root, name, np.ones((4, 4, 1), dtype=np.complex64))

    from tests.utils.manifest_v1 import build_profile_manifest

    mf = build_profile_manifest(root, "bart_cfl", tmp_path / "demo.json")

    config = _Cfg(
        dataset_type="bart_kspace",
        index_path=str(mf),
        data_root=str(root),
        split_strategy="random",
        validation_split=0.5,
        bart=BartConfigSchema(
            enabled=True,
            bart_dim_map={"readout": 0, "phase": 1, "coil": 2},
            sampling="cartesian",
            file_pattern="b1map",
        ),
    )
    train_ds, val_ds = DatasetInstantiator.create_datasets(
        config,
        train_index=[],
        val_index=[],
        train_transforms=None,
        val_transforms=None, seed_plan=SeedPlan(master=0),
    )
    # index records are dicts {"path", "shape"} (F5); read the path back
    combined = [r["path"] for r in (list(train_ds.index) + list(val_ds.index))]
    assert combined, "filtered index is empty"
    assert all("b1map" in Path(p).stem for p in combined)
    assert all("kspace" not in Path(p).stem for p in combined)


# ── spec E5: bids_paired dispatch ─────────────────────────────────────────────


def test_bids_paired_requires_enabled() -> None:
    """dataset_type='bids_paired' with data.bids_paired.enabled=False must raise."""
    config = _Cfg(
        dataset_type="bids_paired",
        index_path=None,
        bids_paired=SimpleNamespace(enabled=False),
    )
    with pytest.raises(ValueError, match=r"data\.bids_paired\.enabled"):
        DatasetInstantiator.create_datasets(
            config,
            train_index=[],
            val_index=[],
            train_transforms=None,
            val_transforms=None, seed_plan=SeedPlan(master=0),
        )


def test_png_paired_requires_enabled() -> None:
    """dataset_type='png_paired' with data.png_paired.enabled=False must raise."""
    config = _Cfg(
        dataset_type="png_paired",
        num_virtual_coils=4,
        index_path=None,
        png_paired=SimpleNamespace(enabled=False),
    )
    with pytest.raises(ValueError, match=r"data\.png_paired\.enabled"):
        DatasetInstantiator.create_datasets(
            config,
            train_index=[],
            val_index=[],
            train_transforms=None,
            val_transforms=None, seed_plan=SeedPlan(master=0),
        )


# ──────────────────────────────────────────────────────────────────────
# bidirectional_mode for paired NIfTI (2026-06-22 inert-knob fix)
# ──────────────────────────────────────────────────────────────────────
#
# The paired manifest stores primary_path=ULF, target_path=HF. ``hf_to_ulf`` is
# a genuine HF→ULF translation direction (swap both arms); ``hf_to_hf`` is the
# stage-1 autoencode mode (drop the ULF arm so target≡input=HF). That knob was
# only honored by ``contrast_aware_paired``; ``nifti_paired`` ignored it, so a
# stage-1 VAE silently trained ULF→HF. These pin the swap + autoencode rewrites.


def test_swap_paired_arms_swaps_primary_and_target() -> None:
    idx = [
        {
            "primary_path": "/d/sub_ulf.nii",
            "target_path": "/d/sub_hf.nii",
            "file_id": "sub",
        }
    ]
    out = DatasetInstantiator._swap_paired_arms(idx)
    assert out[0]["primary_path"] == "/d/sub_hf.nii"  # input arm ← HF
    assert out[0]["target_path"] == "/d/sub_ulf.nii"  # target arm ← ULF
    # original is not mutated (shallow copy)
    assert idx[0]["primary_path"] == "/d/sub_ulf.nii"


def test_swap_paired_arms_swaps_field_and_contrast_labels() -> None:
    idx = [
        {
            "primary_path": "u",
            "target_path": "h",
            "input_field": 0.064,
            "target_field": 3.0,
            "input_contrast": "ulf_FLAIR",
            "target_contrast": "hf_FLAIR",
        }
    ]
    out = DatasetInstantiator._swap_paired_arms(idx)
    assert out[0]["input_field"] == 3.0 and out[0]["target_field"] == 0.064
    assert out[0]["input_contrast"] == "hf_FLAIR"
    assert out[0]["target_contrast"] == "ulf_FLAIR"


def test_swap_paired_arms_missing_target_raises() -> None:
    """Fail loud (#9/#15) rather than silently no-op the knob."""
    with pytest.raises(ValueError, match="requires every paired record"):
        DatasetInstantiator._swap_paired_arms([{"primary_path": "u", "file_id": "x"}])


def _capture_universal(monkeypatch):
    """Patch UniversalMRIDataset in the instantiator module to capture the
    index it is handed (avoids real NIfTI IO)."""
    captured = {}

    class _Capture:
        def __init__(self, index, **kwargs):
            captured.setdefault("indices", []).append(index)
            captured.setdefault("kwargs", []).append(kwargs)


    stub_dataset(monkeypatch, "UniversalMRIDataset", _Capture)
    return captured


# ── multi_contrast → contrast_idx wiring (de-facade the FiLM path, 2026-07-08) ─
# The nifti_paired ULF→HF arms carry a per-arm data.multi_contrast.contrast_map,
# but the instantiator never threaded it into UniversalMRIDataset — so no
# contrast_idx was emitted and every FiLM / contrast-guidance arm silently
# conditioned on contrast 0 (pitfall #16). These pin the wiring: an enabled block
# forwards the map; a disabled / absent block forwards None (contrast-agnostic
# arms — ulf_physics, unpaired_ulf — are untouched, no crash on their T1w/ADC).


def test_create_nifti_universal_threads_contrast_map_when_enabled(monkeypatch):
    captured = _capture_universal(monkeypatch)
    cfg = _Cfg(
        dataset_type="nifti_paired",
        multi_contrast=SimpleNamespace(enabled=True, contrast_map={"T1w": 0, "T2w": 1, "FLAIR": 2}),
    )
    idx = [
        {
            "primary_path": "/d/ulf.nii",
            "target_path": "/d/hf.nii",
            "file_id": "s",
            "contrast": "T2w",
        }
    ]
    DatasetInstantiator._create_nifti_universal(cfg, idx, idx, None, None)
    for kw in captured["kwargs"]:
        assert kw["contrast_map"] == {"T1w": 0, "T2w": 1, "FLAIR": 2}


def test_create_nifti_universal_no_contrast_map_when_disabled(monkeypatch):
    captured = _capture_universal(monkeypatch)
    cfg = _Cfg(
        dataset_type="nifti_paired",
        multi_contrast=SimpleNamespace(
            enabled=False, contrast_map={"T1w": 0, "T2w": 1, "FLAIR": 2}
        ),
    )
    idx = [{"primary_path": "/d/ulf.nii", "target_path": "/d/hf.nii", "file_id": "s"}]
    DatasetInstantiator._create_nifti_universal(cfg, idx, idx, None, None)
    for kw in captured["kwargs"]:
        assert kw.get("contrast_map") is None


def test_create_nifti_universal_no_contrast_map_when_block_absent(monkeypatch):
    captured = _capture_universal(monkeypatch)
    cfg = _Cfg(dataset_type="nifti_paired")  # no multi_contrast at all
    idx = [{"primary_path": "/d/ulf.nii", "target_path": "/d/hf.nii", "file_id": "s"}]
    DatasetInstantiator._create_nifti_universal(cfg, idx, idx, None, None)
    for kw in captured["kwargs"]:
        assert kw.get("contrast_map") is None


# ── mrixfields_target_field → field_strength_target wiring (unblock the ─────────
# field-conditioned ULF→HF task2 strategies on the paired-ULF dataset, 2026-07-08).
# ulf_dps / monotone_field / field_conditioned_inr / generative_refiner /
# ulf_redegrad_tta read batch['field_strength_target'] directly and RAISE on its
# absence; nifti_paired never emitted it. The paired ULF task is a fixed 64mT→3T
# translation, so the target field is the config constant data.mrixfields_target_field.
# These pin the wiring: value forwarded when the knob is set + exposed; None (no
# stamp) when the knob is unset (field-agnostic arms) or exposure is off.


def test_create_nifti_universal_threads_target_field_when_set(monkeypatch):
    captured = _capture_universal(monkeypatch)
    cfg = _Cfg(
        dataset_type="nifti_paired",
        mrixfields_target_field=3.0,
        expose_field_strength_target=True,
    )
    idx = [{"primary_path": "/d/ulf.nii", "target_path": "/d/hf.nii", "file_id": "s"}]
    DatasetInstantiator._create_nifti_universal(cfg, idx, idx, None, None)
    for kw in captured["kwargs"]:
        assert kw["target_field_strength"] == 3.0


def test_create_nifti_universal_no_target_field_when_exposure_off(monkeypatch):
    captured = _capture_universal(monkeypatch)
    cfg = _Cfg(
        dataset_type="nifti_paired",
        mrixfields_target_field=3.0,
        expose_field_strength_target=False,
    )
    idx = [{"primary_path": "/d/ulf.nii", "target_path": "/d/hf.nii", "file_id": "s"}]
    DatasetInstantiator._create_nifti_universal(cfg, idx, idx, None, None)
    for kw in captured["kwargs"]:
        assert kw.get("target_field_strength") is None


def test_create_nifti_universal_no_target_field_when_knob_absent(monkeypatch):
    # Field-agnostic arms (geomamba baselines, unpaired_ulf) leave the knob unset:
    # default expose=True but no value → no stamp, so they stay untouched.
    captured = _capture_universal(monkeypatch)
    cfg = _Cfg(dataset_type="nifti_paired")
    idx = [{"primary_path": "/d/ulf.nii", "target_path": "/d/hf.nii", "file_id": "s"}]
    DatasetInstantiator._create_nifti_universal(cfg, idx, idx, None, None)
    for kw in captured["kwargs"]:
        assert kw.get("target_field_strength") is None


def test_create_nifti_universal_hf_to_ulf_routes_hf_to_input(monkeypatch) -> None:
    captured = _capture_universal(monkeypatch)
    cfg = _Cfg(dataset_type="nifti_paired", bidirectional_mode="hf_to_ulf")
    idx = [{"primary_path": "/d/ulf.nii", "target_path": "/d/hf.nii", "file_id": "s"}]
    DatasetInstantiator._create_nifti_universal(cfg, idx, idx, None, None)
    # both train and val datasets were handed the swapped index
    for got in captured["indices"]:
        assert got[0]["primary_path"] == "/d/hf.nii"  # input ← HF


def test_create_nifti_universal_default_ulf_to_hf_does_not_swap(monkeypatch) -> None:
    captured = _capture_universal(monkeypatch)
    cfg = _Cfg(dataset_type="nifti_paired")  # no bidirectional_mode → ulf_to_hf
    idx = [{"primary_path": "/d/ulf.nii", "target_path": "/d/hf.nii", "file_id": "s"}]
    DatasetInstantiator._create_nifti_universal(cfg, idx, idx, None, None)
    assert captured["indices"][0][0]["primary_path"] == "/d/ulf.nii"  # unchanged


def test_create_nifti_universal_unknown_mode_raises(monkeypatch) -> None:
    _capture_universal(monkeypatch)
    cfg = _Cfg(dataset_type="nifti_paired", bidirectional_mode="hf_to_ulf_wrong")
    idx = [{"primary_path": "/d/ulf.nii", "target_path": "/d/hf.nii", "file_id": "s"}]
    with pytest.raises(ValueError, match="not recognised"):
        DatasetInstantiator._create_nifti_universal(cfg, idx, idx, None, None)


# ── hf_to_hf / ulf_to_ulf single-field autoencode (2026-07 ldm triage) ─────────
# A stage-1 VAE must reconstruct ONE field; a translation direction would train
# a degradation net that corrupts the frozen stage-2 latent. These modes drop the
# opposite arm (target_path=None → self-supervised branch aliases target=input).


def test_autoencode_field_target_arm_promotes_hf_and_drops_target() -> None:
    idx = [
        {
            "primary_path": "/d/ulf.nii",
            "target_path": "/d/hf.nii",
            "file_id": "s",
            "input_field": 0.064,
            "target_field": 3.0,
        }
    ]
    out = DatasetInstantiator._autoencode_field(idx, arm="target")
    assert out[0]["primary_path"] == "/d/hf.nii"  # input ← HF
    assert out[0]["target_path"] is None  # ULF arm dropped
    assert out[0]["input_field"] == 3.0  # provenance: input is HF
    assert "target_field" not in out[0]
    assert idx[0]["primary_path"] == "/d/ulf.nii"  # original not mutated


def test_autoencode_field_primary_arm_keeps_ulf_and_drops_target() -> None:
    idx = [{"primary_path": "/d/ulf.nii", "target_path": "/d/hf.nii", "file_id": "s"}]
    out = DatasetInstantiator._autoencode_field(idx, arm="primary")
    assert out[0]["primary_path"] == "/d/ulf.nii"  # input stays ULF
    assert out[0]["target_path"] is None  # HF arm dropped


def test_autoencode_field_target_arm_missing_target_raises() -> None:
    with pytest.raises(ValueError, match="requires every record"):
        DatasetInstantiator._autoencode_field(
            [{"primary_path": "/d/ulf.nii", "file_id": "x"}], arm="target"
        )


def test_create_nifti_universal_hf_to_hf_autoencodes_hf(monkeypatch) -> None:
    captured = _capture_universal(monkeypatch)
    cfg = _Cfg(dataset_type="nifti_paired", bidirectional_mode="hf_to_hf")
    idx = [{"primary_path": "/d/ulf.nii", "target_path": "/d/hf.nii", "file_id": "s"}]
    DatasetInstantiator._create_nifti_universal(cfg, idx, idx, None, None)
    for got in captured["indices"]:
        assert got[0]["primary_path"] == "/d/hf.nii"  # input ← HF
        assert got[0]["target_path"] is None  # ULF dropped


def test_create_nifti_universal_ulf_to_ulf_autoencodes_ulf(monkeypatch) -> None:
    captured = _capture_universal(monkeypatch)
    cfg = _Cfg(dataset_type="nifti_paired", bidirectional_mode="ulf_to_ulf")
    idx = [{"primary_path": "/d/ulf.nii", "target_path": "/d/hf.nii", "file_id": "s"}]
    DatasetInstantiator._create_nifti_universal(cfg, idx, idx, None, None)
    for got in captured["indices"]:
        assert got[0]["primary_path"] == "/d/ulf.nii"  # input stays ULF
        assert got[0]["target_path"] is None  # HF dropped


def test_create_nifti_universal_hf_to_hf_missing_target_raises(monkeypatch) -> None:
    _capture_universal(monkeypatch)
    cfg = _Cfg(dataset_type="nifti_paired", bidirectional_mode="hf_to_hf")
    idx = [{"primary_path": "/d/ulf.nii", "file_id": "s"}]  # no target_path
    with pytest.raises(ValueError, match="requires every record"):
        DatasetInstantiator._create_nifti_universal(cfg, idx, idx, None, None)


# ── slice_2d wrapping (3D-volume → per-2D-slice, 2026-06-22) ──────────────────


def _patch_volumetric_universal(monkeypatch):
    """Patch UniversalMRIDataset with a volumetric stub that exposes .index."""

    class _StubVol:
        def __init__(self, index, **kwargs):
            self.index = index

        def __len__(self):
            return len(self.index)

        def __getitem__(self, i):  # pragma: no cover — shape metadata avoids load
            raise AssertionError("should not load when records carry shape")


    stub_dataset(monkeypatch, "UniversalMRIDataset", _StubVol)


def test_create_nifti_universal_slice_2d_wraps(monkeypatch) -> None:
    _patch_volumetric_universal(monkeypatch)
    from spectramr.data.plane.datasets import SliceVolumeDataset

    cfg = _Cfg(dataset_type="nifti_paired", slice_2d=True)
    idx = [{"primary_path": "u", "target_path": "h", "file_id": "s", "shape": [1, 4, 4, 3]}]
    tr, va = DatasetInstantiator._create_nifti_universal(cfg, idx, idx, None, None)
    assert isinstance(tr, SliceVolumeDataset) and isinstance(va, SliceVolumeDataset)
    assert len(tr) == 3  # depth-3 volume → 3 slices


def test_create_nifti_universal_slice_2d_default_does_not_wrap(monkeypatch) -> None:
    _patch_volumetric_universal(monkeypatch)
    from spectramr.data.plane.datasets import SliceVolumeDataset

    cfg = _Cfg(dataset_type="nifti_paired")  # slice_2d absent → False
    idx = [{"primary_path": "u", "target_path": "h", "file_id": "s", "shape": [1, 4, 4, 3]}]
    tr, _ = DatasetInstantiator._create_nifti_universal(cfg, idx, idx, None, None)
    assert not isinstance(tr, SliceVolumeDataset)


def test_create_nifti_universal_slice_2d_slab_depth_from_patch(monkeypatch) -> None:
    # patch_size depth 3 → 3-slice slabs for a 3D slab model
    _patch_volumetric_universal(monkeypatch)
    cfg = _Cfg(dataset_type="nifti_paired", slice_2d=True, patch_size=(128, 128, 3))
    idx = [{"primary_path": "u", "target_path": "h", "file_id": "s", "shape": [1, 4, 4, 6]}]
    tr, _ = DatasetInstantiator._create_nifti_universal(cfg, idx, idx, None, None)
    assert tr.slab_depth == 3
    assert len(tr) == 2  # depth 6 / slab 3 = 2 windows


@pytest.mark.parametrize("enabled", [True, False])
def test_create_nifti_universal_slice_2d_redraws_train_augmentation_only(
    monkeypatch, enabled: bool
) -> None:
    from spectramr.config.schemas.augmentation import AugmentationConfigSchema

    _patch_volumetric_universal(monkeypatch)
    cfg = _Cfg(
        dataset_type="nifti_paired",
        slice_2d=True,
        augmentation=AugmentationConfigSchema(enabled=enabled),
    )
    idx = [{"primary_path": "u", "target_path": "h", "file_id": "s", "shape": [1, 4, 4, 3]}]
    tr, va = DatasetInstantiator._create_nifti_universal(cfg, idx, idx, None, None)
    assert tr.redraw is enabled
    assert va.redraw is False


# ── WS1: single-file train/val split — honest handling ────────────────────────


def _m4raw_config(validation_split: float) -> SimpleNamespace:
    """Config stub covering only the attributes ``_create_m4raw_repetition``
    reads before the single-file guard fires (no dataset is constructed)."""
    return _Cfg(
        dataset_type="m4raw",
        num_virtual_coils=4,
        kspace_percentile=99.0,
        normalize_kspace=True,
        single_contrast=False,
        coil_processing_mode="svd",
        log_scaling=False,
        validation_split=validation_split,
    )


def test_m4raw_empty_val_with_split_raises_not_leak() -> None:
    """An empty validation split with validation_split>0 must RAISE, not
    silently reuse the training files for validation (the old
    ``val_h5 or train_h5`` leak)."""
    config = _m4raw_config(validation_split=0.2)
    with pytest.raises(ValueError, match="leak"):
        DatasetInstantiator.create_datasets(
            config,
            train_index=[{"primary_path": "/nonexistent/a.h5"}],
            val_index=[],
            train_transforms=None,
            val_transforms=None, seed_plan=SeedPlan(master=0),
        )


def test_m4raw_empty_val_train_only_does_not_raise_on_guard() -> None:
    """validation_split==0 is the train-only escape hatch: the leak guard must
    NOT fire (construction may still fail later on missing files, which is a
    different, honest failure)."""
    config = _m4raw_config(validation_split=0.0)
    try:
        DatasetInstantiator.create_datasets(
            config,
            train_index=[{"primary_path": "/nonexistent/a.h5"}],
            val_index=[],
            train_transforms=None,
            val_transforms=None, seed_plan=SeedPlan(master=0),
        )
    except ValueError as exc:
        assert "leak" not in str(exc), "train-only must not trip the leak guard"
    except Exception:
        # Missing-file / dataset-construction errors are acceptable here — we
        # only assert the leak guard did not reject a legitimate train-only run.
        pass


class TestDatasetTypeVocabularyIsReachable:
    """Every canonical ``dataset_type`` must reach a construction branch.

    ``graph_mri`` was canonical, sat in ``_SELF_INDEXED_DATASET_TYPES`` and in
    both collation maps, and had NO branch here -- so declaring it fell through
    to the final "not recognised" raise, from a message that did not list it
    either. This class is the total oracle that makes that state impossible:
    parametrised over the SSOT, so a canonical type with no branch fails at once.

    Behavioural rather than a source grep -- but every ``_create_*`` is stubbed,
    so it asserts which branch the dispatcher CHOSE without constructing
    anything. The first cut called the real constructors and ran for minutes:
    the ``pde_synthetic`` branch actually solves PDEs.
    """

    @staticmethod
    def _cfg(dataset_type):
        from types import SimpleNamespace

        return SimpleNamespace(
            dataset_type=dataset_type,
            expose=SimpleNamespace(field_strength_pair=False),
            coils=SimpleNamespace(num_virtual_coils=4),
            staging=SimpleNamespace(mode="off"),
            source=SimpleNamespace(index_path=None),
            manifest_roles=None,
        )

    @staticmethod
    def _stub_creators(monkeypatch):
        from spectramr.data.builders.dataset_instantiator import DatasetInstantiator

        for attr in [a for a in dir(DatasetInstantiator) if a.startswith("_create_")]:
            monkeypatch.setattr(
                DatasetInstantiator,
                attr,
                lambda *a, **k: ("train", "val"),
                raising=False,
            )

    def test_every_canonical_type_reaches_a_branch(self, monkeypatch):
        from spectramr.config.schemas.data import CANONICAL_DATASET_TYPES
        from spectramr.data.builders.dataset_instantiator import DatasetInstantiator

        self._stub_creators(monkeypatch)
        unreachable = []
        for dt in CANONICAL_DATASET_TYPES:
            try:
                DatasetInstantiator.create_datasets(self._cfg(dt), [], [], None, None, seed_plan=SeedPlan(master=0))
            except ValueError as exc:
                if "is not recognised" in str(exc):
                    unreachable.append(dt)
            except Exception:
                # Any OTHER failure means the branch was entered, which is all
                # this invariant claims.
                pass
        assert not unreachable, (
            f"canonical dataset_type(s) with no construction branch: {unreachable}"
        )

    def test_an_unknown_type_still_raises(self, monkeypatch):
        from spectramr.data.builders.dataset_instantiator import DatasetInstantiator

        self._stub_creators(monkeypatch)
        with pytest.raises(ValueError, match="is not recognised"):
            DatasetInstantiator.create_datasets(
                self._cfg("definitely_not_a_type"), [], [], None, None, seed_plan=SeedPlan(master=0)
            )

    def test_the_error_message_is_derived_from_the_ssot(self, monkeypatch):
        """It was hand-written, and wrong in BOTH directions.

        It omitted ``mrixfields`` and ``oracle_bssfp`` -- 87 arms' worth of real,
        servable types -- while advertising ten alias spellings that can never
        reach this point.
        """
        from spectramr.config.schemas.data import (
            CANONICAL_DATASET_TYPES,
            DATASET_TYPE_ALIASES,
        )
        from spectramr.data.builders.dataset_instantiator import DatasetInstantiator

        self._stub_creators(monkeypatch)
        with pytest.raises(ValueError) as exc:
            DatasetInstantiator.create_datasets(
                self._cfg("definitely_not_a_type"), [], [], None, None, seed_plan=SeedPlan(master=0)
            )
        msg = str(exc.value)
        for t in CANONICAL_DATASET_TYPES:
            assert t in msg, f"canonical type {t!r} missing from the error message"
        for alias in DATASET_TYPE_ALIASES:
            if alias not in CANONICAL_DATASET_TYPES:
                assert f" {alias}," not in msg, f"unreachable alias {alias!r} advertised"


class TestCineHeterogeneousFrameGuard:
    """A cine cohort whose volumes disagree on frame count cannot be batched.

    Frames occupy the TorchIO channel slot, so unequal frame counts are
    unequal channel counts and torchio's collate raises ``stack expects each
    tensor to be equal size`` from inside the loader -- naming neither cine
    nor the knob that would fix it. The guard says it at build time instead.
    """

    @staticmethod
    def _cfg(batch_size: int, total_frames: int | None, root):
        from spectramr.config.schemas.data import DataConfigSchema

        return DataConfigSchema.model_validate(
            {
                "dataset_type": "cine",
                "source": {"root": str(root)},
                "temporal": {
                    "enabled": True,
                    "target_source": "self",
                    "total_frames": total_frames,
                },
                "loader": {"batch_size": batch_size},
            }
        )

    def test_batched_cine_without_total_frames_raises(self, tmp_path):
        from spectramr.data.builders.dataset_instantiator import DatasetInstantiator

        with pytest.raises(ValueError) as exc:
            DatasetInstantiator.create_datasets(self._cfg(4, None, tmp_path), [], [], None, None, seed_plan=SeedPlan(master=0))
        msg = str(exc.value)
        assert "total_frames" in msg
        # Both escapes must be named, plus why the third does not exist yet.
        assert "batch_size: 1" in msg
        assert "#778" in msg
        # And it must not read as "your cohort is heterogeneous" -- the builder
        # cannot know that without opening every volume. It is asking for an
        # assertion, and a homogeneous cohort hits this too.
        assert "declaration requirement" in msg

    def test_batch_size_one_is_allowed_without_total_frames(self, tmp_path):
        """Serial serving handles a heterogeneous cohort fine -- do not block it."""
        from spectramr.data.builders.dataset_instantiator import DatasetInstantiator

        with pytest.raises(FileNotFoundError, match="Cine index empty"):
            DatasetInstantiator.create_datasets(self._cfg(1, None, tmp_path), [], [], None, None, seed_plan=SeedPlan(master=0))

    def test_total_frames_lifts_the_batch_restriction(self, tmp_path):
        """Declaring the count is the assertion that makes stacking safe."""
        from spectramr.data.builders.dataset_instantiator import DatasetInstantiator

        with pytest.raises(FileNotFoundError, match="Cine index empty"):
            DatasetInstantiator.create_datasets(self._cfg(4, 12, tmp_path), [], [], None, None, seed_plan=SeedPlan(master=0))


@pytest.mark.parametrize(
    ("knob", "value"),
    [
        ("coil_maps_missing", "estimate"),
        ("noise_fit_support_policy", "acs"),
        ("coil_maps_recipe", "input_repetition"),
        ("coil_maps_acs_size", 20),
    ],
)
def test_m4raw_threads_the_coil_map_and_noise_fit_knobs_to_both_splits(
    monkeypatch, knob, value
) -> None:
    calls = _capture_m4raw_both(monkeypatch)
    DatasetInstantiator._create_m4raw_repetition(
        _m4raw_cfg(**{knob: value}),
        [{"primary_path": "/x/a.h5"}],
        [{"primary_path": "/x/b.h5"}],
        None,
        None,
    )
    assert [kw[knob] for kw in calls] == [value, value]
    assert value != _DataSchema.model_fields[knob].default  # anti-vacuity


def test_m4raw_resolves_the_coil_maps_root_for_both_splits(monkeypatch) -> None:
    """Resolved like every data path, and never dropped on the validation split."""
    from spectramr.data.index.path_resolver import PathResolver

    monkeypatch.setattr(PathResolver, "resolve", staticmethod(lambda p: f"/resolved/{p}"))
    calls = _capture_m4raw_both(monkeypatch)
    DatasetInstantiator._create_m4raw_repetition(
        _m4raw_cfg(coil_maps_root="databases/m4raw/coil_maps"),
        [{"primary_path": "/x/a.h5"}],
        [{"primary_path": "/x/b.h5"}],
        None,
        None,
    )
    assert [kw["coil_maps_root"] for kw in calls] == ["/resolved/databases/m4raw/coil_maps"] * 2


def test_m4raw_passes_no_coil_maps_root_when_the_arm_declares_none(monkeypatch) -> None:
    calls = _capture_m4raw_both(monkeypatch)
    DatasetInstantiator._create_m4raw_repetition(
        _m4raw_cfg(), [{"primary_path": "/x/a.h5"}], [{"primary_path": "/x/b.h5"}], None, None
    )
    assert [kw["coil_maps_root"] for kw in calls] == [None, None]


def test_image_domain_crop_reaches_both_universal_splits(monkeypatch) -> None:

    captured: list[dict] = []
    stub_dataset(monkeypatch, "UniversalMRIDataset", lambda **kw: captured.append(kw))
    cfg = _DataSchema(dataset_type="kspace", processing={"image_domain_crop_or_pad": [320, 320]})

    DatasetInstantiator.create_datasets(cfg, [], [], None, None, seed_plan=SeedPlan(master=0))

    assert [kw["image_domain_crop_or_pad"] for kw in captured] == [(320, 320), (320, 320)]


def test_fastmri_route_threads_the_contrast_map_only_when_enabled(monkeypatch) -> None:
    """Without the map no sample carries ``contrast_idx`` and the generator runs unconditioned."""

    captured: list[dict] = []
    stub_dataset(monkeypatch, "UniversalMRIDataset", lambda **kw: captured.append(kw))
    cmap = {"AXT2": 0, "AXFLAIR": 1}
    on = _DataSchema(dataset_type="kspace", multi_contrast={"enabled": True, "contrast_map": cmap})
    off = _DataSchema(dataset_type="kspace", multi_contrast={"enabled": False, "contrast_map": cmap})

    DatasetInstantiator.create_datasets(on, [], [], None, None, seed_plan=SeedPlan(master=0))
    DatasetInstantiator.create_datasets(off, [], [], None, None, seed_plan=SeedPlan(master=0))

    assert [kw["contrast_map"] for kw in captured] == [cmap, cmap, None, None]


def test_image_domain_crop_on_a_route_that_ignores_it_raises() -> None:
    """PLANTED VIOLATION: the M4Raw loader never reads the knob, so it must not be accepted."""
    cfg = _DataSchema(dataset_type="m4raw", processing={"image_domain_crop_or_pad": [320, 320]})

    with pytest.raises(ValueError, match="routes to 'm4raw'"):
        DatasetInstantiator.create_datasets(cfg, [], [], None, None, seed_plan=SeedPlan(master=0))


def test_m4raw_pairing_kwargs_forward_the_cross_contrast_choice() -> None:
    from types import SimpleNamespace

    from spectramr.data.plane_spec.m4raw_dataset_options import m4raw_pairing_kwargs

    default = SimpleNamespace(
        cross_contrast_source="T1", cross_contrast_targets=None, stacked_combine="joint"
    )
    assert m4raw_pairing_kwargs(default) == {"source_contrast": "T1"}
    t2 = SimpleNamespace(
        cross_contrast_source="T2", cross_contrast_targets=["FLAIR"], stacked_combine="joint"
    )
    assert m4raw_pairing_kwargs(t2) == {"source_contrast": "T2", "target_contrasts": ("FLAIR",)}
    grouped = SimpleNamespace(
        cross_contrast_source="T1", cross_contrast_targets=None, stacked_combine="per_contrast"
    )
    assert m4raw_pairing_kwargs(grouped) == {
        "source_contrast": "T1",
        "stacked_combine": "per_contrast",
    }


def test_m4raw_triplet_is_a_self_indexed_route() -> None:
    """The registered trees are the index; no manifest feeds this route."""
    from spectramr.data.builders.dataset_routes import get_dataset_creator

    DatasetInstantiator._ensure_registered()
    creator = get_dataset_creator("m4raw_triplet")
    assert creator is not None and creator.indexed is False


def test_m4raw_triplet_without_its_block_raises() -> None:
    cfg = SimpleNamespace(staging=SimpleNamespace(mode="off"), dataset_type="m4raw_triplet", m4raw_triplet=None)
    with pytest.raises(ValueError, match=r"data\.m4raw_triplet"):
        DatasetInstantiator._create_m4raw_triplet(cfg, None, None)


def test_m4raw_triplet_builds_train_and_val_from_their_splits(monkeypatch) -> None:

    seen = []
    stub_dataset(monkeypatch, "M4RawTripletDataset", lambda t2, flair, split: seen.append((t2, flair, split)) or split)
    block = SimpleNamespace(
        t2_registered_root="A",
        flair_registered_root="B",
        train_split="tr",
        val_split="va",
        raw_repetition_root=None,
        contrastive_views=False,
    )
    cfg = SimpleNamespace(staging=SimpleNamespace(mode="off"), dataset_type="m4raw_triplet", m4raw_triplet=block)
    assert DatasetInstantiator._create_m4raw_triplet(cfg, None, None) == ("tr", "va")
    assert seen == [("A", "B", "tr"), ("A", "B", "va")]


def test_m4raw_triplet_with_a_repetition_root_serves_independent_repetitions(monkeypatch) -> None:

    seen = []

    def fake(t2, flair, raw, split, *, deterministic):
        seen.append((t2, flair, raw, split, deterministic))
        return split

    stub_dataset(monkeypatch, "M4RawRepetitionTripletDataset", fake)
    block = SimpleNamespace(
        t2_registered_root="A",
        flair_registered_root="B",
        train_split="tr",
        val_split="va",
        raw_repetition_root="R",
        contrastive_views=False,
    )
    cfg = SimpleNamespace(staging=SimpleNamespace(mode="off"), dataset_type="m4raw_triplet", m4raw_triplet=block)
    assert DatasetInstantiator._create_m4raw_triplet(cfg, None, None) == ("tr", "va")
    # random pairs for training, the same pair every pass for validation
    assert seen == [("A", "B", "R", "tr", False), ("A", "B", "R", "va", True)]


# ── coil mode handed to the M4Raw dataset ─────────────────────────────────────


def _handed_coil_mode(monkeypatch, declared: str) -> str:
    cap = _capture_m4raw(monkeypatch)
    DatasetInstantiator._create_m4raw_repetition(
        _m4raw_cfg(coil_processing_mode=declared),
        [{"primary_path": "/x/a.h5"}],
        [{"primary_path": "/x/b.h5"}],
        None,
        None,
    )
    return cap["coil_processing_mode"]


def test_m4raw_serves_all_coils_when_the_transform_pipeline_makes_the_image(monkeypatch) -> None:
    """rss_image is applied by CoilCombineTransform; the dataset only has to serve every coil."""
    assert _handed_coil_mode(monkeypatch, "rss_image") == "none"


@pytest.mark.parametrize("mode", ["none", "rss", "svd"])
def test_m4raw_hands_a_mode_it_implements_through_unchanged(monkeypatch, mode: str) -> None:
    assert _handed_coil_mode(monkeypatch, mode) == mode


def test_m4raw_refuses_flatten_it_would_serve_as_complex(monkeypatch) -> None:
    """The M4Raw loader acts on rss alone, so the plan never resolves it to flatten."""
    with pytest.raises(ValueError, match="'flatten' on the M4Raw route"):
        _handed_coil_mode(monkeypatch, "flatten")


def test_m4raw_still_refuses_a_mode_neither_it_nor_the_transform_handles(monkeypatch) -> None:
    """No silent fallback: an unknown mode reaches the dataset, which raises."""
    assert _handed_coil_mode(monkeypatch, "not_a_mode") == "not_a_mode"


def test_m4raw_threads_the_noise_covariance_store_to_both_splits(monkeypatch, tmp_path) -> None:
    """The Sigma_n store (#3117) reaches the train AND validation datasets, resolved."""

    calls: list[dict] = []
    stub_dataset(monkeypatch, "M4RawRepetitionDataset", lambda _h5, **kw: (calls.append(kw), _StubDS())[1])
    DatasetInstantiator._create_m4raw_repetition(
        _m4raw_cfg(
            noise_covariance_root=_make_root(tmp_path / "sigma"),
            noise_covariance_missing="fit",
        ),
        [{"primary_path": "/x/a.h5"}],
        [{"primary_path": "/x/b.h5"}],
        None,
        None,
    )
    assert len(calls) == 2
    for kw in calls:
        assert str(kw["noise_covariance_root"]).endswith("sigma")
        assert kw["noise_covariance_missing"] == "fit"


@pytest.mark.parametrize(("enabled", "source", "expected"), [
    (True, "scan", True), (True, "committed", False), (False, "committed", False),
])
def test_m4raw_publishes_sigma_on_both_splits_only_for_scan_whitening(
    monkeypatch, enabled, source, expected
) -> None:
    from spectramr.config.schemas.data import CoilsConfigSchema, CoilWhiteningConfigSchema

    calls: list[dict] = []
    stub_dataset(monkeypatch, "M4RawRepetitionDataset", lambda _h5, **kw: (calls.append(kw), _StubDS())[1])
    whitening = CoilWhiteningConfigSchema(enabled=enabled, source=source)
    DatasetInstantiator._create_m4raw_repetition(
        _m4raw_cfg(coils=CoilsConfigSchema(whitening=whitening)),
        [{"primary_path": "/x/a.h5"}],
        [{"primary_path": "/x/b.h5"}],
        None,
        None,
    )
    assert [kw["publish_noise_covariance"] for kw in calls] == [expected, expected]


def test_m4raw_reads_staged_copies_when_staging_is_on(monkeypatch, tmp_path) -> None:
    """With data.staging on, the datasets receive node-local k-space and coil-map paths."""
    from spectramr.data.m4raw.coil_maps import map_key

    src = tmp_path / "shared"
    maps = tmp_path / "maps"
    src.mkdir()
    maps.mkdir()
    files = [src / "2022_T101.h5", src / "2022_T102.h5"]
    for f in files:
        f.write_bytes(b"k")
    (maps / f"{map_key(files[0].stem)}.pt").write_bytes(b"m")
    seen: list[dict] = []
    stub_dataset(monkeypatch, "M4RawRepetitionDataset", lambda h5, **kw: (seen.append({"h5": list(h5), **kw}), _StubDS())[1])
    staging = _DataSchema.model_fields["staging"].annotation(
        mode="node_local", root=str(tmp_path / "local"), min_free_gb=0.0
    )
    DatasetInstantiator._create_m4raw_repetition(
        _m4raw_cfg(staging=staging, coil_maps_root=str(maps)),
        [{"primary_path": str(files[0])}],
        [{"primary_path": str(files[1])}],
        None,
        None,
    )
    local = str(tmp_path / "local")
    assert all(str(p).startswith(local) for ds in seen for p in ds["h5"])
    assert all(ds["coil_maps_root"].startswith(local) for ds in seen)
    assert [p.name for p in seen[0]["h5"]] == [files[0].name]


def test_fastmri_route_receives_staged_records_when_staging_is_on(monkeypatch, tmp_path) -> None:

    src = tmp_path / "vol.h5"
    src.write_bytes(b"k")
    seen: list[list[dict]] = []
    stub_dataset(monkeypatch, "UniversalMRIDataset", lambda **kw: (seen.append(kw["index"]), _StubDS())[1])
    staging = _DataSchema.model_fields["staging"].annotation(
        mode="node_local", root=str(tmp_path / "local"), min_free_gb=0.0
    )
    cfg = _DataSchema(dataset_type="kspace", staging=staging)
    DatasetInstantiator._create_fastmri_universal(
        cfg,
        [{"primary_path": str(src), "slice_index": 2}],
        [{"primary_path": str(src), "slice_index": 5}],
        None,
        None,
        True,
    )
    assert all(r[0]["primary_path"].startswith(str(tmp_path / "local")) for r in seen)
    assert [r[0]["slice_index"] for r in seen] == [2, 5]


def test_m4raw_triplet_contrastive_views_read_the_multi_contrast_block(monkeypatch) -> None:

    seen = []
    stub_dataset(monkeypatch, "M4RawTripletDataset", lambda t2, flair, split, views: seen.append(views) or split)
    block = SimpleNamespace(
        t2_registered_root="A",
        flair_registered_root="B",
        train_split="tr",
        val_split="va",
        raw_repetition_root=None,
        contrastive_views=True,
    )
    mc = SimpleNamespace(
        contrast_map={"T1": 0, "T2": 1, "FLAIR": 2}, positive_sampling="co_registered_subject"
    )
    cfg = SimpleNamespace(staging=SimpleNamespace(mode="off"), dataset_type="m4raw_triplet", m4raw_triplet=block, multi_contrast=mc)
    assert DatasetInstantiator._create_m4raw_triplet(cfg, None, None) == ("tr", "va")
    assert [v.deterministic for v in seen] == [False, True]
    assert seen[0].ids.tolist() == [0, 1, 2]


def test_m4raw_triplet_contrastive_views_refuse_the_repetition_route() -> None:
    block = SimpleNamespace(
        t2_registered_root="A",
        flair_registered_root="B",
        train_split="tr",
        val_split="va",
        raw_repetition_root="R",
        contrastive_views=True,
    )
    cfg = SimpleNamespace(staging=SimpleNamespace(mode="off"), dataset_type="m4raw_triplet", m4raw_triplet=block)
    with pytest.raises(ValueError, match="raw_repetition_root"):
        DatasetInstantiator._create_m4raw_triplet(cfg, None, None)


# ── expose.field_strength_pair is refused off the contrast_aware_paired route ──


def _fsp_cfg(dataset_type: str, field_strength_pair: bool) -> SimpleNamespace:
    return SimpleNamespace(
        dataset_type=dataset_type,
        expose=SimpleNamespace(field_strength_pair=field_strength_pair),
        coils=SimpleNamespace(num_virtual_coils=4),
        staging=SimpleNamespace(mode="off"),
        source=SimpleNamespace(index_path=None),
        processing=SimpleNamespace(image_domain_crop_or_pad=None),
        input_contrast=None,
        target_contrast=None,
    )


def test_field_strength_pair_refused_on_nifti_paired() -> None:
    config = _fsp_cfg("nifti_paired", True)
    with pytest.raises(ValueError, match="field_strength_pair is read only"):
        DatasetInstantiator.create_datasets(
            config, train_index=[], val_index=[], train_transforms=None, val_transforms=None, seed_plan=SeedPlan(master=0)
        )


def test_field_strength_pair_not_refused_on_contrast_aware_paired() -> None:
    config = _fsp_cfg("contrast_aware_paired", True)
    # Past the refusal, the route's own contrast requirement fires instead.
    with pytest.raises(ValueError, match="requires 'input_contrast'"):
        DatasetInstantiator.create_datasets(
            config, train_index=[], val_index=[], train_transforms=None, val_transforms=None, seed_plan=SeedPlan(master=0)
        )


def test_the_loader_keeps_the_declared_svd_mode() -> None:
    from spectramr.data.chain.chain_config import TransformChainConfig

    assert TransformChainConfig(coil_processing_mode="svd").coil_plan.loader_mode("kspace") == "svd"


@pytest.mark.parametrize(
    "keep,acceleration,served", [("acquired", 1.0, "flatten"), ("off", 1.0, "rss_image")]
)
def test_an_acquired_measurement_chain_gets_every_coil(keep, acceleration, served) -> None:
    """The acquired support is read off the multi-coil k-space, so the loader must not combine."""
    from spectramr.data.chain.chain_config import TransformChainConfig

    config = TransformChainConfig(
        coil_processing_mode="rss_image",
        trajectory_type="cartesian",
        acceleration=acceleration,
        keep_measurement=keep,
        phase_encode_axis=-1,
    )
    assert config.coil_plan.loader_mode("kspace") == served


def test_the_chain_compresses_svd_at_its_start_before_any_spatial_step() -> None:
    """Dev's loader fitted the basis on the native k-space, before every chain spatial step."""
    from spectramr.data.chain.chain_config import TransformChainConfig
    from spectramr.data.chain.chain_plan import build_transform_chain
    from spectramr.data.plane.project.geometric import EnsureSpatialConsistency
    from spectramr.data.plane.project.svd_coil_compression import SVDCoilCompressionOnInput

    config = TransformChainConfig(coil_processing_mode="svd", num_virtual_coils=2)
    names = [type(t) for t in build_transform_chain(config, "train").transforms]
    assert names.index(SVDCoilCompressionOnInput) < names.index(EnsureSpatialConsistency)


def test_the_chain_compresses_svd_once_before_the_normalisation_and_masking() -> None:
    from spectramr.data.chain.chain_config import TransformChainConfig
    from spectramr.data.chain.chain_plan import build_transform_chain
    from spectramr.data.plane.project.kspace_coil_transforms import ComplexToRealTransform
    from spectramr.data.plane.project.svd_coil_compression import SVDCoilCompressionOnInput
    from spectramr.data.plane.project.tio_physics import PhysicsInformedMasking

    config = TransformChainConfig(
        coil_processing_mode="svd",
        num_virtual_coils=2,
        trajectory_type="cartesian",
        acceleration=4,
        center_fraction=0.08,
        mask_direction="y",
    )
    names = [type(t) for t in build_transform_chain(config, "train").transforms]
    assert names.count(SVDCoilCompressionOnInput) == 1
    assert names.index(SVDCoilCompressionOnInput) < names.index(PhysicsInformedMasking)
    assert names.index(SVDCoilCompressionOnInput) < names.index(ComplexToRealTransform)


def test_svd_declared_twice_raises_rather_than_compressing_twice() -> None:
    from spectramr.data.chain.chain_config import TransformChainConfig
    from spectramr.data.chain.chain_plan import build_transform_chain

    config = TransformChainConfig(
        coil_processing_mode="svd",
        num_virtual_coils=2,
        extra_transforms=[("svd_coil_compression", {"num_virtual_coils": 2})],
    )
    with pytest.raises(ValueError, match="compress"):
        build_transform_chain(config, "train")


def _capture_both_splits(monkeypatch) -> list[dict]:

    calls: list[dict] = []
    stub_dataset(monkeypatch, "M4RawRepetitionDataset", lambda _h5, **kw: (calls.append(kw), _StubDS())[1])
    return calls


def _plan_with_data_sample(root: int) -> SeedPlan:
    return SeedPlan(master=0, overrides=(("data_sample", root),))


def test_m4raw_pair_seed_is_the_plans_data_sample_root(monkeypatch) -> None:
    calls = _capture_both_splits(monkeypatch)
    plan = SeedPlan(master=5)
    monkeypatch.setattr(DatasetInstantiator, "_seed_plan", plan, raising=False)
    DatasetInstantiator._create_m4raw_repetition(
        _m4raw_cfg(target_mode="rep_pair", nex_target_exclude_input=True),
        [{"primary_path": "/x/a.h5"}],
        [{"primary_path": "/x/b.h5"}],
        None,
        None,
    )
    assert calls[0]["pair_seed"] == plan.root_seed("data_sample")


def test_m4raw_without_a_plan_raises(monkeypatch) -> None:
    monkeypatch.setattr(DatasetInstantiator, "_seed_plan", None, raising=False)
    with pytest.raises(ValueError, match="m4raw_repetition"):
        DatasetInstantiator._create_m4raw_repetition(
            _m4raw_cfg(), [{"primary_path": "/x/a.h5"}], [{"primary_path": "/x/b.h5"}], None, None
        )


def test_m4raw_threads_the_run_seed_and_substitution_to_the_train_split(monkeypatch) -> None:
    """P16: the pair draw is keyed on run.seed; only training substitutes an unreadable group."""
    calls = _capture_both_splits(monkeypatch)
    monkeypatch.setattr(DatasetInstantiator, "_seed_plan", _plan_with_data_sample(13), raising=False)
    DatasetInstantiator._create_m4raw_repetition(
        _m4raw_cfg(target_mode="rep_pair", nex_target_exclude_input=True),
        [{"primary_path": "/x/a.h5"}],
        [{"primary_path": "/x/b.h5"}],
        None,
        None,
    )
    train, val = calls
    assert train["pair_seed"] == 13 and train["substitute_unreadable_groups"] is True
    assert "pair_seed" not in val and not val.get("substitute_unreadable_groups", False)
    assert val["emit_target_alt"] is False


def test_m4raw_all_other_reps_is_rep_pair_with_target_alt_on_validation(monkeypatch) -> None:
    calls = _capture_both_splits(monkeypatch)
    DatasetInstantiator._create_m4raw_repetition(
        _m4raw_cfg(
            target_mode="rep_pair", val_target_mode="all_other_reps", nex_target_exclude_input=True
        ),
        [{"primary_path": "/x/a.h5"}],
        [{"primary_path": "/x/b.h5"}],
        None,
        None,
    )
    train, val = calls
    assert val["target_mode"] == "rep_pair" and val["emit_target_alt"] is True
    assert "emit_target_alt" not in train


def test_m4raw_same_repetition_random_trains_one_repetition_and_validates_against_the_rest(
    monkeypatch,
) -> None:
    calls = _capture_both_splits(monkeypatch)
    monkeypatch.setattr(DatasetInstantiator, "_seed_plan", _plan_with_data_sample(13), raising=False)
    DatasetInstantiator._create_m4raw_repetition(
        _m4raw_cfg(
            target_mode="same_repetition",
            input_repetition="random",
            val_target_mode="all_other_reps",
            nex_target_exclude_input=True,
        ),
        [{"primary_path": "/x/a.h5"}],
        [{"primary_path": "/x/b.h5"}],
        None,
        None,
    )
    train, val = calls
    assert (train["target_mode"], train["input_repetition"], train["pair_seed"]) == (
        "same_repetition",
        "random",
        13,
    )
    assert (val["target_mode"], val["input_repetition"], val["emit_target_alt"]) == (
        "rep_pair",
        "first",
        True,
    )


class TestKeptMeasurementMaps:
    """``coils.keep_measurement``: one store reader, for the validation set, refused if incomplete."""

    def _config(self, root, keep="validation"):
        return _DataSchema(
            dataset_type="kspace",
            coils={"processing_mode": "rss_image", "keep_measurement": keep},
            coil_maps_root=str(root) if keep != "off" else None,
        )

    def test_off_builds_no_reader(self, tmp_path):
        assert DatasetInstantiator._kept_measurement_maps(self._config(tmp_path, "off"), []) is None

    def test_a_validation_scan_without_maps_is_refused_at_build(self, tmp_path):
        records = [{"primary_path": str(tmp_path / "2022061003_T101.h5")}]
        with pytest.raises(FileNotFoundError, match=r"2022061003_T1\.pt"):
            DatasetInstantiator._kept_measurement_maps(self._config(tmp_path), records)

    def test_the_reader_carries_the_declared_calibration(self, tmp_path):
        (tmp_path / "2022061003_T1.pt").write_bytes(b"")
        records = [{"primary_path": str(tmp_path / "2022061003_T101.h5")}]
        source = DatasetInstantiator._kept_measurement_maps(self._config(tmp_path), records)
        assert source.missing == "raise" and source.calibration["acs_size"] == 24

    def test_a_validation_id_outside_the_store_convention_is_refused_at_build(self, tmp_path):
        records = [{"primary_path": str(tmp_path / "file1000001.h5")}]
        with pytest.raises(ValueError, match="not an M4Raw"):
            DatasetInstantiator._kept_measurement_maps(self._config(tmp_path), records)


def test_the_npy_slice_split_draws_the_partition_seed_of_the_plan(tmp_path, monkeypatch) -> None:
    from spectramr.core.seeding import SeedPlan

    names = [f"f{i:02d}.npy" for i in range(12)]

    class _Slices:
        def __init__(self, data_dir=None, file_list=None, **_kw):
            self.files = list(names) if file_list is None else list(file_list)

        def __len__(self):
            return len(self.files)

    stub_dataset(monkeypatch, "SliceDataset", _Slices)
    config = SimpleNamespace(
        dataset_type="npy_slice",
        staging=None,
        source=SimpleNamespace(root=str(tmp_path)),
        processing=SimpleNamespace(normalization_kwargs=None),
        split=SimpleNamespace(validation_fraction=0.25),
    )
    monkeypatch.setattr(
        "spectramr.data.builders.dataset_instantiator.stage_roots", lambda *_a: [str(tmp_path)]
    )
    seen: list[tuple[list, int]] = []

    def _split(files, _data, seed, *, key=None):
        seen.append((list(files), seed))
        return files[3:], files[:3]

    monkeypatch.setattr(
        "spectramr.data.builders.dataset_instantiator.ManifestLoader.split_records", _split
    )

    def build(plan):
        monkeypatch.setattr(DatasetInstantiator, "_seed_plan", plan, raising=False)
        return DatasetInstantiator._create_npy_slice_dataset(config, None, None)

    plan = SeedPlan(master=7, split=43)
    build(plan)
    # The crate shuffles: the route hands it the sorted list and the plan's partition seed.
    assert seen == [(names, plan.split_seed("partition", "npy_slice"))]
    with pytest.raises(ValueError, match="seed_plan"):
        build(None)


@pytest.mark.parametrize("role", ["inputs", "targets", "auxiliary"])
def test_has_manifest_roles_sees_a_manifest_in_any_role(role) -> None:
    """The route predicate must agree for every role, not only ``inputs``."""
    roles = SimpleNamespace(inputs=[], targets=[], auxiliary=[])
    setattr(roles, role, [{"manifest": "m.json"}])
    assert has_manifest_roles(SimpleNamespace(manifest_roles=roles)) is True


def test_has_manifest_roles_ignores_empty_defaults() -> None:
    roles = SimpleNamespace(inputs=[{"manifest": ""}], targets=[], auxiliary=None)
    assert has_manifest_roles(SimpleNamespace(manifest_roles=roles)) is False
    assert has_manifest_roles(SimpleNamespace()) is False


def test_the_plain_loader_types_come_from_the_registry() -> None:
    from spectramr.data.builders.dataset_routes import DATASET_REGISTRY

    DatasetInstantiator._ensure_registered()
    served = {name for name, entry in DATASET_REGISTRY.items() if entry.plain_loader}
    assert served == {
        "npy_slice",
        "mrixfields",
        "flow_synthetic",
        "noncartesian_samples",
        "solver_items",
        "scanner_twin",
    }


def test_a_registered_dataset_can_declare_the_plain_loader(monkeypatch) -> None:
    from spectramr.data.builders import dataset_routes as registry

    monkeypatch.setattr(registry, "DATASET_REGISTRY", dict(registry.DATASET_REGISTRY))
    registry.register_dataset("plugin_dicts", lambda *a: (None, None), indexed=False, plain_loader=True)
    creator = registry.get_dataset_creator("plugin_dicts")
    assert creator is not None and creator.plain_loader


@pytest.mark.parametrize("row_tail,expected", [((), False), ((False,), False), ((True,), True)])
def test_a_route_row_registers_its_plain_loader_flag(monkeypatch, row_tail, expected) -> None:
    from spectramr.data.builders import dataset_instantiator as di
    from spectramr.data.builders import dataset_routes as registry

    monkeypatch.setattr(registry, "DATASET_REGISTRY", dict(registry.DATASET_REGISTRY))
    di._register_route("planted_row", lambda *a: (None, None), False, "planted", *row_tail)
    creator = registry.get_dataset_creator("planted_row")
    assert creator is not None and creator.plain_loader is expected


def test_create_nifti_universal_pairs_only_the_canonical_nifti_paired_name(monkeypatch):
    captured = _capture_universal(monkeypatch)
    idx = [{"primary_path": "/d/ulf.nii", "target_path": "/d/hf.nii", "file_id": "s"}]
    DatasetInstantiator._create_nifti_universal(
        _Cfg(dataset_type="nifti_paired"), idx, idx, None, None
    )
    alone = [{"primary_path": "/d/ulf.nii", "file_id": "s"}]
    DatasetInstantiator._create_nifti_universal(
        _Cfg(dataset_type="nifti"), alone, alone, None, None
    )
    strategies = [kw.get("paired_io_strategy") for kw in captured["kwargs"]]
    assert strategies[0] == "nifti"
    assert strategies[-1] is None


# ── one-sided builds: only the requested split is constructed ─────────────────


_ONE_SIDED_SPLIT = ([{"primary_path": "/x/a.h5"}], [{"primary_path": "/x/b.h5"}])


def _m4raw_files(root: Path, names: list[str]) -> list[list[dict]]:
    """One single-record split per name, each naming a small real multi-coil file."""
    import torch

    from tests.utils import h5_fixture as h5fx

    splits = []
    for name in names:
        with h5fx.File(root / name, "w") as f:
            f.create_dataset("kspace", data=torch.randn(2, 4, 16, 16, dtype=torch.complex64).numpy())
        splits.append([{"primary_path": str(root / name)}])
    return splits


def _sided_stub(monkeypatch, name: str, key, module=None) -> dict:
    """Stand in for the plane dataset ``name`` (or ``module.name``): what each split built and refused."""
    seen: dict = {"built": [], "refused": []}

    class _Sided(_StubDS):
        def __init__(self, *args, **kw) -> None:
            seen["built"].append((key(*args, **kw), kw))

        @classmethod
        def refuse_unbuilt(cls, *args, **kw) -> None:
            seen["refused"].append((key(*args, **kw), kw))

    if module is None:
        stub_dataset(monkeypatch, name, _Sided)
    else:
        monkeypatch.setattr(module, name, _Sided)
    return seen


@pytest.mark.parametrize("sides", ["both", "train", "val"])
def test_m4raw_constructs_only_the_requested_side(monkeypatch, sides) -> None:
    from spectramr.data.builders.dataset_routes import BuildSides

    def build(s):
        seen = _sided_stub(monkeypatch, "M4RawRepetitionDataset", lambda h5, **_: h5[0].name)
        out = DatasetInstantiator._create_m4raw_repetition(
            _m4raw_cfg(), *_ONE_SIDED_SPLIT, None, None, sides=BuildSides(s)
        )
        return seen, out

    both, _ = build("both")
    seen, (train_ds, val_ds) = build(sides)
    built = {"both": ["a.h5", "b.h5"], "train": ["a.h5"], "val": ["b.h5"]}[sides]
    assert [name for name, _ in seen["built"]] == built
    # The unbuilt split is refused with exactly the arguments a two-sided build constructs it with.
    assert seen["refused"] == [c for c in both["built"] if c[0] not in built]
    assert (train_ds is None) == (sides == "val")
    assert (val_ds is None) == (sides == "train")


@pytest.mark.parametrize(("sides", "slices"), [("both", [2, 5]), ("train", [2]), ("val", [5])])
def test_fastmri_route_constructs_only_the_requested_side(monkeypatch, sides, slices) -> None:
    from spectramr.data.builders.dataset_routes import BuildSides

    seen = _sided_stub(monkeypatch, "UniversalMRIDataset", lambda **kw: kw["index"][0]["slice_index"])
    rec = {"primary_path": "/x/vol.h5"}
    DatasetInstantiator._create_fastmri_universal(
        _DataSchema(dataset_type="kspace"),
        [{**rec, "slice_index": 2}],
        [{**rec, "slice_index": 5}],
        None,
        None,
        True,
        sides=BuildSides(sides),
    )
    assert [i for i, _ in seen["built"]] == slices
    assert [i for i, _ in seen["refused"]] == [i for i in (2, 5) if i not in slices]


@pytest.mark.parametrize("sides", ["train", "val"])
def test_nifti_route_constructs_only_the_requested_side(monkeypatch, sides) -> None:
    from spectramr.data.builders.dataset_routes import BuildSides

    seen = _sided_stub(monkeypatch, "UniversalMRIDataset", lambda **kw: kw["index"][0]["file_id"])
    train = [{"primary_path": "/d/t.nii", "file_id": "t"}]
    val = [{"primary_path": "/d/v.nii", "file_id": "v"}]
    DatasetInstantiator._create_nifti_universal(
        _Cfg(dataset_type="nifti"), train, val, None, None, sides=BuildSides(sides)
    )
    assert [i for i, _ in seen["built"]] == ["t" if sides == "train" else "v"]
    assert [i for i, _ in seen["refused"]] == ["v" if sides == "train" else "t"]


# ── one-sided builds still refuse the other side's configuration ──────────────


def _one_sided_refusal(build, unbuilt) -> None:
    """``build`` raises the same error when only the side other than ``unbuilt`` is built."""
    from spectramr.data.builders.dataset_routes import BuildSides

    with pytest.raises(Exception) as both:
        build(BuildSides.BOTH)
    one = BuildSides.TRAIN if unbuilt == "val" else BuildSides.VAL
    with pytest.raises(type(both.value)) as sided:
        build(one)
    assert str(sided.value) == str(both.value)


def test_a_train_only_fastmri_build_refuses_a_missing_validation_map(tmp_path) -> None:
    from spectramr.data.builders.dataset_routes import BuildSides

    cfg = _DataSchema(
        dataset_type="kspace",
        coils={"processing_mode": "rss_image", "keep_measurement": "validation"},
        coil_maps_root=str(tmp_path),
    )
    (tmp_path / "2022061001_T1.pt").write_bytes(b"")
    train = [{"primary_path": str(tmp_path / "2022061001_T101.h5")}]
    val = [{"primary_path": str(tmp_path / "2022061003_T101.h5")}]

    def build(sides):
        DatasetInstantiator._create_fastmri_universal(cfg, train, val, None, None, True, sides=sides)

    _one_sided_refusal(build, unbuilt="val")
    with pytest.raises(FileNotFoundError, match=r"2022061003_T1\.pt"):
        build(BuildSides.TRAIN)


@pytest.mark.parametrize("unbuilt", ["train", "val"])
def test_a_one_sided_fastmri_build_refuses_the_other_sides_unapplied_normalization(
    unbuilt,
) -> None:
    cfg = _DataSchema(dataset_type="kspace", processing={"enable_kspace_normalization": True})
    rec = [{"primary_path": "/x/vol.h5"}]
    tfm = [object(), object()]
    tfm[0 if unbuilt == "train" else 1] = None

    def build(sides):
        DatasetInstantiator._create_fastmri_universal(cfg, rec, rec, *tfm, True, sides=sides)

    _one_sided_refusal(build, unbuilt=unbuilt)


@pytest.mark.parametrize("unbuilt", ["train", "val"])
def test_a_one_sided_m4raw_build_refuses_the_other_sides_unmapped_vendor(
    monkeypatch, unbuilt
) -> None:

    _sided_stub(monkeypatch, "M4RawRepetitionDataset", lambda h5, **_: h5)
    cfg = _m4raw_cfg()
    cfg.multi_contrast = SimpleNamespace(vendor_map={"A": 0}, n_vendors=1)
    good, bad = {"primary_path": "/x/a.h5", "vendor": "A"}, {"primary_path": "/x/b.h5", "vendor": "Z"}
    split = (bad, good) if unbuilt == "train" else (good, bad)

    def build(sides):
        DatasetInstantiator._create_m4raw_repetition(
            cfg, [split[0]], [split[1]], None, None, sides=sides
        )

    _one_sided_refusal(build, unbuilt=unbuilt)


@pytest.mark.parametrize(
    ("unbuilt", "overrides", "match"),
    [
        # Only the training split reads input_repetition (validation serves "first").
        ("train", {"input_repetition": "bogus"}, "Unknown input_repetition"),
        # Only the validation split publishes held-out repetitions.
        ("val", {"emit_heldout_repetitions": True, "use_repetitions": False}, "heldout"),
    ],
)
def test_a_one_sided_m4raw_build_refuses_the_other_sides_dataset_arguments(
    tmp_path, unbuilt, overrides, match
) -> None:
    from spectramr.data.builders.dataset_routes import BuildSides

    cfg = _m4raw_cfg(normalize_kspace=False, **overrides)
    split = _m4raw_files(tmp_path, ["2022061001_T101.h5", "2022061002_T101.h5"])

    def build(sides):
        DatasetInstantiator._create_m4raw_repetition(cfg, *split, None, None, sides=sides)

    _one_sided_refusal(build, unbuilt=unbuilt)
    with pytest.raises(ValueError, match=match):
        build(BuildSides.BOTH)


@pytest.mark.parametrize("sides", ["train", "val"])
def test_a_one_sided_m4raw_build_reads_the_built_side_only(tmp_path, sides) -> None:
    """The unbuilt side's file does not exist, so reading its header would raise."""
    from spectramr.data.builders.dataset_routes import BuildSides

    train, val = _m4raw_files(tmp_path, ["2022061001_T101.h5", "2022061002_T101.h5"])
    Path((val if sides == "train" else train)[0]["primary_path"]).unlink()
    built = DatasetInstantiator._create_m4raw_repetition(
        _m4raw_cfg(normalize_kspace=False), train, val, None, None, sides=BuildSides(sides)
    )
    assert [d is not None for d in built] == [sides == "train", sides == "val"]


@pytest.mark.parametrize("sides", ["train", "val"])
def test_contrast_aware_constructs_only_the_requested_side(monkeypatch, sides) -> None:
    from spectramr.data.builders.dataset_routes import BuildSides

    seen = _sided_stub(
        monkeypatch, "ContrastAwarePairedDataset", lambda **kw: kw["index"][0]["file_id"]
    )
    cfg = _Cfg(dataset_type="contrast_aware_paired")
    cfg.input_contrast = SimpleNamespace(model_dump=lambda: {"name": "ULF", "normalization": "none"})
    cfg.target_contrast = SimpleNamespace(model_dump=lambda: {"name": "HF", "normalization": "none"})
    train = [{"primary_path": "/d/t.nii", "file_id": "t"}]
    val = [{"primary_path": "/d/v.nii", "file_id": "v"}]

    def build(s):
        seen["built"].clear()
        seen["refused"].clear()
        DatasetInstantiator._create_contrast_aware(cfg, train, val, None, None, sides=BuildSides(s))
        return list(seen["built"]), list(seen["refused"])

    both, _ = build("both")
    built, refused = build(sides)
    assert built == [c for c in both if c[0] == sides[0]]
    assert refused == [c for c in both if c[0] != sides[0]]


def test_create_datasets_passes_sides_only_to_one_sided_creators(monkeypatch) -> None:
    from spectramr.data.builders import dataset_routes as registry
    from spectramr.data.builders.dataset_routes import BuildSides

    DatasetInstantiator._ensure_registered()
    assert {n for n, c in registry.DATASET_REGISTRY.items() if c.one_sided} >= {
        "m4raw",
        "nifti",
        "nifti_paired",
        "dicom",
        "mrixfields",
        "contrast_aware_paired",
    }
    seen: list = []
    monkeypatch.setitem(
        registry.DATASET_REGISTRY,
        "m4raw",
        registry.DatasetCreator(
            "m4raw", lambda *a, **kw: seen.append(kw) or (None, "v"), indexed=True, one_sided=True
        ),
    )
    out = DatasetInstantiator.create_datasets(
        _m4raw_cfg(dataset_type="m4raw"), [], [], None, None, sides=BuildSides.VAL, seed_plan=SeedPlan(master=0)
    )
    assert out == (None, "v") and seen == [{"sides": BuildSides.VAL}]



def test_coil_plan_for_an_unchained_build_is_the_chain_free_plan(monkeypatch):
    from spectramr.data.plane_spec.coil_plan import plan_without_chain
    from tests.unit.data.plane_spec._settings import make_settings

    config = make_settings().data
    monkeypatch.setattr(DatasetInstantiator, "_coil_plan", (config, None))
    assert DatasetInstantiator._coil_plan_for(config) == plan_without_chain(config)


def test_a_chain_without_its_coil_plan_raises_naming_the_split():
    from tests.unit.data.plane_spec._settings import make_settings

    config = make_settings().data
    with pytest.raises(ValueError, match="without the chain's coil_plan"):
        DatasetInstantiator.create_datasets(config, [], [], object(), None, seed_plan=SeedPlan(master=0))
    assert DatasetInstantiator._coil_plan == (None, None)


def test_coil_plan_for_a_plan_bound_to_another_config_raises(monkeypatch):
    from tests.unit.data.plane_spec._settings import make_settings

    config = make_settings().data
    monkeypatch.setattr(DatasetInstantiator, "_coil_plan", (make_settings().data, object()))
    with pytest.raises(ValueError, match="another config"):
        DatasetInstantiator._coil_plan_for(config)


def test_the_mrixfields_route_is_refused_by_name() -> None:
    from spectramr.data.builders.dataset_routes import get_dataset_creator
    from spectramr.data.plane_spec.errors import PlaneRefused

    DatasetInstantiator._ensure_registered()
    creator = get_dataset_creator("mrixfields")
    assert creator is not None
    with pytest.raises(PlaneRefused, match="mrixfields"):
        creator.fn(None, [], [], None, None)
