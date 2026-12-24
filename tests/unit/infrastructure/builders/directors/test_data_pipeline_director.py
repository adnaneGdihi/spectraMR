"""Tests for DataPipelineDirector's BuilderContext migration (cached-cascade WS-D).

``DataPipelineDirector`` is one of the ``(config)``-only builders migrated to
the canonical ``def __init__(self, ctx: BuilderContext)`` shape behind the
:func:`spectramr.infrastructure.builders.context.accepts_builder_context` shim.
These tests pin both construction paths:

* legacy ``DataPipelineDirector(config)`` (what ~all call sites still pass), and
* canonical ``DataPipelineDirector(BuilderContext(config=config))``,

and assert they produce equivalent state (same stored ``._config``).
"""

from __future__ import annotations

import textwrap
import types
import warnings
from unittest.mock import patch

import pytest
import torch
from torch.utils.data import DataLoader

from spectramr.config.settings import TrainingSettings
from spectramr.core.seeding import SeedPlan
from spectramr.core.worker_policy import WorkerDecision
from spectramr.data.builders.loader_plan import pin_memory_decision, resolve_loader_plan
from spectramr.data.plane import director_build
from spectramr.infrastructure.builders.context import BuilderContext
from spectramr.infrastructure.builders.directors.data_pipeline_director import (
    DataPipelineDirector,
    resolve_sfc_expose_flags,
    strided_validation_subset,
)
from tests.utils.data_config_stub import DataConfigStub


@pytest.fixture(autouse=True)
def _record_less_stand_ins_skip_the_split_guard(monkeypatch):
    """These tests stub ``create_datasets`` with record-less stand-ins, often ``(dummy, dummy)``.

    The split guard is pinned in ``test_data_pipeline_director_split_guard.py``; here it would
    only refuse the stand-ins, not the behaviour under test.
    """
    from spectramr.data.splits import split_guard

    monkeypatch.setattr(split_guard, "served_split_records", lambda *_a, **_k: {"train": [], "val": []})


def _stub_train(captured: dict):
    """Replace the plane train loader build, recording the route and the resolved request."""

    def _train(route, request, *, plan):
        captured.update(route=route, request=request)
        return DataLoader(request.dataset, batch_size=1)

    return patch.object(director_build, "build_plane_train_loader", _train)


def _v1_manifest(tmp_path, rows, name="m.json", builder="manifest_from_files"):
    """The crate's manifest v1 of ``rows`` (empty files under ``tmp_path``), as a path string."""
    from spectramr.data.index.manifest_v1 import write_v1

    for row in rows:
        (tmp_path / row["path"]).touch()
        if "target_path" in row:
            (tmp_path / row["target_path"]).touch()
    return str(write_v1(builder, tmp_path, "flat_nifti", rows, tmp_path / name))


def _field_manifest(tmp_path, fields=(0.1, 3.0, 7.0), name="m.json", subjects=None):
    """One ``.nii`` row per field strength (``subjects``: one subject per row, default one each)."""
    rows = [
        {
            "path": f"s1_{f}.nii" if subjects is None else f"s{i}.nii",
            "subject_id": f"s1_{f}" if subjects is None else f"s{i}",
            "contrast": "T1w",
            "field_strength": f,
        }
        for i, f in enumerate(fields)
    ]
    return _v1_manifest(tmp_path, rows, name)


def _paired_manifest(tmp_path, name="paired.json"):
    """A train pair and a validation pair, as a manifest v1 whose ``split_hint`` declares the sides."""
    rows = [
        {
            "path": f"{a}.nii", "target_path": f"{b}.nii", "subject_id": subject, "contrast": "synth_lq",
            "target_contrast": "synth_hq", "pairing_status": "paired", "split_hint": hint,
        }
        for a, b, subject, hint in (("a", "b", "s1", "train"), ("c", "d", "s2", "val"))
    ]
    return _v1_manifest(tmp_path, rows, name, "manifest_from_pairs")


class TestResolveSfcExposeFlags:
    """The SFC/fMRI-keys wrapper trigger must exclude the mrixfields dataset, which
    emits field_strength itself (#9 — avoid stacking a spurious fMRI wrapper)."""

    def test_mrixfields_field_strength_does_not_trigger_wrapper(self) -> None:
        cfg = types.SimpleNamespace(
            dataset_type="mrixfields", expose_field_strength=True
        )
        flags = resolve_sfc_expose_flags(cfg)
        assert flags["expose_field_strength"] is False
        assert not any(flags.values())  # nothing else set -> wrapper NOT activated

    def test_non_mrixfields_field_strength_still_triggers(self) -> None:
        # An fMRI/SFC arm that genuinely needs the wrapper is unaffected.
        cfg = types.SimpleNamespace(dataset_type="nifti", expose_field_strength=True)
        flags = resolve_sfc_expose_flags(cfg)
        assert flags["expose_field_strength"] is True
        assert any(flags.values())

    def test_mrixfields_other_expose_keys_preserved(self) -> None:
        # Only field_strength is excluded for mrixfields; other expose_* keys (if a
        # future arm set them) are still honored.
        cfg = types.SimpleNamespace(
            dataset_type="mrixfields", expose_field_strength=True, expose_site_id=True
        )
        flags = resolve_sfc_expose_flags(cfg)
        assert flags["expose_field_strength"] is False
        assert flags["expose_site_id"] is True

    def test_defaults_all_false(self) -> None:
        flags = resolve_sfc_expose_flags(
            types.SimpleNamespace(dataset_type="synthetic")
        )
        assert not any(flags.values())

    def test_the_flags_are_real_on_a_real_settings_object(self, tmp_path) -> None:
        """Drive the ACTUAL schema, not a stand-in.

        The four tests above set FLAT ``expose_*`` attributes on a
        ``SimpleNamespace``, which has whatever attribute you give it. Phase 9a
        moved those keys into a ``data.expose:`` sub-block, so on a real
        ``DataConfigSchema`` every flat read returned ``False`` -- and because
        the read is by string it never raised. The wrapper silently stopped
        being constructed for the six arms that ask for it while these four
        tests stayed green. Only a resolved settings object can tell
        "the flags are off" from "the reader is looking in the wrong place".

        The fixture declares the sub-block directly. It used to declare the
        flat spelling and lean on the fold to relocate it, but those records
        are retired now (posture ``raise``), so a flat declaration no longer
        loads at all -- which is what
        ``test_the_retired_flat_spelling_is_refused`` pins.
        """
        import textwrap

        config_file = tmp_path / "sfc.yaml"
        config_file.write_text(textwrap.dedent("""
                config_version: '1.0'
                model: {model_type: standard_unet, in_channels: 1, out_channels: 1}
                training: {training_mode: reconstruction, epochs: 1}
                optimization: {optimizer: {type: adam, learning_rate: 0.001}}
                logging: {sinks: {dir: /tmp/logs}}
                data:
                  dataset_type: nifti
                  sampling:
                    patch_size: [32, 32, 1]
                  loader:
                    batch_size: 2
                  expose:
                    site_id: true
                    glm_design_matrix: true
                """))
        settings = TrainingSettings.from_yaml(config_file)

        # They resolve on the canonical path...
        assert settings.data.expose.site_id is True
        assert settings.data.expose.glm_design_matrix is True
        # ...and the resolver must find them there, under their legacy key names
        # (which are the wrapper's kwarg contract).
        flags = resolve_sfc_expose_flags(settings.data)
        assert flags["expose_site_id"] is True
        assert flags["expose_glm_design_matrix"] is True
        assert any(flags.values())  # <- what actually constructs the wrapper

    def test_the_retired_flat_spelling_is_refused(self, tmp_path) -> None:
        """The other half of the same fact: the flat key is gone, not folded.

        Without this, the test above would pass equally well if the flat
        spelling still loaded -- it only asserts the canonical one works.

        ``glm_design_matrix`` specifically: retirement is per RENAMES record,
        not per block. Of the eight ``expose_*`` records only this one is
        posture ``raise``; the other seven still fold because the corpus still
        declares them. Picking any of those seven would make this test assert
        the opposite of what it says.
        """
        import textwrap

        config_file = tmp_path / "flat.yaml"
        config_file.write_text(textwrap.dedent("""
                config_version: '1.0'
                model: {model_type: standard_unet, in_channels: 1, out_channels: 1}
                training: {training_mode: reconstruction, epochs: 1}
                optimization: {optimizer: {type: adam, learning_rate: 0.001}}
                logging: {sinks: {dir: /tmp/logs}}
                data:
                  dataset_type: nifti
                  sampling:
                    patch_size: [32, 32, 1]
                  loader:
                    batch_size: 2
                  expose_glm_design_matrix: true
                """))
        # pydantic's ValidationError subclasses ValueError; matching on the
        # base avoids an import this module does not otherwise need.
        with pytest.raises(ValueError, match="expose_glm_design_matrix"):
            TrainingSettings.from_yaml(config_file)


# Manifests in this module name these files relative to the project root; the
# resolver refuses a path that does not exist, so they exist under a pinned root.
_MANIFEST_FILES = ("s1_0.1.nii", "s1_3.0.nii", "s1_7.0.nii", "a.nii", "b.nii")


def _volume_mapped(tensor):
    """A TensorDataset standing in for an mrixfields all_slices set, which must expose its map.

    One volume per sample: the sampler needs a valid map, not a realistic sharing structure.
    """
    from torch.utils.data import TensorDataset

    class _Stub(TensorDataset):
        def __init__(self, t):
            super().__init__(t)
            self._index_map = [(i, 0) for i in range(len(self))]
            self._max_resident_volumes = 2

        def container_volume_paths(self):
            return [frozenset({f"v{i}"}) for i in range(len(self))]

    return _Stub(tensor)


@pytest.fixture(autouse=True)
def _manifest_files_exist(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("PROJECT_ROOT", str(tmp_path))
    (tmp_path / "data").mkdir(exist_ok=True)  # the configs' default data_root
    monkeypatch.chdir(tmp_path)  # an empty manifest data_root still falls back to the CWD
    for name in _MANIFEST_FILES:
        (tmp_path / name).touch()


@pytest.fixture
def settings(tmp_path) -> TrainingSettings:
    """Minimal real ``TrainingSettings`` (synthetic data, no manifest needed)."""
    config_yaml = textwrap.dedent("""
        config_version: '1.0'
        model:
          model_type: standard_unet
          in_channels: 1
          out_channels: 1

        training:
          training_mode: reconstruction
          epochs: 1

        optimization:
          optimizer:
            type: adam
            learning_rate: 0.001

        logging:
          sinks:
            dir: /tmp/logs
          tensorboard_enabled: false

        data:
          dataset_type: synthetic
          sampling:
            patch_size: [32, 32, 1]
          loader:
            batch_size: 2
        """)
    config_file = tmp_path / "config.yaml"
    config_file.write_text(config_yaml)
    return TrainingSettings.from_yaml(str(config_file))


def test_init_accepts_legacy_config(settings: TrainingSettings) -> None:
    """Legacy ``DataPipelineDirector(config)`` keeps working via the shim."""
    director = DataPipelineDirector(settings)
    assert director._config is settings


def test_init_accepts_builder_context(settings: TrainingSettings) -> None:
    """Canonical ``DataPipelineDirector(BuilderContext(config=...))`` works."""
    director = DataPipelineDirector(BuilderContext(config=settings))
    assert director._config is settings


def test_both_forms_produce_equivalent_state(settings: TrainingSettings) -> None:
    """Both construction shapes store the identical config SSOT object."""
    legacy = DataPipelineDirector(settings)
    canonical = DataPipelineDirector(BuilderContext(config=settings))
    assert legacy._config is canonical._config is settings


def test_legacy_path_is_silent(settings: TrainingSettings) -> None:
    """Migration shim must not emit a DeprecationWarning on the legacy form.

    The repo promotes ``spectramr.*`` ``DeprecationWarning`` to a test error;
    the default (``warn=False``) shim must stay silent so existing callers
    do not break.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        DataPipelineDirector(settings)  # must not raise


def test_init_marked_as_accepting_builder_context() -> None:
    """The decorator stamps the marker the fitness check reads."""
    assert (
        getattr(DataPipelineDirector.__init__, "__accepts_builder_context__", False)
        is True
    )


def test_build_dataloaders_forwards_num_workers_to_train_queue(
    settings: TrainingSettings,
) -> None:
    """``num_workers`` must reach the *training* route, not just the val loader."""
    from torch.utils.data import TensorDataset

    from spectramr.data.builders.dataset_instantiator import DatasetInstantiator

    dummy = TensorDataset(torch.zeros(4, 1, 8, 8))
    captured: dict = {}
    with (
        patch.object(
            DatasetInstantiator, "create_datasets", staticmethod(lambda *_a, **_k: (dummy, dummy))
        ),
        _stub_train(captured),
    ):
        DataPipelineDirector(settings).build_dataloaders(num_workers=2, pin_memory=False)

    # 2 is below the default (4) and below any share the reserve leaves, so it
    # distinguishes the forwarded value from a re-read of the config.
    assert captured["request"].num_workers == 2



def test_the_digital_twin_flag_reaches_both_chains(tmp_path) -> None:
    """``physics`` is a run-level block. The director handed the transform builder a
    data-only proxy, so ``physics.digital_twin.apply_as_transform`` was never read."""
    from unittest.mock import patch

    from spectramr.data.builders.dataset_instantiator import DatasetInstantiator
    config_file = tmp_path / "config.yaml"
    config_file.write_text(
        textwrap.dedent("""
        config_version: '1.0'
        model: {model_type: standard_unet, in_channels: 1, out_channels: 1}
        training: {training_mode: reconstruction, epochs: 1}
        optimization: {optimizer: {type: adam, learning_rate: 0.001}}
        logging: {sinks: {dir: /tmp/logs}, tensorboard_enabled: false}
        physics:
          field_strength: 0.3
          digital_twin: {apply_as_transform: true}
        data:
          dataset_type: synthetic
          sampling:
            patch_size: [32, 32, 1]
          loader:
            batch_size: 2
          acquisition: {phase_encode_axis: -1, acquired_pe_lines: {T1: 32}}
        """)
    )
    st = TrainingSettings.from_yaml(str(config_file))
    chains: dict = {}

    def _capture(_data, _train_idx, _val_idx, train_tf, val_tf, **_kw):
        chains.update(train=train_tf, val=val_tf)
        raise StopIteration

    with (
        patch.object(DatasetInstantiator, "create_datasets", staticmethod(_capture)),
        pytest.raises(StopIteration),
    ):
        DataPipelineDirector(st).build_dataloaders(num_workers=0, pin_memory=False)

    for name, chain in chains.items():
        assert "DigitalTwinDegradation" in [type(t).__name__ for t in chain.transforms], name


# ── F4 (smoke 2026-06-16): oracle_bssfp must self-index, not load_index ─


def test_self_indexed_types_include_oracle_bssfp() -> None:
    """The skip-set names oracle_bssfp alongside the synthetic / generated types."""
    from spectramr.infrastructure.builders.directors.data_pipeline_director import (
        _self_indexed_dataset_types,
    )

    skip_set = _self_indexed_dataset_types()
    assert "oracle_bssfp" in skip_set
    # ``graph_mri`` was dropped 2026-08-04: it was canonical and listed here, but
    # no branch in DatasetInstantiator ever constructed it, so this entry
    # described skip-the-manifest-pre-split behaviour for a config that could
    # never load. See test_self_indexed_types_are_all_canonical below, which
    # makes the whole set self-checking against the dataset-type SSOT.
    assert {"preprocessed", "synthetic", "npy_slice", "pde_synthetic"} <= skip_set


def test_skip_set_is_derived_not_restated() -> None:
    """The skip-set must equal the registry's self-indexed routes, both ways.

    The hand-written frozenset this replaced held 5 of 12, so 7 types fell
    through to the fastMRI H5 pre-split. Subset in one direction is not enough:
    that is exactly the shape the stale list satisfied for two months.
    """
    from spectramr.data.builders.dataset_instantiator import DatasetInstantiator
    from spectramr.data.builders.dataset_routes import DATASET_REGISTRY
    from spectramr.infrastructure.builders.directors.data_pipeline_director import (
        _self_indexed_dataset_types,
    )

    DatasetInstantiator._ensure_registered()
    assert DATASET_REGISTRY, "registry empty -- this test would assert nothing"
    from_registry = {n for n, e in DATASET_REGISTRY.items() if not e.indexed}
    assert _self_indexed_dataset_types() == from_registry


def test_skip_set_survives_importing_the_director_first() -> None:
    """Resolving the skip-set must not depend on who imported what first.

    ``dataset_instantiator`` (which populates the registry) is imported lazily
    inside ``build_dataloaders``, so a module-level comprehension would evaluate
    against an EMPTY registry -- an empty skip-set makes every type run the
    pre-split, regressing the 45 live synthetic / npy_slice / preprocessed arms
    that work today. Assert the accessor populates rather than assumes.
    """
    import subprocess
    import sys

    # A fresh interpreter that imports ONLY the director, never the instantiator.
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "from spectramr.infrastructure.builders.directors import "
            "data_pipeline_director as d; "
            "print(len(d._self_indexed_dataset_types()))",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert int(proc.stdout.strip().splitlines()[-1]) > 5, (
        "skip-set resolved to <=5 names in a fresh interpreter -- the registry "
        "was not populated, so the derivation silently fell back to the drift"
    )


def _oracle_settings(tmp_path) -> TrainingSettings:
    config_yaml = textwrap.dedent("""
        config_version: '1.0'
        model:
          model_type: standard_unet
          in_channels: 1
          out_channels: 1
        training:
          training_mode: reconstruction
          epochs: 1
        optimization:
          optimizer:
            type: adam
            learning_rate: 0.001
        logging:
          sinks:
            dir: /tmp/logs
          tensorboard_enabled: false
        data:
          dataset_type: oracle_bssfp
          oracle_bssfp: {enabled: true, b0_map: /tmp/b0.nii}
          sampling:
            patch_size: [32, 32, 1]
          loader:
            batch_size: 2
        """)
    config_file = tmp_path / "oracle_config.yaml"
    config_file.write_text(config_yaml)
    return TrainingSettings.from_yaml(str(config_file))


def test_oracle_bssfp_skips_fastmri_manifest_loading(tmp_path) -> None:
    """REGRESSION: oracle_bssfp must NOT be routed through ManifestLoader's
    fastMRI splitter (which raised at ``_build_on_the_fly_index``). It builds
    its own index in DatasetInstantiator, so the manifest-loading branch is
    skipped entirely."""
    from torch.utils.data import TensorDataset

    from spectramr.data.builders.dataset_instantiator import DatasetInstantiator
    from spectramr.data.index.manifest_loader import ManifestLoader

    settings = _oracle_settings(tmp_path)
    dummy = TensorDataset(torch.zeros(4, 1, 8, 8))

    def _must_not_call(*_a, **_k):
        raise AssertionError("load_index called for oracle_bssfp — F4 skip-set regression")

    with (
        patch.object(
            DatasetInstantiator, "create_datasets", staticmethod(lambda *_a, **_k: (dummy, dummy))
        ),
        _stub_train({}),
        patch.object(ManifestLoader, "load_index", staticmethod(_must_not_call)),
    ):
        director = DataPipelineDirector(settings)
        train_loader, _ = director.build_dataloaders(num_workers=0, pin_memory=False)

    assert train_loader is not None


def test_validation_loader_uses_no_worker_fanout(tmp_path) -> None:
    # REGRESSION (cohort-wide validation OOM, 2026-07): whole-volume validation
    # walks every slice of every val volume, each a fresh ~226 MB decode. Building
    # the val loader with the *training* ``num_workers`` made each val worker decode
    # a SEPARATE volume in parallel at the first validation, on top of the resident
    # persistent train workers -> host-RAM cgroup oom_kill before any metric was
    # written (``num_validation_batches`` caps the loop, not the spawn-time
    # prefetch fan-out). The val loader must load in the main process
    # (``num_workers == 0``); training keeps its full fan-out.
    from torch.utils.data import TensorDataset

    from spectramr.data.builders.dataset_instantiator import DatasetInstantiator

    mpath = _paired_manifest(tmp_path)
    cfg_file = tmp_path / "cfg.yaml"
    cfg_file.write_text(textwrap.dedent(f"""
        config_version: '1.0'
        model: {{model_type: standard_unet, in_channels: 1, out_channels: 1}}
        training: {{training_mode: reconstruction, epochs: 1}}
        optimization: {{optimizer: {{type: adam, learning_rate: 0.001}}}}
        logging: {{sinks: {{dir: /tmp/logs}}, tensorboard_enabled: false}}
        data:
          dataset_type: nifti_paired
          source:
            paired_manifest_path: {mpath}
          sampling:
            patch_size: [32, 32, 1]
          loader:
            batch_size: 2
            num_workers: 4
            persistent_workers: true
            prefetch_factor: 2
          modes: {{train: {{sampler: {{type: full}}}}}}
        """))
    st = TrainingSettings.from_yaml(str(cfg_file))
    dummy = TensorDataset(torch.zeros(4, 1, 8, 8))

    def _fake_create(*_a, **_k):
        return dummy, dummy

    captured: dict = {}
    with (
        patch.object(DatasetInstantiator, "create_datasets", staticmethod(_fake_create)),
        _stub_train(captured),
    ):
        director = DataPipelineDirector(st)
        # The train fan-out is clamped to this host's core share; pin the share so the
        # assertion below is about the validation guard, not the CI node's core count.
        with patch(
            "spectramr.data.builders.loader_plan.clamp_worker_count",
            side_effect=lambda declared, *_a, reserved_cores, **_k: WorkerDecision(
                declared, declared, None, False, "pinned by the test", reserved_cores
            ),
        ):
            _, val_loader = director.build_dataloaders(num_workers=4)

    # Training keeps its full worker fan-out ...
    assert captured["request"].num_workers == 4
    # ... but validation loads in the main process: no second worker pool, so no
    # parallel per-worker volume decode that OOM-kills the host at first validation.
    assert val_loader.num_workers == 0
    # persistent_workers / prefetch auto-disable at num_workers == 0.
    assert getattr(val_loader, "persistent_workers", False) is False


def test_full_sampler_bypasses_tio_queue_for_training(tmp_path) -> None:
    # Full-slice training: ``modes.train.sampler.type='full'`` (whole-volume, no patching)
    # must route TRAINING through the queue-free loader, like validation,
    # not the patch tio.Queue. Fixes the ULF 'patches of a slice' symptom + the queue
    # patch-filter silently dropping small (ADC) subjects below patch_size. Mirrors the
    # npy_slice/mrixfields bypass.
    import textwrap

    import torch
    from torch.utils.data import TensorDataset

    from spectramr.data.builders.dataset_instantiator import DatasetInstantiator

    mpath = _paired_manifest(tmp_path)
    cfg_file = tmp_path / "cfg.yaml"
    cfg_file.write_text(textwrap.dedent(f"""
        config_version: '1.0'
        model: {{model_type: standard_unet, in_channels: 1, out_channels: 1}}
        training: {{training_mode: reconstruction, epochs: 1}}
        optimization: {{optimizer: {{type: adam, learning_rate: 0.001}}}}
        logging: {{sinks: {{dir: /tmp/logs}}, tensorboard_enabled: false}}
        data:
          dataset_type: nifti_paired
          source:
            paired_manifest_path: {mpath}
          sampling:
            patch_size: [32, 32, 1]
          loader:
            batch_size: 2
          modes:
            train:
              sampler: {{type: full}}
        """))
    st = TrainingSettings.from_yaml(str(cfg_file))
    dummy = TensorDataset(torch.zeros(4, 1, 8, 8))
    captured: dict = {}

    def _fake_create(*_a, **_k):
        return dummy, dummy

    with (
        patch.object(
            DatasetInstantiator, "create_datasets", staticmethod(_fake_create)
        ),
        _stub_train(captured),
    ):
        director = DataPipelineDirector(st)
        train_loader, val_loader = director.build_dataloaders()

    assert captured["route"] == "full_slice"  # no patch queue under 'full'
    assert train_loader is not None and val_loader is not None


class TestBuildDataloadersKnobs:
    """Loader-knob wiring (2026-07-02, pitfall #15)."""

    def test_num_workers_default_is_none_not_zero(self) -> None:
        """``build_dataloaders`` must resolve ``num_workers`` from config when
        the caller omits it — the old ``= 0`` default silently forced a
        single-process loader despite ``data.num_workers`` (default 4)."""
        import inspect

        sig = inspect.signature(DataPipelineDirector.build_dataloaders)
        assert sig.parameters["num_workers"].default is None

    def test_build_dataloaders_wires_persistent_and_prefetch(self) -> None:
        """Source pin: the train request carries the plan's persistence and prefetch, and the
        plan reads each knob off the canonical ``data.loader`` sub-block."""
        import inspect

        request = inspect.getsource(DataPipelineDirector._train_route_and_request)
        assert "persistent=plan.persistent_train," in request
        assert "prefetch=plan.prefetch_factor," in request
        # Pinned on the receiver (`data_config.loader.<knob>`), not on one `getattr` spelling.
        plan_src = inspect.getsource(resolve_loader_plan)
        for knob in (
            "num_workers",
            "persistent_workers",
            "prefetch_factor",
        ):
            assert (
                f'data_config.loader, "{knob}"' in plan_src
                or f"data_config.loader.{knob}" in plan_src
            ), f"{knob} is no longer read off data_config.loader"
        assert "resolve_plain_prefetch(data_config.loader.prefetch_factor)" in plan_src
        assert "data_config.loader.pin_memory" in inspect.getsource(pin_memory_decision)


# ── WS4: build_dataloaders honors data.pin_memory (default None → read config) ─


def test_build_dataloaders_pin_memory_defaults_to_none():
    """The default must be ``None`` (→ read ``data.pin_memory``), not a hardcoded
    ``True`` that silently ignores an explicit ``pin_memory: false``."""
    import inspect

    sig = inspect.signature(DataPipelineDirector.build_dataloaders)
    assert sig.parameters["pin_memory"].default is None


# ── #171: capped validation samples a strided spread, not the first N slices ──


class TestStridedValidationSubset:
    """``strided_validation_subset`` spreads a CAPPED val subsample across the
    dataset so the tissue-seg metrics stop grading the first N adjacent
    (background) slices of one volume (#171). Deterministic; preserves the
    ``num_validation_batches`` compute budget; a no-op when validation is
    uncapped so full-val runs are byte-identical."""

    @staticmethod
    def _cfg(num_validation_batches=None, num_samples=None):
        # Phase 10a moved both caps under `validation.loader`; the production
        # reader takes `validation_cfg.loader.num_batches` / `.num_samples`, so a
        # flat stand-in models a shape the schema no longer has.
        return types.SimpleNamespace(
            loader=types.SimpleNamespace(
                num_batches=num_validation_batches, num_samples=num_samples
            )
        )

    def test_num_batches_cap_strides_across_the_set(self) -> None:
        ds = list(range(100))
        cfg = self._cfg(num_validation_batches=4)
        out = strided_validation_subset(ds, cfg, val_batch_size=2)
        # target = 4 batches * bs 2 = 8 kept samples.
        #
        # These values changed with B9 (#171 residual). They used to be
        # [0, 12, 24, 36, 48, 60, 72, 84] — a fixed stride of 100 // 8 = 12,
        # which stops at 84 and never grades indices 85..99. The endpoint-
        # inclusive form pins BOTH ends, so the same 8 samples now span the
        # whole set. The old expectation encoded the defect.
        assert len(out) == 8
        assert list(out.indices) == [0, 14, 28, 42, 57, 71, 85, 99]
        assert max(out.indices) == 99

    def test_num_samples_cap_when_batches_unset(self) -> None:
        ds = list(range(100))
        cfg = self._cfg(num_samples=5)
        out = strided_validation_subset(ds, cfg, val_batch_size=4)
        # Was [0, 20, 40, 60, 80] under the fixed stride — the last fifth of the
        # set was unreachable. See the note above.
        assert len(out) == 5
        assert list(out.indices) == [0, 25, 50, 74, 99]

    def test_uncapped_returns_dataset_unchanged(self) -> None:
        ds = list(range(100))
        cfg = self._cfg()  # neither cap set → full val
        assert strided_validation_subset(ds, cfg, val_batch_size=2) is ds

    def test_cap_larger_than_dataset_is_a_noop(self) -> None:
        ds = list(range(6))
        cfg = self._cfg(num_validation_batches=1000)
        assert strided_validation_subset(ds, cfg, val_batch_size=2) is ds

    def test_iterable_dataset_without_len_returns_unchanged(self) -> None:
        class _NoLen:
            def __getitem__(self, i):  # pragma: no cover - never indexed here
                return i

        ds = _NoLen()
        cfg = self._cfg(num_validation_batches=4)
        assert strided_validation_subset(ds, cfg, val_batch_size=2) is ds

    def test_none_validation_cfg_returns_unchanged(self) -> None:
        ds = list(range(100))
        assert strided_validation_subset(ds, None, val_batch_size=2) is ds

    def test_mrixfields_layout_spreads_across_containers_and_full_depth(self) -> None:
        """Semantic coverage on the mrixfields ``all_slices`` layout (PR #399).

        ``MRIXFieldsPairedDataset.__len__`` for ``slice_mode='all_slices'`` is
        ``len(_index_map)``, where ``_index_map`` is CONTAINER-MAJOR:
        ``[(c, s) for c in containers for s in foreground_slices(c)]`` — every
        foreground slice of container 0, then container 1, ... So capping the val
        loop by taking the first N *contiguous* batches grades the first ~N slices
        of ONE field-pair of ONE subject, and because foreground starts at the
        brain base those are bottom-of-stack slices — the "not central only /
        include all slices" concern behind the 2026-07-19 cohort cap.

        The flat-index tests above pin the stride arithmetic; this pins the
        property that MATTERS on the real layout: the strided prefix decodes to
        many DISTINCT containers AND spans the full base->top slice-depth range,
        not a single container and not a central band. Container extents VARY
        (real volumes differ in foreground depth) so a stride aligned to a fixed
        container size cannot collapse every pick onto the same slice index.
        """
        # 30 containers, deliberately unequal foreground-slice counts.
        fg_counts = [
            187, 203, 156, 241, 198, 172, 219, 165, 230, 144,
            211, 189, 178, 225, 160, 199, 183, 236, 151, 207,
            194, 168, 222, 175, 213, 158, 228, 190, 164, 216,
        ]  # fmt: skip
        index_map = [(c, s) for c, cnt in enumerate(fg_counts) for s in range(cnt)]
        cfg = self._cfg(num_validation_batches=8)  # target = 8 * bs(2) = 16 kept
        out = strided_validation_subset(index_map, cfg, val_batch_size=2)
        kept = list(out)
        assert len(kept) == 16

        # Coverage across field-pairs/subjects: not one contiguous slab.
        distinct_containers = {c for c, _ in kept}
        assert len(distinct_containers) >= 10, (
            "capped mrixfields validation must span many containers "
            f"(subjects/field-pairs), got {sorted(distinct_containers)}"
        )
        # Coverage across slice depth: reaches near the base AND the upper stack,
        # so it is neither central-only nor bottom-only.
        depth_frac = sorted(s / fg_counts[c] for c, s in kept)
        assert depth_frac[0] < 0.15, f"never samples the brain base: {depth_frac}"
        assert depth_frac[-1] > 0.60, f"never samples the upper stack: {depth_frac}"
        assert not all(
            0.40 <= f <= 0.60 for f in depth_frac
        ), f"collapsed to a central band: {depth_frac}"


from typing import ClassVar  # noqa: E402


class TestSliceSamplerSelection:
    """``_build_slice_sampler`` decides whether the expensive epoch order applies.

    Returning ``None`` is a genuine not-applicable (nothing to amortise), not a silent
    degradation — the caller then uses ordinary shuffling. The sampler itself raises
    when ITS preconditions are violated, so the two failure modes stay distinct.
    """

    def test_builds_a_sampler_for_a_slice_expanded_dataset(self) -> None:
        from spectramr.data.volume_blocked_sampler import VolumeBlockedSliceSampler
        from spectramr.infrastructure.builders.directors.data_pipeline_director import (
            _build_slice_sampler,
        )

        class _DS:
            _index_map: ClassVar = [(0, 0), (0, 1), (1, 0), (1, 1)]
            _max_resident_volumes = 6

            def container_volume_paths(self):
                return [frozenset({"a", "b"}), frozenset({"b", "c"})]

        sampler = _build_slice_sampler(_DS(), seed=0)
        assert isinstance(sampler, VolumeBlockedSliceSampler)
        assert sorted(sampler) == [0, 1, 2, 3]

    def test_uses_the_datasets_resolved_budget_not_the_module_default(self) -> None:
        """The sampler must block for the budget the dataset's cache actually has.

        If they disagree the blocking buys nothing — it would pack blocks the cache
        cannot hold, which is the zero-hit-rate regime all over again.
        """
        from spectramr.infrastructure.builders.directors.data_pipeline_director import (
            _build_slice_sampler,
        )

        class _DS:
            _index_map: ClassVar = [(0, 0), (1, 0)]
            _max_resident_volumes = 11

            def container_volume_paths(self):
                return [frozenset({"a", "b"}), frozenset({"b", "c"})]

        assert _build_slice_sampler(_DS(), seed=0)._max_resident == 11

    def test_returns_none_when_there_is_nothing_to_amortise(self) -> None:
        from spectramr.infrastructure.builders.directors.data_pipeline_director import (
            _build_slice_sampler,
        )

        class _Central:
            _index_map: ClassVar[list] = []
            _max_resident_volumes = 6

            def container_volume_paths(self):
                return []

        class _Plain:
            pass

        assert _build_slice_sampler(_Central(), seed=0) is None
        assert _build_slice_sampler(_Plain(), seed=0) is None

    def test_a_wrapped_dataset_still_builds_the_volume_blocked_sampler(self) -> None:
        """Each index-preserving wrapper forwards the mapping of the dataset under it."""
        from spectramr.config.schemas.data import LatentDiffusionConfigSchema
        from spectramr.data.builders.lazy_encode import LazyEncodeWrapper
        from spectramr.data.builders.sfc_conformal_fmri_keys_wrapper import (
            SFCConformalFMRIKeysWrapper,
        )
        from spectramr.data.volume_blocked_sampler import VolumeBlockedSliceSampler
        from spectramr.infrastructure.builders.directors.data_pipeline_director import (
            _build_slice_sampler,
        )

        class _DS:
            _index_map: ClassVar = [(0, 0), (0, 1), (1, 0), (1, 1)]
            _max_resident_volumes = 6

            def __len__(self) -> int:
                return 4

            def container_volume_paths(self):
                return [frozenset({"a", "b"}), frozenset({"b", "c"})]

        lazy = LazyEncodeWrapper(
            inner=_DS(),
            config=LatentDiffusionConfigSchema(enabled=True, stage1_checkpoint="x.pt"),
            encoder=lambda x: x,
        )
        for wrapped in (
            SFCConformalFMRIKeysWrapper(_DS(), expose_site_id=True),
            lazy,
            SFCConformalFMRIKeysWrapper(lazy, expose_site_id=True),
        ):
            sampler = _build_slice_sampler(wrapped, seed=0, expects_volume_order=True)
            assert isinstance(sampler, VolumeBlockedSliceSampler), type(wrapped).__name__

    def test_an_all_slices_dataset_without_the_mapping_raises_not_shuffles(self) -> None:
        from spectramr.infrastructure.builders.directors.data_pipeline_director import (
            _build_slice_sampler,
        )

        class _Opaque:
            """A wrapper that hides the mapping of the dataset under it."""

            def __init__(self, inner) -> None:
                self.inner = inner

        with pytest.raises(ValueError, match="hides the container/volume mapping"):
            _build_slice_sampler(_Opaque(object()), seed=0, expects_volume_order=True)


def test_self_indexed_types_are_all_canonical() -> None:
    """The skip-set must not name a type that cannot exist.

    It listed ``graph_mri``, which no branch in ``DatasetInstantiator`` ever
    constructed -- so the entry described skip-the-manifest-pre-split behaviour
    for a config that could never load.
    """
    from spectramr.config.schemas.data import CANONICAL_DATASET_TYPES
    from spectramr.infrastructure.builders.directors.data_pipeline_director import (
        _self_indexed_dataset_types,
    )

    unknown = _self_indexed_dataset_types() - set(CANONICAL_DATASET_TYPES)
    assert not unknown, f"skip-set names non-canonical types: {unknown}"


def test_presplit_raises_for_a_self_indexed_type_that_is_not_skipped(tmp_path) -> None:
    """The consequence the skip prevents: an unusable dataset type.

    This is the half a membership assertion cannot show. A self-indexed type
    absent from the skip-set falls through to ``ManifestLoader.load_index``,
    which reads a v1 manifest; on an arm carrying no ``index_path`` it raises before the
    arm's own creator is ever called. ``cine`` sat in exactly that state -- its
    creator globs ``*4d.nii.gz`` from ``source.root`` and works, but no config
    shape could reach it.
    """
    import numpy as np

    from spectramr.data.index.cine_index import build_cine_index
    from spectramr.data.index.manifest_loader import ManifestLoader
    from spectramr.infrastructure.builders.directors.data_pipeline_director import (
        _self_indexed_dataset_types,
    )
    from tests.utils import nifti_fixture as nii

    nii.save(
        nii.Nifti1Image(np.zeros((8, 8, 3, 5), dtype="float32"), np.eye(4)),
        str(tmp_path / "patient001_4d.nii.gz"),
    )
    # The creator handles this root fine -- the pre-split is the only blocker.
    assert len(build_cine_index(str(tmp_path))) == 1

    cfg = DataConfigStub(dataset_type="cine", data_root=str(tmp_path))
    cfg.datasets = []
    with pytest.raises((ValueError, RuntimeError)):
        ManifestLoader.load_index(cfg, 0)

    # ...which is precisely why the director must not route cine here.
    assert "cine" in _self_indexed_dataset_types()


class TestSliceSamplerApplies:
    def test_only_a_dataset_naming_its_volumes_gets_the_blocked_order(self) -> None:
        from spectramr.infrastructure.builders.directors.data_pipeline_director import (
            _build_slice_sampler,
        )

        class _VolumeBacked:
            _index_map: ClassVar = [(0, 0), (1, 0), (2, 1)]
            _max_resident_volumes = 6

            def container_volume_paths(self):
                return [frozenset({"a"}), frozenset({"b"}), frozenset({"b"})]

        assert _build_slice_sampler(_VolumeBacked(), seed=0) is not None
        assert _build_slice_sampler(object(), seed=0) is None


class TestValidationWorkerKnob:
    """``validation.loader.num_workers`` (D7)."""

    def test_field_exists_and_defaults_to_one_background_thread(self) -> None:
        from spectramr.config.schemas.validation import ValidationLoaderConfigSchema

        field = ValidationLoaderConfigSchema.model_fields["num_workers"]
        assert field.default == 1

    def test_description_carries_the_memory_cost(self) -> None:
        """Raising it costs host memory, so the place a user reads must say so."""
        from spectramr.config.schemas.validation import ValidationLoaderConfigSchema

        desc = ValidationLoaderConfigSchema.model_fields["num_workers"].description
        assert desc is not None
        for token in ("volume", "memory"):
            assert token in desc.lower(), f"{token!r} missing from the description"

    def test_negative_is_rejected_by_the_schema(self) -> None:
        import pydantic

        from spectramr.config.schemas.validation import ValidationLoaderConfigSchema

        with pytest.raises(pydantic.ValidationError):
            ValidationLoaderConfigSchema(num_workers=-1)

    def test_knob_is_read_from_the_validation_block(self) -> None:
        import inspect

        src = inspect.getsource(DataPipelineDirector.build_dataloaders)
        assert "val_cfg.loader.num_workers" in inspect.getsource(resolve_loader_plan)
        assert "_val_num_workers = 0" not in src, "the hardcoded constant is back"


class TestStridedSubsetReachesTheTail:
    """#171 residual (B9): the stride form left the tail unreachable.

    ``range(0, total, total // target)[:target]`` starts correctly, but the
    INTEGER stride rounds down, so it exhausts ``target`` samples before reaching
    the end. Deterministic, every epoch, on every arm — the val reference was
    computed on a prefix of the set while the config asked for a spread.
    """

    @staticmethod
    def _cfg(num_batches=None, num_samples=None):
        loader = types.SimpleNamespace(num_batches=num_batches, num_samples=num_samples)
        return types.SimpleNamespace(loader=loader)

    @staticmethod
    def _indices(out):
        return list(out.indices)

    def test_the_last_sample_is_reachable(self) -> None:
        """The regression, at the plan's numbers: 1000 samples capped to 300."""
        ds = list(range(1000))
        out = strided_validation_subset(ds, self._cfg(num_samples=300), 1)
        idx = self._indices(out)
        assert idx[0] == 0
        assert idx[-1] == 999, (
            "the tail is unreachable; the old stride form stopped at 897 and the "
            "final 10.2% of the validation set was never graded"
        )

    def test_the_compute_budget_is_preserved(self) -> None:
        """The point of #171 is to spread the SAME budget, not to enlarge it."""
        ds = list(range(1000))
        out = strided_validation_subset(ds, self._cfg(num_samples=300), 1)
        assert len(self._indices(out)) == 300

    def test_small_ratios_lose_the_most_without_the_fix(self) -> None:
        """total=10, target=3 lost 30% under the stride form (last kept was 6).

        The midpoint is 4 rather than 5 because ``round`` is half-to-even and the
        exact value is 4.5. Deterministic and harmless — pinned so a later switch
        to ``int(x + 0.5)`` is a visible decision rather than silent drift in
        which samples the val reference is computed on.
        """
        out = strided_validation_subset(list(range(10)), self._cfg(num_samples=3), 1)
        assert self._indices(out) == [0, 4, 9]

    def test_a_single_sample_does_not_divide_by_zero(self) -> None:
        """``target - 1`` is the denominator; target=1 must not raise."""
        out = strided_validation_subset(list(range(1000)), self._cfg(num_samples=1), 1)
        assert self._indices(out) == [0]

    def test_indices_are_unique_and_ordered(self) -> None:
        """Rounding can collide as target approaches total. A duplicate index
        would grade the same sample twice and silently reweight the average."""
        for total, target in ((1000, 999), (100, 97), (50, 49), (7, 5)):
            out = strided_validation_subset(
                list(range(total)), self._cfg(num_samples=target), 1
            )
            idx = self._indices(out)
            assert len(idx) == len(set(idx)), f"duplicate index at {total}/{target}"
            assert idx == sorted(idx), f"unordered at {total}/{target}"
            assert idx[-1] <= total - 1

    def test_realised_count_is_logged(self, caplog) -> None:
        """The count is a MAXIMUM once rounding collides, so the run must report
        what it actually graded rather than let the reader assume the request."""
        import logging

        with caplog.at_level(logging.INFO):
            strided_validation_subset(list(range(1000)), self._cfg(num_samples=300), 1)
        assert "Strided validation subset" in caplog.text
        assert "first=0" in caplog.text
        assert "last=999" in caplog.text

    def test_uncapped_validation_is_still_untouched(self) -> None:
        """Full-val runs stay byte-identical — no Subset, no log line."""
        ds = list(range(100))
        assert strided_validation_subset(ds, self._cfg(), 1) is ds
        assert strided_validation_subset(ds, None, 1) is ds


class TestMultiDomainOverrides:
    """``data.multi_domain.domains[]`` location overrides must reach the path
    the dataset builder actually READS.

    The bug this class exists to prevent: the overrides were applied with
    ``object.__setattr__(data_cfg, "data_root", ...)``, but ``data_root`` moved
    to ``data.source.root`` on 2026-07-31. On a Pydantic model that write
    silently creates a shadow attribute -- it reads back correctly, so an
    assertion on ``cfg.data_root`` PASSES, while the builder goes on reading
    ``cfg.source.root``. Every domain therefore loaded the same corpus under a
    different tag (pitfall #16). Assert the consumed path, never the override.
    """

    @staticmethod
    def _domains():
        from spectramr.config.schemas.data import DomainConfigSchema

        return (
            DomainConfigSchema(
                name="siteA",
                data_root="/data/A",
                index_path="/idx/A.json",
                dataset_type="fastmri",
            ),
            DomainConfigSchema(name="siteB", data_root="/data/B"),
        )

    def test_overrides_land_on_the_consumed_path(self) -> None:
        from spectramr.config.schemas.data import DataConfigSchema
        from spectramr.infrastructure.builders.directors.data_pipeline_director import (
            _apply_domain_overrides,
        )

        base = DataConfigSchema()
        a, b = self._domains()
        cfg_a = _apply_domain_overrides(base, a)
        cfg_b = _apply_domain_overrides(base, b)

        # source.root is what DatasetInstantiator reads.
        assert cfg_a.source.root == "/data/A"
        assert cfg_b.source.root == "/data/B"
        assert cfg_a.source.root != cfg_b.source.root
        assert cfg_a.source.index_path == "/idx/A.json"
        assert cfg_a.dataset_type == "fastmri"

    def test_unset_fields_inherit_and_parent_is_untouched(self) -> None:
        from spectramr.config.schemas.data import DataConfigSchema
        from spectramr.infrastructure.builders.directors.data_pipeline_director import (
            _apply_domain_overrides,
        )

        base = DataConfigSchema()
        _, b = self._domains()
        cfg_b = _apply_domain_overrides(base, b)

        # siteB declares no dataset_type/index_path -> inherit.
        assert cfg_b.dataset_type == base.dataset_type
        assert cfg_b.source.index_path == base.source.index_path
        # The frozen parent must not be mutated.
        assert base.source.root != "/data/B"

    def test_no_shadow_attribute_is_created(self) -> None:
        """The override must not leave a same-named attribute nothing reads."""
        from spectramr.config.schemas.data import DataConfigSchema
        from spectramr.infrastructure.builders.directors.data_pipeline_director import (
            _apply_domain_overrides,
        )

        a, _ = self._domains()
        cfg = _apply_domain_overrides(DataConfigSchema(), a)
        assert "data_root" not in cfg.__dict__
        assert "index_path" not in cfg.__dict__

    def test_stale_destination_raises(self, monkeypatch) -> None:
        """A destination that MOVES must fail loud, not write a shadow attr."""
        import pytest

        from spectramr.config.schemas.data import DataConfigSchema
        from spectramr.infrastructure.builders.directors import (
            data_pipeline_director as dpd,
        )

        monkeypatch.setitem(
            dpd._DOMAIN_OVERRIDE_DESTINATIONS, "data_root", ("source", "gone")
        )
        a, _ = self._domains()
        with pytest.raises(AttributeError, match="stale"):
            dpd._apply_domain_overrides(DataConfigSchema(), a)

    def test_every_destination_is_a_real_field_today(self) -> None:
        """The mapping itself must not rot: walk each destination for real."""
        from spectramr.config.schemas.data import DataConfigSchema
        from spectramr.infrastructure.builders.directors.data_pipeline_director import (
            _DOMAIN_OVERRIDE_DESTINATIONS,
        )

        owner_root = DataConfigSchema()
        for field, path in _DOMAIN_OVERRIDE_DESTINATIONS.items():
            owner = owner_root
            for hop in path[:-1]:
                assert hop in type(owner).model_fields, f"{field}: no '{hop}'"
                owner = getattr(owner, hop)
            assert (
                path[-1] in type(owner).model_fields
            ), f"{field} -> {'.'.join(path)} is not a real field"

    def test_single_domain_is_refused_by_the_schema(self) -> None:
        """One domain is the plain loader wearing a tag.

        The refusal lives in ``MultiDomainConfigSchema``, at construction --
        which is why ``build_multi_domain_dataloaders`` carries no arity guard
        of its own. Pinned here so a later relaxation of the validator does not
        silently make a one-domain "adaptation" run constructible.
        """
        import pytest

        from spectramr.config.schemas.data import (
            DomainConfigSchema,
            MultiDomainConfigSchema,
        )

        with pytest.raises(ValueError, match="at least 2"):
            MultiDomainConfigSchema(
                enabled=True,
                domains=[DomainConfigSchema(name="only", data_root="/data/A")],
            )


class TestWorkerClampAtTheDirectorChokePoint:
    """The declared worker count is a CEILING, resolved against the topology.

    Before this, ``num_workers`` had no topology term anywhere on the path, so a
    4-rank node spawned 4x the declared decoders against one fixed core budget:
    ``num_workers: 8`` on a 16-core allocation meant 4 trainers plus 32 decoder
    processes. That thrash is one of the reasons a multi-GPU run could come out
    SLOWER than the single-GPU baseline it was meant to beat.

    The clamp lives in the director's loader plan, so every route receives the clamped count.
    """

    @staticmethod
    def _topology(*, world_size: int, local_world_size: int, cpus: float | None):
        from spectramr.core.topology import RunTopology

        return RunTopology(
            execution_mode="slurm",
            world_size=world_size,
            local_world_size=local_world_size,
            num_nodes=1,
            rank=0,
            local_rank=0,
            cpus_on_node=cpus,
        )

    @staticmethod
    def _run(settings, topology, monkeypatch, *, num_workers):
        """Build the loaders with the train loader stubbed, return the director
        and the request the train loader would have been built from."""
        from torch.utils.data import TensorDataset

        from spectramr.data.builders.dataset_instantiator import DatasetInstantiator

        monkeypatch.setattr("spectramr.core.topology.resolve_run_topology", lambda: topology)

        dummy = TensorDataset(torch.zeros(4, 1, 8, 8))
        captured: dict = {}
        with (
            patch.object(
                DatasetInstantiator,
                "create_datasets",
                staticmethod(lambda *_a, **_k: (dummy, dummy)),
            ),
            _stub_train(captured),
        ):
            director = DataPipelineDirector(settings)
            director.build_dataloaders(num_workers=num_workers, pin_memory=False)
        return director, captured["request"]

    def test_four_ranks_on_sixteen_cores_clamp_eight_down_to_four(
        self, settings: TrainingSettings, monkeypatch
    ) -> None:
        # The exact shape of the reported slowdown: 4 GPUs, --cpus-per-task=16,
        # the arm declaring num_workers: 8. 32 decoders on 16 cores becomes 4
        # decoders per rank -- 16 total, which is what the node actually has.
        # The default reserve of 2 cores per rank for the main process leaves 2.
        topology = self._topology(world_size=4, local_world_size=4, cpus=16.0)
        _director, request = self._run(
            settings, topology, monkeypatch, num_workers=8
        )
        assert request.num_workers == 2

    def test_single_gpu_is_byte_identical(
        self, settings: TrainingSettings, monkeypatch
    ) -> None:
        # The whole point of a ceiling: an arm that already fits must not move,
        # or every single-GPU baseline in the shootout is invalidated by this PR.
        topology = self._topology(world_size=1, local_world_size=1, cpus=16.0)
        _director, request = self._run(
            settings, topology, monkeypatch, num_workers=7
        )
        assert request.num_workers == 7

    def test_the_clamp_never_raises_above_the_declared_value(
        self, settings: TrainingSettings, monkeypatch
    ) -> None:
        # A 64-core node must not turn ``num_workers: 2`` into 64. Several arms
        # carry a deliberately low count as an OOM fix; raising it would silently
        # re-open a bug that was closed by hand.
        topology = self._topology(world_size=1, local_world_size=1, cpus=64.0)
        _director, request = self._run(
            settings, topology, monkeypatch, num_workers=2
        )
        assert request.num_workers == 2

    def test_a_declared_zero_stays_zero(
        self, settings: TrainingSettings, monkeypatch
    ) -> None:
        # 0 is the deliberate "load in the main process" choice, not an unset
        # value. Clamping must never turn it into 1 -- and, in the other
        # direction, the floor of 1 for positive values is what makes the
        # ``num_workers=0 + persistent_workers=True`` torch error unreachable.
        topology = self._topology(world_size=4, local_world_size=4, cpus=16.0)
        _director, request = self._run(
            settings, topology, monkeypatch, num_workers=0
        )
        assert request.num_workers == 0

    def test_unknown_cpu_budget_declines_to_reduce(
        self, settings: TrainingSettings, monkeypatch
    ) -> None:
        # ``cpu_resources()`` is fail-open by contract, so ``usable_cores`` can
        # be None. Guessing a share from a number we do not have would be a
        # silent default (non-negotiable 3); the clamp declines and warns.
        topology = self._topology(world_size=4, local_world_size=4, cpus=None)
        _director, request = self._run(
            settings, topology, monkeypatch, num_workers=8
        )
        assert request.num_workers == 8

    def test_the_decision_is_recorded_for_provenance(
        self, settings: TrainingSettings, monkeypatch
    ) -> None:
        # "What was asked for" vs "what actually ran" has to survive to disk, or
        # a re-timed arm is uncomparable to its own history for a reason nobody
        # can reconstruct.
        topology = self._topology(world_size=4, local_world_size=4, cpus=16.0)
        director, _request = self._run(
            settings, topology, monkeypatch, num_workers=8
        )
        train = director.worker_decisions["train"]
        assert train["declared"] == 8
        assert train["workers"] == 2
        assert train["reserved_cores"] == 2
        assert train["clamped"] is True
        # Validation defaults to 0 and must not be clamped into existence.
        assert director.worker_decisions["val"]["workers"] == 0

    def test_queue_path_records_persistent_when_it_has_workers(
        self, settings: TrainingSettings, monkeypatch
    ) -> None:
        # The train route receives the plan's persistence.
        assert settings.data.loader.persistent_workers is True
        topology = self._topology(world_size=1, local_world_size=1, cpus=16.0)
        director, request = self._run(
            settings, topology, monkeypatch, num_workers=2
        )
        train = director.worker_decisions["train"]
        assert train["persistent"] is True
        assert train["persistent_reason"] is None
        assert request.persistent is True


def _build_default_loaders(
    tmp_path, monkeypatch, *, persistent_yaml="", cpus=16.0, **build_kwargs
):
    """Build loaders; ``persistent_yaml`` is an optional extra ``data:`` line."""
    from torch.utils.data import TensorDataset

    from spectramr.core.topology import RunTopology
    from spectramr.data.builders.dataset_instantiator import DatasetInstantiator

    topology = RunTopology(
        execution_mode="slurm",
        world_size=1,
        local_world_size=1,
        num_nodes=1,
        rank=0,
        local_rank=0,
        cpus_on_node=cpus,
    )
    monkeypatch.setattr("spectramr.core.topology.resolve_run_topology", lambda: topology)
    mpath = _paired_manifest(tmp_path)
    cfg_file = tmp_path / "cfg.yaml"
    cfg_file.write_text(textwrap.dedent(f"""
        config_version: '1.0'
        model: {{model_type: standard_unet, in_channels: 1, out_channels: 1}}
        training: {{training_mode: reconstruction, epochs: 1}}
        optimization: {{optimizer: {{type: adam, learning_rate: 0.001}}}}
        logging: {{sinks: {{dir: /tmp/logs}}, tensorboard_enabled: false}}
        data:
          dataset_type: nifti_paired
          source:
            paired_manifest_path: {mpath}
          sampling:
            patch_size: [32, 32, 1]
          loader:
            batch_size: 2
            num_workers: 2
            {persistent_yaml}
          modes: {{train: {{sampler: {{type: full}}}}}}
        """))
    st = TrainingSettings.from_yaml(str(cfg_file))
    dummy = TensorDataset(torch.zeros(4, 1, 8, 8))
    captured: dict = {}
    with (
        patch.object(
            DatasetInstantiator, "create_datasets", staticmethod(lambda *a, **k: (dummy, dummy))
        ),
        _stub_train(captured),
    ):
        _, val_loader = DataPipelineDirector(st).build_dataloaders(**build_kwargs)
    request = captured["request"]
    train = types.SimpleNamespace(
        num_workers=request.num_workers, persistent_workers=request.persistent
    )
    return train, val_loader


def test_persistent_workers_default_on_for_train_off_for_serial_val(
    tmp_path, monkeypatch
) -> None:
    # Default flipped to True; the val loader loads in the main process (0 workers),
    # where torch raises on persistent_workers=True, so only train keeps it.
    train_loader, val_loader = _build_default_loaders(tmp_path, monkeypatch)
    assert train_loader.num_workers == 2 and train_loader.persistent_workers is True
    assert val_loader.num_workers == 0 and val_loader.persistent_workers is False


def test_reserved_cores_is_recorded_in_worker_decisions(tmp_path, monkeypatch) -> None:
    from spectramr.infrastructure.builders.directors import (
        data_pipeline_director as dpd,
    )

    captured = {}
    orig = dpd.DataPipelineDirector.build_dataloaders

    def spy(self, *a, **k):
        out = orig(self, *a, **k)
        captured["d"] = self.worker_decisions
        return out

    monkeypatch.setattr(dpd.DataPipelineDirector, "build_dataloaders", spy)
    _build_default_loaders(tmp_path, monkeypatch)
    assert captured["d"]["train"]["reserved_cores"] == 2
    # the value actually handed to the DataLoader, not the declared knob
    assert captured["d"]["train"]["persistent"] is True
    assert captured["d"]["val"]["persistent"] is False


def test_explicit_persistent_true_still_leaves_a_serial_val_loader_non_persistent(
    tmp_path, monkeypatch
) -> None:
    train_loader, val_loader = _build_default_loaders(
        tmp_path, monkeypatch, persistent_yaml="persistent_workers: true"
    )
    assert train_loader.persistent_workers is True
    assert val_loader.num_workers == 0 and val_loader.persistent_workers is False


def test_explicit_persistent_false_wins_over_the_new_default(
    tmp_path, monkeypatch
) -> None:
    train_loader, _ = _build_default_loaders(
        tmp_path, monkeypatch, persistent_yaml="persistent_workers: false"
    )
    assert train_loader.num_workers == 2 and train_loader.persistent_workers is False


def test_single_pass_caller_can_turn_persistence_off(tmp_path, monkeypatch) -> None:
    train_loader, _ = _build_default_loaders(
        tmp_path, monkeypatch, persistent_workers=False
    )
    assert train_loader.num_workers == 2 and train_loader.persistent_workers is False


def test_two_cpu_single_rank_still_keeps_one_train_worker(
    tmp_path, monkeypatch
) -> None:
    # share 2 - reserve 2 would be 0; the floor of 1 keeps the declared-positive
    # count from collapsing to a serial loader.
    train_loader, _ = _build_default_loaders(tmp_path, monkeypatch, cpus=2.0)
    assert train_loader.num_workers == 1 and train_loader.persistent_workers is True


class TestPerSiteValidationLoader:
    """Balancing 'federated_blocks' scores each site on its own validation manifest."""

    @staticmethod
    def _config(**val_paths):
        from spectramr.config.schemas.data import (
            DataConfigSchema,
            DomainConfigSchema,
            MultiDomainConfigSchema,
        )

        md = MultiDomainConfigSchema(
            enabled=True,
            balancing="federated_blocks",
            domains=[
                DomainConfigSchema(name=n, index_path=f"/idx/{n}.json", validation_index_path=v)
                for n, v in val_paths.items()
            ],
        )
        return DataConfigSchema(multi_domain=md)

    def test_each_site_reads_its_own_validation_manifest(self, monkeypatch) -> None:
        from spectramr.infrastructure.builders.directors import data_pipeline_director as dpd

        seen = []

        def _fake(self, **kwargs):
            seen.append(self._config.source.validation_index_path)
            return object(), [self._config.source.validation_index_path]

        monkeypatch.setattr(dpd.DataPipelineDirector, "build_dataloaders", _fake)
        cfg = self._config(a="/val/a.json", b="/val/b.json")
        chain = dpd.DataPipelineDirector(cfg).build_multi_domain_val_loader()
        assert seen == ["/val/a.json", "/val/b.json"]
        assert list(chain.loaders) == ["a", "b"]

    def test_a_site_without_its_own_manifest_raises(self) -> None:
        import pytest

        from spectramr.infrastructure.builders.directors import data_pipeline_director as dpd

        cfg = self._config(a="/val/a.json", b=None)
        with pytest.raises(ValueError, match=r"\['b'\]"):
            dpd.DataPipelineDirector(cfg).build_multi_domain_val_loader()


_ROLE_DATA_BLOCKS = {
    # the plain-dict branch (npy_slice / mrixfields / flow_synthetic)
    "dict_branch": """
          dataset_type: mrixfields
          source:
            index_path: {manifest}
          sampling:
            patch_size: [32, 32, 1]
          loader:
            batch_size: 2
          mrixfields: {{pairing_policy: multi_source, target_field: 7.0}}
    """,
    # the full-slice branch (modes.train.sampler.type: full)
    "full_sampler": """
          dataset_type: nifti_paired
          source:
            paired_manifest_path: {manifest}
          sampling:
            patch_size: [32, 32, 1]
          loader:
            batch_size: 2
          modes: {{train: {{sampler: {{type: full}}}}}}
    """,
}


@pytest.mark.parametrize("branch", sorted(_ROLE_DATA_BLOCKS))
@pytest.mark.parametrize("declared", [None, "pad"])
def test_train_loaders_collate_with_the_train_role(tmp_path, branch, declared) -> None:
    """Both no-queue train branches build a train-role collate; validation keeps padding."""
    manifest = _field_manifest(tmp_path) if branch == "dict_branch" else _paired_manifest(tmp_path)
    data = _ROLE_DATA_BLOCKS[branch].format(manifest=manifest)
    if declared is not None:
        data += f"      collation: {{train_unequal_extents: {declared}}}\n"
    cfg_file = tmp_path / "cfg.yaml"
    cfg_file.write_text(
        textwrap.dedent("""
        config_version: '1.0'
        model: {model_type: standard_unet, in_channels: 1, out_channels: 1}
        training: {training_mode: reconstruction, epochs: 1}
        optimization: {optimizer: {type: adam, learning_rate: 0.001}}
        logging: {sinks: {dir: /tmp/logs}, tensorboard_enabled: false}
        data:
        """)
        + textwrap.indent(textwrap.dedent(data), "  ")
    )
    st = TrainingSettings.from_yaml(str(cfg_file))
    train = director_build.plane_collate(st.data, "train", (32, 32, 1))
    val = director_build.plane_collate(st.data, "val", (32, 32, 1))

    assert train.collate.__self__.options["on_unequal_extent"] == (declared or "raise")
    assert val.collate.__self__.options["on_unequal_extent"] == "pad"


class TestLazyEncodeReceivesLoaderWorkers:
    """The lazy-encode device guard needs each loader's own worker count."""

    def _cfg(self, tmp_path):
        from spectramr.config.schemas.data import DataConfigSchema

        return DataConfigSchema(
            latent_diffusion={"enabled": True, "stage1_checkpoint": str(tmp_path / "e.pt")}
        )

    @staticmethod
    def _ds():
        from spectramr.data import plane as tio

        return [tio.Subject(input=tio.ScalarImage(tensor=torch.zeros(1, 2, 2, 2)))]

    def test_cuda_with_train_workers_raises(self, tmp_path) -> None:
        from spectramr.data.builders.lazy_encode import LazyEncodeWrapper

        torch.save(torch.nn.Identity(), str(tmp_path / "e.pt"))
        with pytest.raises(ValueError, match="worker processes"):
            LazyEncodeWrapper(
                inner=self._ds(),
                config=self._cfg(tmp_path).latent_diffusion,
                device="cuda:0",
                num_workers=2,
            )


def test_coil_processing_has_one_owner_in_the_pipeline() -> None:
    """The director no longer carries a second coil pipeline (no production caller)."""
    from spectramr.infrastructure.builders.directors import data_pipeline_director as mod

    assert not hasattr(mod, "apply_coil_processing")
    assert not hasattr(DataPipelineDirector, "coil_process")


def test_create_datasets_receives_the_seed_plan(tmp_path) -> None:
    """P16: the M4Raw pair draw is rooted on the plan's ``data_sample`` root, read from this plan."""
    from torch.utils.data import TensorDataset

    from spectramr.data.builders.dataset_instantiator import DatasetInstantiator

    settings = _oracle_settings(tmp_path)
    dummy = TensorDataset(torch.zeros(4, 1, 8, 8))
    seen: dict = {}

    def _fake_create(*_a, **kw):
        seen.update(kw)
        return dummy, dummy

    with (
        patch.object(DatasetInstantiator, "create_datasets", staticmethod(_fake_create)),
        _stub_train({}),
    ):
        DataPipelineDirector(settings).build_dataloaders(num_workers=0, pin_memory=False)

    assert seen["seed_plan"] == SeedPlan.for_data(settings)


# ── one owner for the pin decision (C8) ────────────────────────────────────


@pytest.mark.parametrize(
    ("requested", "config_value", "cuda", "expected"),
    [
        (None, True, True, True),
        (None, True, False, False),
        (None, False, True, False),
        (False, True, True, False),
        (True, False, True, True),
        (True, True, False, False),
    ],
)
def test_pin_memory_decision_is_cuda_gated_for_every_caller(requested, config_value, cuda, expected):
    """Every loader path takes pin from the plan, so a CPU host gets no pin."""
    data_config = types.SimpleNamespace(loader=types.SimpleNamespace(pin_memory=config_value))
    assert pin_memory_decision(requested, data_config, cuda_available=cuda) is expected


def test_multi_domain_entry_points_default_workers_and_pin_to_the_config() -> None:
    """A bare call reads ``data.loader``; a literal 0 default would override the config."""
    import inspect

    for fn in (
        DataPipelineDirector.build_multi_domain_dataloaders,
        DataPipelineDirector.build_multi_domain_val_loader,
    ):
        params = inspect.signature(fn).parameters
        assert params["num_workers"].default is None
        assert params["pin_memory"].default is None


# ── one-sided builds: the split is unchanged, only the requested side is built ─


@pytest.mark.parametrize("flag", ["train_only", "val_only"])
def test_a_one_sided_build_splits_identically_and_builds_one_side(tmp_path, flag) -> None:
    """The records each side receives match a two-sided build; the other side is dropped."""
    from unittest.mock import patch

    import torch
    from torch.utils.data import TensorDataset

    from spectramr.data.builders.dataset_instantiator import DatasetInstantiator
    from spectramr.data.builders.dataset_routes import BuildSides

    mpath = _paired_manifest(tmp_path)
    cfg_file = tmp_path / "cfg.yaml"
    cfg_file.write_text(textwrap.dedent(f"""
        config_version: '1.0'
        model: {{model_type: standard_unet, in_channels: 1, out_channels: 1}}
        training: {{training_mode: reconstruction, epochs: 1}}
        optimization: {{optimizer: {{type: adam, learning_rate: 0.001}}}}
        logging: {{sinks: {{dir: /tmp/logs}}, tensorboard_enabled: false}}
        data:
          dataset_type: nifti_paired
          source:
            paired_manifest_path: {mpath}
          sampling:
            patch_size: [32, 32, 1]
          loader:
            batch_size: 2
          modes: {{train: {{sampler: {{type: full}}}}}}
        """))
    st = TrainingSettings.from_yaml(str(cfg_file))
    dummy = TensorDataset(torch.zeros(4, 1, 8, 8))
    calls: list[tuple] = []

    def _fake_create(_cfg, train_index, val_index, *_a, sides, **_k):
        calls.append((list(train_index), list(val_index), sides))
        return dummy, dummy  # a route that is not one_sided builds both

    from spectramr.infrastructure.builders.directors import data_pipeline_director as dpd

    wrapped: list[tuple] = []
    real_wrap = dpd.wrap_lazy_encode

    def _record_wrap(train_ds, val_ds, *a, **k):
        wrapped.append((train_ds, val_ds))
        return real_wrap(train_ds, val_ds, *a, **k)

    with (
        patch.object(DatasetInstantiator, "create_datasets", staticmethod(_fake_create)),
        patch.object(dpd, "wrap_lazy_encode", _record_wrap),
        _stub_train({}),
    ):
        DataPipelineDirector(st).build_dataloaders(num_workers=0, pin_memory=False)
        director = DataPipelineDirector(st)
        if flag == "val_only":
            pair = director.build_dataloaders(num_workers=0, pin_memory=False, val_only=True)
        else:
            pair = director.build_dataloaders(num_workers=0, pin_memory=False, train_only=True)
        train_loader, val_loader = pair

    (both_train, both_val, both_sides), (train, val, sides) = calls
    assert both_train and both_val
    assert (train, val) == (both_train, both_val)
    assert both_sides is BuildSides.BOTH
    assert sides is (BuildSides.TRAIN if flag == "train_only" else BuildSides.VAL)
    assert (train_loader is None, val_loader is None) == (flag == "val_only", flag == "train_only")
    # Past the split guard, the side the build did not ask for is gone.
    assert wrapped[0] == (dummy, dummy)
    assert wrapped[1] == ((None, dummy) if flag == "val_only" else (dummy, None))


def test_wrap_lazy_encode_takes_the_worker_counts_from_the_loader_plan(tmp_path, monkeypatch) -> None:
    from types import SimpleNamespace

    from spectramr.data.builders import lazy_encode
    from spectramr.infrastructure.builders.directors.optional_wrappers import wrap_lazy_encode

    seen = []
    monkeypatch.setattr(
        lazy_encode, "_resolve_encoder_device", lambda d, n: seen.append(n) or torch.device("cpu")
    )
    torch.save(torch.nn.Identity(), str(tmp_path / "e.pt"))
    cfg = TestLazyEncodeReceivesLoaderWorkers()._cfg(tmp_path)
    plan = SimpleNamespace(train=SimpleNamespace(workers=4), val=SimpleNamespace(workers=2))
    wrap_lazy_encode([0], [0], cfg, plan=plan)
    assert seen == [4, 2]
