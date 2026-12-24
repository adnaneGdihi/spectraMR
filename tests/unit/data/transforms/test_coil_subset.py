"""``coil_dropout`` / ``coil_subset``: dropped coils zeroed in every coil key, before whitening.

``C=4`` coils at ``H=6`` by ``W=10`` with three slices, as in ``test_coil_whitening``.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

import spectramr.data.plane as tio
from spectramr.data.chain.chain_config import TransformChainConfig
from spectramr.data.chain.chain_config_reader import chain_config_from_training_config
from spectramr.data.chain.chain_plan import build_transform_chain
from spectramr.data.stage_common.stage_keys import COIL_KEEP_KEY, FULL_COIL_REFERENCE_KEY
from spectramr.data.plane.project.coil_subset import CoilDropout, CoilSubset
from spectramr.data.stage_common.stage_keys import UNWHITENER_KEY
from spectramr.data.plane.project.coil_whitening import CoilWhitening
from spectramr.data.chain.registry import get_transform
from spectramr.infrastructure.physics.coil_basis import zca_whitener

pytestmark = pytest.mark.usefixtures("plane_draws")


_C, _H, _W, _S = 4, 6, 10, 3
_SRC = Path(__file__).resolve().parents[4] / "src"
#: Every coil k-space key the M4Raw loader can serve; a key left out of the walk stays unmasked.
_COIL_KEYS = (
    "input",
    "target",
    "kspace",
    "measured_kspace",
    "input_measured",
    "input_alt",
    "heldout_a",
    "heldout_b",
)


def _interleaved(z: torch.Tensor) -> torch.Tensor:
    return torch.view_as_real(z).permute(0, 4, 1, 2, 3).reshape(2 * z.shape[0], *z.shape[1:])


def _complex(real: torch.Tensor) -> torch.Tensor:
    return torch.complex(real[0::2], real[1::2])


def _coils(seed: int) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    return torch.complex(
        torch.randn(_C, _H, _W, _S, generator=gen), torch.randn(_C, _H, _W, _S, generator=gen)
    )


def _coupled_cov() -> torch.Tensor:
    """Strong coil coupling, so the kept rows of ``Sigma^{-1/2}`` are visibly not ``Sigma_KK^{-1/2}``."""
    gen = torch.Generator().manual_seed(7)
    a = torch.complex(torch.randn(_C, _C, generator=gen), torch.randn(_C, _C, generator=gen))
    cov = (a @ a.conj().T + 0.2 * torch.eye(_C)).to(torch.complex128)
    return 0.5 * (cov + cov.conj().T)


def _subject(cov: torch.Tensor | None = None) -> tio.Subject:
    maps = _coils(9)
    subject = tio.Subject(
        **{k: tio.ScalarImage(tensor=_interleaved(_coils(i))) for i, k in enumerate(_COIL_KEYS)},
        sensitivity_complex=tio.ScalarImage(tensor=maps),
        sensitivity=tio.ScalarImage(tensor=maps.abs()),
        mask=tio.LabelMap(tensor=torch.ones(1, _H, _W, _S)),
    )
    if cov is not None:
        subject["noise_covariance"] = cov
    return subject


_KEEP = (0, 2)
_DROPPED = (1, 3)


# -- every coil key, consistently ----------------------------------------------------------


@pytest.mark.parametrize("key", _COIL_KEYS)
def test_every_coil_key_drops_the_same_coils(key) -> None:
    before = _subject(_coupled_cov())
    out = CoilSubset(keep=_KEEP)(before)
    z, z0 = _complex(out[key].data), _complex(before[key].data)
    assert torch.equal(z[list(_KEEP)], z0[list(_KEEP)]), f"{key}: a kept coil changed"
    assert not bool(z[list(_DROPPED)].abs().any()), f"{key}: a dropped coil survived"


def test_maps_are_masked_then_unit_coil_rss_and_the_modulus_follows() -> None:
    out = CoilSubset(keep=_KEEP)(_subject())
    maps = out["sensitivity_complex"].data
    assert not bool(maps[list(_DROPPED)].abs().any())
    rss = maps.abs().pow(2).sum(dim=0)
    torch.testing.assert_close(rss, torch.ones_like(rss), rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(out["sensitivity"].data, maps.abs())


def test_a_magnitude_beside_complex_maps_stays_the_exact_modulus() -> None:
    """M4Raw, preprocessed and ESPIRiT serve ``sensitivity`` as a modulus: unchanged behaviour."""
    out = CoilSubset(keep=_KEEP)(_subject())
    assert not torch.is_complex(out["sensitivity"].data)
    assert torch.equal(out["sensitivity"].data, out["sensitivity_complex"].data.abs())


def _fastmri_subject() -> tio.Subject:
    """The fastMRI builder serves one complex tensor under both map keys."""
    subject = _subject()
    maps = subject["sensitivity_complex"].data
    subject["sensitivity"] = tio.ScalarImage(tensor=maps)
    return subject


def test_complex_maps_under_sensitivity_stay_complex_and_follow_the_subset() -> None:
    before = _fastmri_subject()["sensitivity_complex"].data.clone()
    out = CoilSubset(keep=_KEEP)(_fastmri_subject())
    sens = out["sensitivity"].data
    assert torch.is_complex(sens)
    assert torch.equal(sens, out["sensitivity_complex"].data)
    assert not bool(sens[list(_DROPPED)].abs().any())
    assert not torch.equal(sens, before)


def test_diffusion_reads_complex_maps_after_a_subset_on_the_fastmri_route() -> None:
    """PLANTED: the subset used to rewrite fastMRI's complex ``sensitivity`` as its modulus."""
    from types import SimpleNamespace

    from spectramr.infrastructure.training.strategies.diffusion.inputs_smaps import resolve_smaps

    out = CoilSubset(keep=_KEEP)(_fastmri_subject())
    batch = {"sensitivity": out["sensitivity"].data.unsqueeze(0)}
    noisy = torch.zeros(_S, 2 * _C, _H, _W)
    strategy = SimpleNamespace(generator_model=SimpleNamespace(expects_smaps_concat=False))
    ctx = SimpleNamespace(
        batch_data=batch,
        input_batch=noisy,
        model_input=noisy,
        noisy_images=noisy,
        should_flatten_5d=True,
        target_batch=noisy,
    )
    resolve_smaps(strategy, ctx)
    assert torch.is_complex(strategy._current_smaps)
    assert strategy._current_smaps.shape == (_S, _C, _H, _W)


def test_the_noise_covariance_loses_dropped_rows_and_columns() -> None:
    cov = _coupled_cov()
    out = CoilSubset(keep=_KEEP)(_subject(cov))
    expected = torch.zeros_like(cov)
    expected[0, 0], expected[0, 2], expected[2, 0], expected[2, 2] = (
        cov[0, 0],
        cov[0, 2],
        cov[2, 0],
        cov[2, 2],
    )
    torch.testing.assert_close(out["noise_covariance"], expected)
    assert out[COIL_KEEP_KEY].tolist() == [True, False, True, False]
    assert out["mask"].data.equal(torch.ones(1, _H, _W, _S)), "a non-coil key was masked"


# -- whitening derives the kept block's own whitener ---------------------------------------


def _noise(cov: torch.Tensor, n: int = 200_000) -> torch.Tensor:
    gen = torch.Generator().manual_seed(0)
    white = (
        torch.complex(
            torch.randn(_C, n, generator=gen, dtype=torch.float64),
            torch.randn(_C, n, generator=gen, dtype=torch.float64),
        )
        / 2**0.5
    )
    return (torch.linalg.cholesky(cov) @ white).to(torch.complex64).reshape(_C, 100, 500, 4)


def test_whitened_noise_of_the_kept_coils_has_identity_covariance() -> None:
    """PLANTED: the kept rows of the full ``Sigma^{-1/2}`` leave the kept noise coloured."""
    cov = _coupled_cov()
    subject = tio.Subject(input=tio.ScalarImage(tensor=_interleaved(_noise(cov))))
    subject["noise_covariance"] = cov
    out = tio.Compose([CoilSubset(keep=_KEEP), CoilWhitening(source="scan")])(subject)
    z = _complex(out["input"].data).reshape(_C, -1).to(torch.complex128)
    kept = z[list(_KEEP)]
    empirical = kept @ kept.conj().T / kept.shape[1]
    torch.testing.assert_close(empirical, torch.eye(2, dtype=empirical.dtype), atol=0.02, rtol=0)
    assert not bool(z[list(_DROPPED)].abs().any())
    torch.testing.assert_close(
        out["noise_covariance"], torch.diag(torch.tensor([1.0, 0, 1, 0])).to(cov.dtype)
    )
    # Sigma^{1/2} of the kept block undoes the whitener on the kept coils, zero elsewhere.
    back = torch.einsum("ij,jn->in", out[UNWHITENER_KEY].to(z.dtype), z)
    raw = _complex(_interleaved(_noise(cov))).reshape(_C, -1).to(torch.complex128)
    torch.testing.assert_close(back[list(_KEEP)], raw[list(_KEEP)], atol=1e-4, rtol=1e-4)

    naive = zca_whitener(cov)[0].to(torch.complex128)[list(_KEEP)][:, list(_KEEP)]
    wrong = naive @ raw[list(_KEEP)]
    off = wrong @ wrong.conj().T / wrong.shape[1] - torch.eye(2, dtype=wrong.dtype)
    assert float(off.abs().max()) > 0.1, "the planted naive subset is not distinguishable"


def test_the_committed_whitener_is_rederived_per_kept_set() -> None:
    whitening = CoilWhitening(source="committed", dataset_type="m4raw")
    full = whitening(_subject())[UNWHITENER_KEY]
    sub = tio.Compose([CoilSubset(keep=_KEEP), whitening])(_subject())[UNWHITENER_KEY]
    assert not torch.equal(full, sub)
    assert not bool(sub[list(_DROPPED)].abs().any()) and not bool(
        sub[:, list(_DROPPED)].abs().any()
    )


# -- refusals ------------------------------------------------------------------------------


@pytest.mark.parametrize("keep", [(), (0, 0), (-1, 2)])
def test_an_illegal_keep_raises_at_construction(keep) -> None:
    with pytest.raises(ValueError, match="unique indices"):
        CoilSubset(keep=keep)


def test_an_out_of_range_eval_keep_raises() -> None:
    with pytest.raises(ValueError, match="eval_keep=4"):
        CoilSubset(keep=(0, 4))(_subject())


def test_min_coils_at_the_coil_count_raises() -> None:
    with pytest.raises(ValueError, match="min_coils=4"):
        CoilDropout(probability=0.5, min_coils=4)(_subject())


def test_a_subset_after_whitening_raises() -> None:
    whitened = CoilWhitening(source="committed", dataset_type="m4raw")(_subject())
    with pytest.raises(ValueError, match="must precede it"):
        CoilSubset(keep=_KEEP)(whitened)


def test_an_unknown_coil_shaped_key_raises() -> None:
    subject = _subject()
    subject.add_image(tio.ScalarImage(tensor=torch.zeros(3, _H, _W, _S)), "odd")
    with pytest.raises(ValueError, match="'odd'"):
        CoilSubset(keep=_KEEP)(subject)


# -- determinism and the draw --------------------------------------------------------------


def test_eval_keep_is_the_same_under_every_seed() -> None:
    outs = []
    for seed in (0, 1, 2):
        torch.manual_seed(seed)
        outs.append(CoilSubset(keep=_KEEP)(_subject())[COIL_KEEP_KEY])
    assert all(torch.equal(outs[0], o) for o in outs)




def test_dropped_samples_still_collate() -> None:
    torch.manual_seed(3)
    subjects = [CoilDropout(probability=0.99)(_subject()) for _ in range(4)]
    batch = torch.utils.data.default_collate(
        [{"input": s["input"].data, COIL_KEEP_KEY: s[COIL_KEEP_KEY]} for s in subjects]
    )
    assert batch["input"].shape == (4, 2 * _C, _H, _W, _S)
    assert batch[COIL_KEEP_KEY].shape == (4, _C)


# -- the production chain ------------------------------------------------------------------


def _config(**kwargs) -> TransformChainConfig:
    return TransformChainConfig(
        patch_size=(_H, _W, 1), acceleration=1, dataset_type="m4raw", **kwargs
    )


@pytest.mark.parametrize("role", ["train", "val"])
def test_an_arm_without_the_knobs_gets_the_chain_it_had(role) -> None:
    base = [
        type(t)
        for t in build_transform_chain(_config(coil_whitening_enabled=True), role).transforms
    ]
    assert CoilDropout not in base and CoilSubset not in base
    on = build_transform_chain(
        _config(coil_whitening_enabled=True, coil_dropout_probability=0.3, coil_eval_keep=(0, 1)),
        role,
    )
    types = [type(t) for t in on.transforms]
    added = CoilDropout if role == "train" else CoilSubset
    assert (CoilSubset if role == "train" else CoilDropout) not in types
    assert types.index(added) < types.index(CoilWhitening)
    types.remove(added)
    assert types == base


@pytest.mark.parametrize("name", ["coil_dropout", "coil_subset"])
def test_a_declared_processing_transform_entry_raises(name) -> None:
    with pytest.raises(ValueError, match=rf"{name} is mounted by data\.coils"):
        build_transform_chain(_config(extra_transforms=[(name, {})]), "val")


def test_randomness_kinds() -> None:
    assert get_transform("coil_dropout").randomness == "train_only"
    assert get_transform("coil_subset").randomness == "none"


def test_a_cold_interpreter_mounts_both_from_the_knobs() -> None:
    code = (
        "from spectramr.data.chain.chain_config import TransformChainConfig as C\n"
        "from spectramr.data.chain.chain_plan import build_transform_chain\n"
        "cfg = C(patch_size=(6, 10, 1), acceleration=1, dataset_type='m4raw', "
        "coil_dropout_probability=0.2, coil_eval_keep=(0, 2))\n"
        "names = [type(t).__name__ for t in build_transform_chain(cfg, 'train').transforms]\n"
        "names += [type(t).__name__ for t in build_transform_chain(cfg, 'val').transforms]\n"
        "print(names.count('CoilDropout'), names.count('CoilSubset'))\n"
    )
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(p for p in (str(_SRC), os.environ.get("PYTHONPATH", "")) if p), "SPECTRAMR_SUPPRESS_CLINICAL_WARNING": "1"}
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, env=env, check=False
    )
    assert result.returncode == 0, result.stderr[-2000:]
    assert result.stdout.strip().splitlines()[-1] == "1 1"


def test_the_kept_set_is_load_bearing_in_the_transform_signature() -> None:
    from spectramr.data.chain.signature import compute_transform_signature

    def sig(keep):
        return compute_transform_signature([CoilSubset(keep=keep)])

    assert sig((0, 1)) != sig((1, 3)) and sig((0, 1)) == sig([0, 1])


# -- the full-coil reference (data.coils.eval_keep_reference) ------------------------------


def test_a_full_reference_keeps_the_unmasked_target_beside_the_masked_one() -> None:
    before = _subject()
    target = before["target"].data.clone()
    out = CoilSubset(keep=_KEEP, reference="full")(before)
    assert torch.equal(out[FULL_COIL_REFERENCE_KEY].data, target)
    assert not bool(_complex(out["target"].data)[list(_DROPPED)].abs().any())
    assert out[FULL_COIL_REFERENCE_KEY].data.data_ptr() != out["target"].data.data_ptr()
    assert CoilSubset(keep=_KEEP).reference == "full"


def test_a_subset_reference_publishes_no_full_coil_target() -> None:
    out = CoilSubset(keep=_KEEP, reference="subset")(_subject())
    assert FULL_COIL_REFERENCE_KEY not in out


def test_the_full_coil_target_is_never_whitened() -> None:
    """The subset's whitener has zero rows for the dropped coils; the reference keeps them."""
    cov = _coupled_cov()
    before = _subject(cov)
    target = before["target"].data.clone()
    out = CoilWhitening(source="scan")(CoilSubset(keep=_KEEP, reference="full")(before))
    assert torch.equal(out[FULL_COIL_REFERENCE_KEY].data, target)
    assert not torch.equal(out["target"].data, target)


def test_an_unknown_reference_raises() -> None:
    with pytest.raises(ValueError, match="reference must be one of"):
        CoilSubset(keep=_KEEP, reference="all")


def test_the_val_chain_mounts_the_declared_reference() -> None:
    def mounted(**kwargs) -> CoilSubset:
        config = _config(coil_whitening_enabled=True, coil_eval_keep=(0, 1), **kwargs)
        chain = build_transform_chain(config, "val")
        return next(t for t in chain.transforms if isinstance(t, CoilSubset))

    assert mounted().reference == "full"
    assert mounted(coil_eval_keep_reference="subset").reference == "subset"
    assert mounted().applied_record()["reference"] == "full"


def test_the_reference_is_load_bearing_in_the_transform_signature() -> None:
    from spectramr.data.chain.signature import compute_transform_signature

    def sig(reference):
        return compute_transform_signature([CoilSubset(keep=(0, 1), reference=reference)])

    assert sig("full") != sig("subset")


def test_the_declared_reference_reaches_the_transform_config() -> None:
    from spectramr.config.schemas.data import CoilsConfigSchema
    from tests.utils.data_config_stub import DataConfigStub

    for reference in ("full", "subset"):
        data = DataConfigStub(patch_size=(_H, _W, 1), coil_processing_mode="none")
        data.coils = CoilsConfigSchema(eval_keep=[0, 1], eval_keep_reference=reference)
        config = chain_config_from_training_config(data)
        assert (config.coil_eval_keep, config.coil_eval_keep_reference) == ((0, 1), reference)
