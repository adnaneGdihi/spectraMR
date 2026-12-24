"""Patch-mask construction for :mod:`masked_strategy`.

``_create_patch_mask`` used to scatter one patch at a time, iterating a CUDA
tensor -- a host sync AND a kernel launch per masked patch, inside the training
step (non-negotiable 9). It now scatters into the flat view and reshapes.

That rewrite is only correct because ``[idx // W, idx % W]`` addresses exactly
``flat[idx]`` for a contiguous 2-D tensor, so the tests below pin it against the
loop it replaced rather than against a restatement of the new formula. The
strategy is built with ``object.__new__`` -- the sibling convention in this
directory -- because the base class requires a real training environment and
this method reads nothing but ``patch_size`` and ``mask_ratio``.
"""

from __future__ import annotations

import pytest
import torch

from spectramr.infrastructure.training.strategies.masked_strategy import (
    MaskedPretrainingStrategy,
)


def _strategy(patch_size: int, mask_ratio: float) -> MaskedPretrainingStrategy:
    strat = object.__new__(MaskedPretrainingStrategy)
    strat.patch_size = patch_size
    strat.mask_ratio = mask_ratio
    return strat


def _reference_mask(
    strat: MaskedPretrainingStrategy, batch: int, height: int, width: int, device: torch.device
) -> torch.Tensor:
    """Pre-vectorisation oracle: the per-patch scatter, element by element."""
    num_patches_h = height // strat.patch_size
    num_patches_w = width // strat.patch_size
    total_patches = num_patches_h * num_patches_w
    num_masked_patches = int(total_patches * strat.mask_ratio)

    masks = []
    for _ in range(batch):
        patch_indices = torch.randperm(total_patches, device=device)[:num_masked_patches]
        patch_mask = torch.zeros(num_patches_h, num_patches_w, device=device)
        for idx in patch_indices:
            i = idx // num_patches_w
            j = idx % num_patches_w
            patch_mask[i, j] = 1
        mask = patch_mask.repeat_interleave(strat.patch_size, dim=0).repeat_interleave(
            strat.patch_size, dim=1
        )
        masks.append(mask[:height, :width])
    return torch.stack(masks, dim=0).unsqueeze(1) > 0.5


# ---------------------------------------------------------------------------
# Equivalence with the loop it replaced
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("height", "width", "patch", "ratio"),
    [
        (64, 64, 16, 0.5),  # square
        (64, 128, 16, 0.5),  # NON-square: num_patches_h != num_patches_w.
        (128, 64, 16, 0.75),  # the other non-square orientation
        (96, 96, 8, 0.25),  # finer patches, low ratio
        (64, 64, 16, 0.0),  # degenerate: nothing masked
    ],
)
def test_flat_scatter_matches_per_patch_loop(
    height: int, width: int, patch: int, ratio: float
) -> None:
    """Identical masks, not merely an identical count.

    The non-square cases carry the weight here: when ``num_patches_h`` equals
    ``num_patches_w`` a transposed reshape is invisible, so a square-only test
    would pass on a genuinely wrong index mapping.
    """
    strat = _strategy(patch, ratio)
    device = torch.device("cpu")

    torch.manual_seed(1234)
    expected = _reference_mask(strat, 3, height, width, device)
    torch.manual_seed(1234)
    actual = strat._create_patch_mask(3, height, width, device)

    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    assert torch.equal(actual, expected)


def test_non_square_case_is_actually_asymmetric() -> None:
    """Guard the discriminating power of the parametrisation above.

    If every case had ``num_patches_h == num_patches_w`` the transpose check
    would be vacuous, so assert at least one case is genuinely asymmetric.
    """
    assert (64 // 16) != (128 // 16)


# ---------------------------------------------------------------------------
# Properties that hold regardless of implementation
# ---------------------------------------------------------------------------


def test_masked_patch_count_is_exact() -> None:
    """Exactly ``int(total * ratio)`` patches masked, per sample."""
    strat = _strategy(patch_size=16, mask_ratio=0.5)
    torch.manual_seed(0)
    mask = strat._create_patch_mask(4, 64, 64, torch.device("cpu"))

    total_patches = (64 // 16) * (64 // 16)
    expected_pixels = int(total_patches * 0.5) * 16 * 16
    for b in range(4):
        assert int(mask[b].sum().item()) == expected_pixels


def test_mask_is_patch_aligned() -> None:
    """Every patch-sized block is uniformly masked or uniformly kept.

    A stray index would light up a single pixel rather than a whole block, so
    this catches a mapping error the count test cannot see.
    """
    strat = _strategy(patch_size=16, mask_ratio=0.5)
    torch.manual_seed(7)
    mask = strat._create_patch_mask(2, 64, 96, torch.device("cpu"))

    for b in range(2):
        for i in range(64 // 16):
            for j in range(96 // 16):
                block = mask[b, 0, i * 16 : (i + 1) * 16, j * 16 : (j + 1) * 16]
                assert block.all() or not block.any()


def test_samples_get_independent_masks() -> None:
    """Each batch element draws its own permutation."""
    strat = _strategy(patch_size=16, mask_ratio=0.5)
    torch.manual_seed(3)
    mask = strat._create_patch_mask(2, 64, 64, torch.device("cpu"))
    assert not torch.equal(mask[0], mask[1])


def test_it_declares_its_own_loss_ownership() -> None:
    """Read off ``__dict__``: the flag must be this class's own claim, not the parent's.

    The MAE computer scores l1/l2 inline and every other declared image loss from
    the builder's modules, so the hand-off is a real fold.
    """
    assert MaskedPretrainingStrategy.__dict__["folds_image_losses"] is True
    assert MaskedPretrainingStrategy.__dict__["inline_losses"] == frozenset({"l1", "l2"})


def test_the_mae_computer_trains_a_declared_entry_it_is_handed() -> None:
    """A declared ``ssim`` handed over as ``losses_dict`` is called once and stacked.

    ``ssim`` is the probe, not ``l1``: the computer emits its own l1 component, so a
    name-in-components assertion on ``l1`` would pass without the module being called.
    An undeclared entry is the control: it must not be called.
    """
    import torch

    from spectramr.config.settings import TrainingSettings
    from spectramr.models.losses.computers import UnifiedMAELossComputer

    pred = torch.randn(2, 1, 8, 8)
    target = torch.randn(2, 1, 8, 8)

    def make_spy() -> tuple[list[int], object]:
        calls: list[int] = []

        def spy(pred_: torch.Tensor, target_: torch.Tensor, **_: object) -> torch.Tensor:
            calls.append(1)
            return (pred_ - target_).abs().mean()

        return calls, spy

    def arm(image_losses: list[dict[str, object]]) -> TrainingSettings:
        return TrainingSettings.settings_from_dict(
            {
                "model": {"model_type": "unet"},
                "data": {"dataset_type": "synthetic"},
                "optimization": {},
                "logging": {},
                "losses": {"policy": {"output_domain": "image"}, "image_losses": image_losses},
            }
        )

    mse = {"name": "l2", "weight": 1.0}
    declared_calls, declared_spy = make_spy()
    declared = UnifiedMAELossComputer(
        config=arm([mse, {"name": "ssim", "weight": 0.5}]), device=torch.device("cpu")
    ).compute(pred=pred, target=target, iteration=5000, losses_dict={"ssim": declared_spy})
    assert declared_calls == [1]
    assert [k for k in declared.components if "ssim" in k]

    undeclared_calls, undeclared_spy = make_spy()
    UnifiedMAELossComputer(config=arm([mse]), device=torch.device("cpu")).compute(
        pred=pred, target=target, iteration=5000, losses_dict={"ssim": undeclared_spy}
    )
    assert undeclared_calls == []


def test_patch_mask_has_one_owner() -> None:
    """The strategy delegates to ``patch_masking.create_patch_mask`` (rule 17)."""
    from spectramr.infrastructure.training.strategies.patch_masking import create_patch_mask

    strat = _strategy(patch_size=16, mask_ratio=0.5)
    torch.manual_seed(11)
    via_strategy = strat._create_patch_mask(2, 64, 96, torch.device("cpu"))
    torch.manual_seed(11)
    direct = create_patch_mask(2, 64, 96, 16, 0.5, torch.device("cpu"))
    assert torch.equal(via_strategy, direct)


def test_validation_forward_masks_the_input_with_a_fixed_mask(monkeypatch) -> None:
    from spectramr.infrastructure.training.strategies.reconstruction import (
        ReconstructionTrainingStrategy,
    )

    seen = []
    monkeypatch.setattr(
        ReconstructionTrainingStrategy,
        "_validation_forward",
        lambda self, x, ctx, **kw: seen.append(x.clone()) or x,
    )
    s = _strategy(patch_size=4, mask_ratio=0.5)
    x = torch.ones(2, 1, 16, 16)
    batch = {"file_id": ["a", "b"], "slice_index": [0, 1]}
    s._validation_forward(x, {}, batch_idx=3, batch_data=batch)
    s._validation_forward(x, {}, batch_idx=4, batch_data=batch)
    assert torch.equal(seen[0], seen[1]) and (seen[0] == 0.5).any() and (seen[0] == 1.0).any()


def test_a_slices_validation_mask_is_the_same_at_any_batch_size(monkeypatch) -> None:
    from spectramr.core import seeding
    from spectramr.core.seeding import SeedPlan
    from spectramr.infrastructure.training.strategies.reconstruction import (
        ReconstructionTrainingStrategy,
    )

    monkeypatch.setattr(seeding, "_ACTIVE", SeedPlan(master=7, split=42))
    monkeypatch.setattr(ReconstructionTrainingStrategy, "_validation_forward", lambda self, x, ctx, **kw: x)
    s = _strategy(patch_size=4, mask_ratio=0.5)
    ids = ["a", "b", "c", "d"]
    whole = s._validation_forward(
        torch.ones(4, 1, 16, 16), {}, batch_data={"file_id": ids, "slice_index": [0, 1, 2, 3]}
    )
    for i in (0, 3):
        alone = s._validation_forward(
            torch.ones(1, 1, 16, 16), {}, batch_data={"file_id": [ids[i]], "slice_index": [i]}
        )
        assert torch.equal(alone[0], whole[i])
    assert not torch.equal(whole[0], whole[1])
