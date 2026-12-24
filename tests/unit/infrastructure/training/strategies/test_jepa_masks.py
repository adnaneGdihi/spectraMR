from spectramr.infrastructure.training.strategies.jepa_masks import multi_block_mask


def test_masks_are_seeded_and_targets_are_disjoint() -> None:
    ctx, targets = multi_block_mask(16, 16, n_targets=3, seed=0)
    ctx2, _ = multi_block_mask(16, 16, n_targets=3, seed=0)
    assert ctx.equal(ctx2)
    assert len(targets) == 3
    assert all(not (ctx & t).any() for t in targets)
