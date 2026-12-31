import pytest
import torch

from spectramr.models.losses.registry import create_loss


def test_soft_dice_labels_is_zero_for_a_certain_prediction():
    labels = torch.tensor([[[0, 1], [2, 1]]])
    logits = torch.nn.functional.one_hot(labels, 3).permute(0, 3, 1, 2).float() * 50
    loss = create_loss("soft_dice_labels")
    assert loss(logits, labels).item() < 1e-4
    assert loss(logits.roll(1, dims=1), labels).item() > 0.99


def _batch(labels, classes=4):
    gen = torch.Generator().manual_seed(3)
    shape = (labels.shape[0], classes, *labels.shape[1:])
    return torch.randn(shape, generator=gen).requires_grad_(), labels


def test_the_default_counts_a_class_the_batch_lacks():
    logits, labels = _batch(torch.tensor([[[0, 1], [2, 1]]]))
    assert torch.equal(
        create_loss("soft_dice_labels")(logits, labels),
        create_loss("soft_dice_labels", absent_classes="count")(logits, labels),
    )


def test_ignored_classes_are_those_without_a_voxel_in_the_labels():
    logits, labels = _batch(torch.tensor([[[0, 1], [2, 1]]]))
    probs = logits.softmax(1).detach()
    onehot = torch.nn.functional.one_hot(labels, 4).movedim(-1, 1)
    own = []
    for c in (1, 2):
        both = (probs[:, c] * onehot[:, c]).sum()
        own.append(float(1 - (2 * both + 1e-4) / (probs[:, c].square().sum() + onehot[:, c].sum() + 1e-4)))
    got = create_loss("soft_dice_labels", absent_classes="ignore")(logits, labels)
    assert got.item() == pytest.approx(sum(own) / 2, rel=1e-4)


def test_a_false_infarct_in_healthy_labels_is_punished_by_the_loss_of_the_arm():
    logits, labels = _batch(torch.tensor([[[0, 1], [2, 1]]]))
    dice = create_loss("soft_dice_labels", absent_classes="ignore")(logits, labels)
    total = dice + create_loss("cross_entropy")(logits, labels)
    total.backward()
    assert bool((logits.grad[:, 3] > 0).all())


def test_labels_without_any_structure_give_a_finite_loss_and_gradient():
    logits, labels = _batch(torch.zeros(1, 2, 2, dtype=torch.long))
    loss = create_loss("soft_dice_labels", absent_classes="ignore")(logits, labels)
    loss.backward()
    assert loss.item() == 0.0 and bool(logits.grad.isfinite().all())


def test_an_unknown_rule_for_absent_classes_is_refused():
    with pytest.raises(RuntimeError, match="absent_classes must be one of"):
        create_loss("soft_dice_labels", absent_classes="skip")
