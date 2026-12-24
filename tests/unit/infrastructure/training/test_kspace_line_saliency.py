r"""Drop-one / add-one line perturbation: an exact oracle and the mask moving with the line.

Oracle. For the zero-filled reconstruction :math:`\hat x = F^{-1}(M y)` of a noiseless
single-coil :math:`y = M k` scored in a linear frame against :math:`x = F^{-1} k`,
Parseval (``norm="ortho"``) gives :math:`\|\hat x - x\|^2 = \sum_{l \notin A} E_l` with
:math:`E_l = \|k_l\|^2`. Dropping acquired line :math:`l` adds :math:`E_l`; adding
unacquired line :math:`l` removes it. With NRMSE :math:`= \sqrt{\mathrm{mean}|\hat x - x|^2}
/ \mathrm{range}(|x|)`, :math:`(\mathrm{NRMSE}'^2 - \mathrm{NRMSE}^2)\,\mathrm{range}^2\,HW
= \pm E_l` exactly.
"""

from __future__ import annotations

import pytest
import torch

from spectramr.core.metrics.registry import get_metric
from spectramr.infrastructure.physics.fft_ops import fft2c, ifft2c
from spectramr.infrastructure.training.kspace_line_saliency import (
    line_facts,
    perturb_lines,
    slice_line_saliency,
)

H, W = 12, 10


def _problem(pe_dim: int, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    image = torch.randn(1, 1, H, W, generator=g, dtype=torch.complex64)
    full = fft2c(image)
    n = full.shape[pe_dim]
    acquired = (torch.rand(n, generator=g) > 0.5).float()
    acquired[n // 2] = 1.0
    shape = [1, 1, 1, 1]
    shape[pe_dim] = n
    mask = acquired.reshape(shape).expand(1, 1, H, W).contiguous()
    return full, mask, full * mask


def _nrmse(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    metric = get_metric("nrmse")
    return torch.vmap(metric.compute_metric)(pred, target.expand_as(pred))


@pytest.mark.parametrize("pe_dim", [-1, -2])
def test_drop_and_add_change_the_squared_error_by_exactly_the_line_energy(pe_dim: int) -> None:
    full, mask, y = _problem(pe_dim)
    x = ifft2c(full)

    def forward(copies: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
        # Mask-conditioned zero-filled recon: a mask bit left behind zeroes the added line.
        return _nrmse(ifft2c(copies * masks), x)

    result = slice_line_saliency(
        forward, measurement=y, full_kspace=full, mask=mask, pe_dim=pe_dim, stride=1, chunk=3
    )
    scale = (x.abs().amax() - x.abs().amin()) ** 2 * x.numel()
    energy = full.abs().pow(2).movedim(pe_dim, -1).reshape(-1, full.shape[pe_dim]).sum(0)
    sign = torch.where(result.acquired > 0, 1.0, -1.0)
    change = (result.perturbed**2 - result.baseline**2) * scale
    torch.testing.assert_close(change, sign * energy, rtol=1e-4, atol=1e-5)
    assert result.lines.tolist() == list(range(full.shape[pe_dim]))
    assert (result.acquired > 0).any() and (result.acquired == 0).any()


def test_a_stride_probes_every_s_th_line_and_chunks_do_not_change_the_errors() -> None:
    full, mask, y = _problem(-1)
    x = ifft2c(full)

    def forward(copies: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
        return _nrmse(ifft2c(copies * masks), x)

    one = slice_line_saliency(
        forward, measurement=y, full_kspace=full, mask=mask, pe_dim=-1, stride=3, chunk=1
    )
    many = slice_line_saliency(
        forward, measurement=y, full_kspace=full, mask=mask, pe_dim=-1, stride=3, chunk=64
    )
    assert one.lines.tolist() == [0, 3, 6, 9]
    torch.testing.assert_close(one.perturbed, many.perturbed)


@pytest.mark.parametrize("pe_dim", [-1, -2])
def test_the_mask_bit_moves_with_the_line(pe_dim: int) -> None:
    full, mask, y = _problem(pe_dim, seed=3)
    facts = line_facts(mask, pe_dim)
    lines = torch.arange(full.shape[pe_dim])
    ys = perturb_lines(y, full, facts.acquired, lines, pe_dim)
    ms = perturb_lines(mask, torch.ones_like(mask), facts.acquired, lines, pe_dim)
    for k, line in enumerate(lines.tolist()):
        m_line = ms[k].select(pe_dim, line)
        y_line = ys[k].select(pe_dim, line)
        if facts.acquired[line]:
            assert torch.all(m_line == 0) and torch.all(y_line == 0)
        else:
            assert torch.all(m_line == 1)
            torch.testing.assert_close(y_line, full[0].select(pe_dim, line))
        # Every other line is untouched in both tensors.
        others = [j for j in range(full.shape[pe_dim]) if j != line]
        idx = torch.tensor(others)
        torch.testing.assert_close(ys[k].index_select(pe_dim, idx), y[0].index_select(pe_dim, idx))
        torch.testing.assert_close(
            ms[k].index_select(pe_dim, idx), mask[0].index_select(pe_dim, idx)
        )


def test_a_mask_varying_along_the_readout_is_not_a_line_mask() -> None:
    mask = torch.ones(1, 1, H, W)
    assert bool(line_facts(mask, -1).line_mask)
    mask[0, 0, 0, 0] = 0
    assert not bool(line_facts(mask, -1).line_mask)


def test_a_mask_of_another_extent_is_refused() -> None:
    full, mask, y = _problem(-1)
    with pytest.raises(ValueError, match="mask extent"):
        slice_line_saliency(
            lambda a, b: a.new_zeros(a.shape[0]).real,
            measurement=y,
            full_kspace=full,
            mask=mask[..., :1],
            pe_dim=-1,
            stride=1,
            chunk=4,
        )


def test_one_stride_grid_serves_both_modes_and_names_every_skip() -> None:
    from spectramr.infrastructure.training.kspace_line_saliency import plan_probes

    acquired = [1, 0, 0, 1, 0, 0, 1, 0]
    support = [1, 1, 0, 1, 1, 1, 1, 0]
    plan = plan_probes(acquired, support, stride=2, add_allowed=True)
    assert plan == [
        (0, "drop", ""),
        (2, "skipped", "not_in_reference_support"),
        (4, "add", ""),
        (6, "drop", ""),
    ]
    drop_only = plan_probes(acquired, support, stride=2, add_allowed=False)
    assert [m for _, m, _ in drop_only] == ["drop", "skipped", "skipped", "drop"]
    assert drop_only[2][2] == "addone_reference_mismatch"


def test_a_nex_average_reference_disagrees_with_the_measurement() -> None:
    from spectramr.infrastructure.training.kspace_line_saliency import (
        REFERENCE_TOLERANCE,
        reference_facts,
    )

    full, mask, y = _problem(-1, seed=5)
    support, agreement = reference_facts(y, full, mask, -1)
    assert float(agreement) <= REFERENCE_TOLERANCE and bool(support.all())
    # Another acquisition of the same object: what an M4Raw NEX average is to one repetition.
    g = torch.Generator().manual_seed(9)
    other = full + 0.2 * torch.randn(full.shape, dtype=full.dtype, generator=g)
    _, agreement = reference_facts(y, other, mask, -1)
    assert float(agreement) > REFERENCE_TOLERANCE
