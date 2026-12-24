r"""Tensor plumbing Equivariant Imaging needs around its objective.

:class:`~spectramr.infrastructure.training.strategies.equivariant_imaging_strategy.EquivariantImagingStrategy`
owns the objective; this module owns the three representation questions the
objective raises, so the strategy reads as the method rather than as layout code.

* **Which image the group acts on.** An image-domain network emits it directly. A
  k-space network (``complex_unet``, the Rep-EI arm) emits every line of every
  coil, and :math:`T_g` must act on the anatomy, not on coil images whose
  sensitivities it would rotate with them, so its output is SENSE-combined first.
* **Which k-space the anchor scores.** A k-space network's output as it stands;
  an image network's image through :math:`FS` (or :math:`F` for one coil).
* **Which layout validation tensors arrive in.** The loop flattens depth into the
  batch for ``input``/``target`` only; the context entries riding the batch are
  brought to the same layout here, with a hard shape check.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch

from spectramr.core.metrics.coil_manifold import as_interleaved
from spectramr.infrastructure.physics.fft_ops import fft2c, ifft2c, sense_forward
from spectramr.infrastructure.physics.group_actions import GroupAction
from spectramr.infrastructure.physics.multicoil_ei_operator import (
    MulticoilEIOperator,
    interleaved_to_complex,
)
from spectramr.models.losses.masked_kspace_l2_loss import MaskedKSpaceL2Loss

__all__ = [
    "alternate_repetition_anchor",
    "anchor_scores_kspace_losses",
    "equivariant_imaging_branches",
    "measured_anchor",
    "model_domains",
    "network_image",
    "network_kspace",
]



def equivariant_imaging_branches(
    reconstruct: Callable[[torch.Tensor], torch.Tensor],
    forward_op: Callable[[torch.Tensor], torch.Tensor],
    group: GroupAction,
    measured_kspace: torch.Tensor,
    g_index: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    r"""Compute the two EI branches for one group element.

    Args:
        reconstruct: maps measured k-space :math:`y` to a recon image
            :math:`f(A^* y)` (the network, including the adjoint/zero-fill).
        forward_op: the complex masked-FFT forward operator :math:`A = M F`.
        group: the symmetry group supplying :math:`T_g`.
        measured_kspace: the undersampled measurement :math:`y` (complex).
        g_index: the group element index (``0`` is the identity).

    Returns:
        ``(x_hat, prediction, transformed_recon)`` where
        ``x_hat`` :math:`= f(A^* y)`,
        ``transformed_recon`` :math:`= T_g \hat{x}` (the reference branch), and
        ``prediction`` :math:`= f(A^* A T_g \hat{x})` (the re-measured branch).
        The EI penalty is :math:`\lVert prediction - transformed\_recon\rVert`.
    """
    x_hat = reconstruct(measured_kspace)  # f(A^* y)
    transformed_recon = group.apply(x_hat, g_index)  # T_g x_hat  (reference)
    re_measured = forward_op(transformed_recon)  # A T_g x_hat  (complex k-space)
    prediction = reconstruct(re_measured)  # f(A^* A T_g x_hat)
    return x_hat, prediction, transformed_recon




def network_image(
    output: torch.Tensor, operator: MulticoilEIOperator | None, emits_kspace: bool
) -> torch.Tensor:
    """The real/imag-interleaved image :math:`T_g` acts on, from the network's output."""
    if not emits_kspace:
        return output if operator is None else operator.restrict(output)
    if operator is not None:
        return operator.combine(output)
    coils = interleaved_to_complex(output)
    if coils.shape[1] != 1:
        raise ValueError(
            f"a k-space network emitting {coils.shape[1]} coils needs "
            "equivariant_imaging.multicoil_operator: true. Without coil maps the group "
            "would act on each coil image, rotating the sensitivities with the "
            "anatomy, and the transformed signal is not in the signal set EI assumes."
        )
    return as_interleaved(ifft2c(coils))


def network_kspace(
    output: torch.Tensor, operator: MulticoilEIOperator | None, emits_kspace: bool
) -> torch.Tensor:
    """What the network predicts as unmasked, real/imag-interleaved k-space."""
    if emits_kspace:
        return output
    image = interleaved_to_complex(output)
    kspace = sense_forward(image, operator.maps, None) if operator is not None else fft2c(image)
    return as_interleaved(kspace)














def alternate_repetition_anchor(
    output: torch.Tensor,
    target: torch.Tensor,
    context: dict[str, Any],
    operator: MulticoilEIOperator | None,
    emits_kspace: bool,
    env: Any,
) -> torch.Tensor:
    r"""Rep-EI's measurement term: :math:`\lVert M(\hat k - y^{(2)})\rVert^2`.

    Scored by the arm's declared ``masked_kspace_l2``, the loss the CoNEX
    ``same``-mask arm trains on, so ``alpha_equivariance: 0`` reproduces that arm.
    Resolved from the built losses rather than constructed: an anchor the YAML
    does not declare would be a second, unaudited objective.
    """
    loss_mask = context.get("loss_mask")
    if loss_mask is None:
        raise ValueError(
            "equivariant_imaging.measurement_target: alternate_repetition scores the "
            "lines `loss_mask` selects, and the batch carries none. Declare the "
            "`complementary_rep_masking` transform."
        )
    losses = (getattr(env, "losses", None) or {}) if env is not None else {}
    masked_l2 = next((fn for fn in losses.values() if isinstance(fn, MaskedKSpaceL2Loss)), None)
    if masked_l2 is None:
        raise ValueError(
            "equivariant_imaging.measurement_target: alternate_repetition needs "
            "`masked_kspace_l2` in losses.kspace_losses; none was built."
        )
    predicted = network_kspace(output, operator, emits_kspace)
    return masked_l2(predicted, target, loss_mask=loss_mask)


def anchor_scores_kspace_losses(config: Any, loss_names: list[str]) -> bool:
    r"""Is the declared ``kspace_losses`` list exactly what the EI anchor calls on :math:`FS\hat x`?

    Under ``measurement_target: alternate_repetition`` :func:`alternate_repetition_anchor`
    expands an image network's output through the forward operator and hands it
    to the one declared ``masked_kspace_l2``; under any other target, or for any
    other k-space loss, the strategy calls nothing from the list.
    """
    from spectramr.models.losses.registry import LossRegistry

    ei = getattr(config.training, "equivariant_imaging", None)
    if getattr(ei, "measurement_target", None) != "alternate_repetition" or len(loss_names) != 1:
        return False
    try:
        loss_cls = LossRegistry.get_loss_class(loss_names[0])
    except Exception:  # an unknown loss is the loss-registry check's finding
        return False
    return isinstance(loss_cls, type) and issubclass(loss_cls, MaskedKSpaceL2Loss)


def measured_anchor(
    predicted: torch.Tensor, measured: torch.Tensor, gsure: Any = None
) -> torch.Tensor:
    r""":math:`\lVert A\hat x - y\rVert^2` averaged, or the GSURE risk under Robust EI."""
    if gsure is not None:
        return gsure(predicted, measured)
    resid = predicted - measured
    return (resid.conj() * resid).real.mean()


def model_domains(config: Any) -> tuple[bool, bool]:
    """``(consumes k-space, emits k-space)`` from the model's registered capabilities.

    A k-space-registered model whose ``forward`` names ``kspace_measured`` (the
    unrolled MoDL network) takes ``A^H y`` as its input and the measurement only for
    its DC steps, so the network input is the coil-combined image.
    """
    import inspect

    from spectramr.models.registry import get_model_capabilities, get_model_class

    model_type = str(config.model.model_type)
    caps = get_model_capabilities(model_type)
    if caps is None:
        return False, False

    def _is_kspace(domain: object) -> bool:
        return "kspace" in (domain if isinstance(domain, tuple) else (domain,))

    consumes = _is_kspace(caps.input_domain)
    if consumes:
        forward_params = inspect.signature(get_model_class(model_type).forward).parameters
        consumes = "kspace_measured" not in forward_params
    return consumes, _is_kspace(caps.output_domain)
