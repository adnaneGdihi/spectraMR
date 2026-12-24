"""Low-Rank Adaptation (LoRA) Implementation
===========================================

This module provides a generic implementation of Low-Rank Adaptation (LoRA)
for efficient fine-tuning of neural networks. It supports applying LoRA to
Linear and Conv2d layers.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from spectramr.models.param_roles import register_param_role


class LoRALayer(nn.Module):
    """Base class for LoRA layers."""

    def __init__(
        self,
        r: int = 0,
        lora_alpha: int = 1,
        lora_dropout: float = 0.0,
        merge_weights: bool = True,
    ):
        super().__init__()
        self.init_lora_parameters(r, lora_alpha, lora_dropout, merge_weights)

    def init_lora_parameters(
        self,
        r: int,
        lora_alpha: int,
        lora_dropout: float,
        merge_weights: bool,
    ):
        self.r = r
        self.lora_alpha = lora_alpha
        # Optional dropout
        if lora_dropout > 0.0:
            self.lora_dropout = nn.Dropout(p=lora_dropout)
        else:
            self.lora_dropout = nn.Identity()
        # Mark the weight as unmerged
        self.merged = False
        self.merge_weights_option = merge_weights

    def _delta_weight(self) -> torch.Tensor:
        raise NotImplementedError

    @torch.no_grad()
    def merge_weights(self):
        """Fold the adapter into the base weight for export/inference."""
        if self.r > 0 and not self.merged:
            self.weight += self._delta_weight()
            self.merged = True

    @torch.no_grad()
    def unmerge(self):
        """Undo :meth:`merge_weights`."""
        if self.r > 0 and self.merged:
            self.weight -= self._delta_weight()
            self.merged = False


class LoRAAdapter(nn.Module):
    """Standalone LoRA adapter for any linear operation.

    This computes the LoRA branch only: output = scale * (x @ A.T @ B.T)
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        r: int = 8,
        lora_alpha: int = 1,
        lora_dropout: float = 0.0,
    ):
        super().__init__()
        self.r = r
        self.lora_alpha = lora_alpha
        self.scaling = lora_alpha / r

        if lora_dropout > 0.0:
            self.lora_dropout = nn.Dropout(p=lora_dropout)
        else:
            self.lora_dropout = nn.Identity()

        self.lora_A = nn.Parameter(torch.zeros((r, in_features)))
        self.lora_B = nn.Parameter(torch.zeros((out_features, r)))

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # result = (dropout(x) @ A.T) @ B.T * scaling
        # x: [..., in]
        # A: [r, in]
        # B: [out, r]

        x = self.lora_dropout(x)
        # x @ A.T -> [..., r]
        x = F.linear(x, self.lora_A)
        # x @ B.T -> [..., out]
        x = F.linear(x, self.lora_B)

        return x * self.scaling


@register_param_role("lora")
class LoRALinear(nn.Linear, LoRALayer):
    """LoRA implemented in a dense layer."""

    ROLE_PARAMS = ("lora_A", "lora_B")

    def __init__(
        self,
        in_features: int,
        out_features: int,
        r: int = 0,
        lora_alpha: int = 1,
        lora_dropout: float = 0.0,
        merge_weights: bool = True,
        **kwargs,
    ):
        nn.Linear.__init__(self, in_features, out_features, **kwargs)
        self.init_lora_parameters(
            r=r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            merge_weights=merge_weights,
        )

        # Actual trainable parameters
        if r > 0:
            self.lora_A = nn.Parameter(self.weight.new_zeros((r, in_features)))
            self.lora_B = nn.Parameter(self.weight.new_zeros((out_features, r)))
            self.scaling = self.lora_alpha / self.r
        self.reset_parameters()

    def reset_parameters(self):
        nn.Linear.reset_parameters(self)
        if hasattr(self, "lora_A"):
            # initialize B the same way as the default for nn.Linear and A to zero
            # this is different than what is described in the paper but should not affect performance
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
            nn.init.zeros_(self.lora_B)

    def _delta_weight(self) -> torch.Tensor:
        return (self.lora_B @ self.lora_A) * self.scaling  # (out, r) @ (r, in) = (out, in)

    def forward(self, x: torch.Tensor):
        # Base output
        out = F.linear(x, self.weight, bias=self.bias)

        # Add LoRA branch (stateless)
        if self.r > 0 and not self.merged:
            # Optimize: (x @ A.T) @ B.T * scale
            lora_out = (self.lora_dropout(x) @ self.lora_A.T) @ self.lora_B.T
            out = out + lora_out * self.scaling

        return out


@register_param_role("lora")
class LoRAConv2d(nn.Conv2d, LoRALayer):
    """LoRA implemented in a Conv2d layer: ``A`` is ``(r, in/groups*kh*kw)``, ``B`` is ``(out, r)``."""

    ROLE_PARAMS = ("lora_A", "lora_B")

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | tuple[int, int],
        r: int = 0,
        lora_alpha: int = 1,
        lora_dropout: float = 0.0,
        merge_weights: bool = True,
        **kwargs,
    ):
        if r > 0 and kwargs.get("groups", 1) != 1:
            raise ValueError(f"LoRAConv2d supports groups == 1 only, got groups={kwargs['groups']}")
        nn.Conv2d.__init__(self, in_channels, out_channels, kernel_size, **kwargs)
        self.init_lora_parameters(
            r=r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            merge_weights=merge_weights,
        )

        # Actual trainable parameters
        if r > 0:
            fan_in = self.weight[0].numel()  # in/groups * kh * kw
            self.lora_A = nn.Parameter(self.weight.new_zeros((r, fan_in)))
            self.lora_B = nn.Parameter(self.weight.new_zeros((out_channels, r)))
            self.scaling = self.lora_alpha / self.r
        self.reset_parameters()

    def reset_parameters(self):
        nn.Conv2d.reset_parameters(self)
        if hasattr(self, "lora_A"):
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
            nn.init.zeros_(self.lora_B)

    def _delta_weight(self) -> torch.Tensor:
        return (self.lora_B @ self.lora_A).view(self.weight.shape) * self.scaling

    def forward(self, x: torch.Tensor):
        out = self._conv_forward(x, self.weight, self.bias)
        if self.r == 0 or self.merged:
            return out
        x = self.lora_dropout(x)
        # conv with A as r kernels, then a 1x1 conv with B: two small ops, no dense delta
        a = self.lora_A.view(self.r, *self.weight.shape[1:])
        low = self._conv_forward(x, a, None)
        return out + F.conv2d(low, self.lora_B[:, :, None, None]) * self.scaling


def inject_lora_adapters(
    model: nn.Module,
    target_modules: list[str] | None = None,
    rank: int = 8,
    alpha: int = 16,
    dropout: float = 0.0,
) -> int:
    """Inject LoRA adapters into matching Linear and Conv2d layers.

    Scans the model's named modules and replaces each ``nn.Linear`` or
    ``nn.Conv2d`` whose name matches any pattern in *target_modules* with
    the corresponding ``LoRALinear`` or ``LoRAConv2d`` wrapper.  The
    original pre-trained weights are copied into the new module; the caller freezes them
    (``freeze_lora_base_weights``) so that only the low-rank A/B matrices train.

    Args:
        model: The model to inject LoRA adapters into.
        target_modules: Module name patterns to match (e.g. ``["attn", "proj"]``).
            If ``None``, defaults to ``["attn", "proj"]``.
        rank: LoRA rank (low-rank dimension).
        alpha: LoRA alpha scaling factor.
        dropout: Dropout probability on LoRA branch.

    Returns:
        Number of modules replaced.

    Example::

        >>> from spectramr.models.lora import inject_lora_adapters
        >>> count = inject_lora_adapters(model, target_modules=["attn"], rank=4, alpha=8)
        >>> print(f"Injected LoRA into {count} modules")
    """
    if rank <= 0:
        raise ValueError(f"LoRA rank must be > 0, got {rank}")
    if target_modules is None:
        target_modules = ["attn", "proj"]

    replaced = 0
    replacements: list[tuple[nn.Module, str, nn.Module]] = []

    for parent_name, parent_module in model.named_modules():
        for child_name, child_module in parent_module.named_children():
            full_name = f"{parent_name}.{child_name}" if parent_name else child_name

            # Check if this module matches any target pattern
            if not any(pattern in full_name for pattern in target_modules):
                continue

            if isinstance(child_module, nn.Linear):
                lora_module = LoRALinear(
                    in_features=child_module.in_features,
                    out_features=child_module.out_features,
                    r=rank,
                    lora_alpha=alpha,
                    lora_dropout=dropout,
                    bias=child_module.bias is not None,
                    device=child_module.weight.device,
                    dtype=child_module.weight.dtype,
                )
                # Copy pre-trained weights
                lora_module.weight.data.copy_(child_module.weight.data)
                if child_module.bias is not None:
                    lora_module.bias.data.copy_(child_module.bias.data)
                replacements.append((parent_module, child_name, lora_module))
                replaced += 1

            elif isinstance(child_module, nn.Conv2d):
                if child_module.groups != 1:
                    raise ValueError(
                        f"LoRA cannot adapt grouped conv {full_name!r} (groups={child_module.groups});"
                        " remove it from target_modules"
                    )
                kernel_size = child_module.kernel_size

                lora_module = LoRAConv2d(
                    in_channels=child_module.in_channels,
                    out_channels=child_module.out_channels,
                    kernel_size=kernel_size,
                    r=rank,
                    lora_alpha=alpha,
                    lora_dropout=dropout,
                    stride=child_module.stride,
                    padding=child_module.padding,
                    dilation=child_module.dilation,
                    groups=child_module.groups,
                    bias=child_module.bias is not None,
                    device=child_module.weight.device,
                    dtype=child_module.weight.dtype,
                )
                # Copy pre-trained weights
                lora_module.weight.data.copy_(child_module.weight.data)
                if child_module.bias is not None:
                    lora_module.bias.data.copy_(child_module.bias.data)
                replacements.append((parent_module, child_name, lora_module))
                replaced += 1

    # Apply replacements (separate loop to avoid modifying during iteration)
    for parent_module, child_name, lora_module in replacements:
        setattr(parent_module, child_name, lora_module)

    return replaced
