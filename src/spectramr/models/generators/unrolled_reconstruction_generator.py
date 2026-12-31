"""Unrolled Reconstruction Models for MRI
======================================

Implementation of unrolled reconstruction networks like MoDL (Model-based
Deep Learning) and variational networks for physics-informed MRI
reconstruction.

These models alternate between data consistency (DC) steps and learned
regularization (CNN updates) in an unrolled optimization framework.
"""


import torch
from torch import nn
from torch.nn import functional as F

from spectramr.infrastructure.physics.forward_operator import (
    MultiCoilDataConsistency,
    MultiCoilForwardOperator,
)
from spectramr.models.blocks.pipeline_stages import CascadeStage, build_cascade_stages
from spectramr.models.generators.unrolled_cascade import (
    UnrolledStage,
    cascade,
    check_coils,
    enter,
    joint_channels,
)
from spectramr.models.interfaces.models import IGenerator
from spectramr.models.registry import register_model

#: The output activations ``unrolled_reconstruction`` accepts; anything else raises.
_OUTPUT_ACTIVATIONS: dict[str, type[nn.Module]] = {"tanh": nn.Tanh, "none": nn.Identity}


class RegularizationBlock(nn.Module):
    """Learned regularization block for unrolled reconstruction.

    A CNN that learns to perform regularization/update steps.
    """

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        features: int = 64,
        num_layers: int = 3,
        kernel_size: int = 3,
        activation: str = "relu",
    ):
        super().__init__()

        layers = []
        # Input convolution
        layers.append(
            nn.Conv2d(in_channels, features, kernel_size, padding=kernel_size // 2),
        )
        layers.append(nn.BatchNorm2d(features))

        if activation == "relu":

            def _make_act() -> nn.Module:
                return nn.ReLU(inplace=True)

        elif activation == "leaky_relu":

            def _make_act() -> nn.Module:
                return nn.LeakyReLU(0.2, inplace=True)

        else:
            raise ValueError(
                f"Unknown activation {activation!r} for RegularizationBlock; "
                "expected one of {'relu', 'leaky_relu'}"
            )

        layers.append(_make_act())

        # Hidden layers
        for _ in range(num_layers - 2):
            layers.append(
                nn.Conv2d(features, features, kernel_size, padding=kernel_size // 2),
            )
            layers.append(nn.BatchNorm2d(features))
            layers.append(_make_act())

        # Output convolution
        if num_layers > 1:
            layers.append(
                nn.Conv2d(features, out_channels, kernel_size, padding=kernel_size // 2),
            )

        self.model = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


@register_model(
    name="unrolled_reconstruction",
    training_mode="reconstruction",
    spatial_dims=(2,),
    input_domain="kspace",
    output_domain="image",
    accepts_complex=False,
    expects_real_imag_interleaved=True,
    requires_paired_data=True,
)
class UnrolledReconstructionGenerator(nn.Module, IGenerator):
    """Unrolled reconstruction network (MoDL-style).

    Alternates between data consistency layers and learned regularization
    blocks in an unrolled optimization framework.
    """

    #: FSDP units under ``auto_wrap_policy: declared_blocks``.
    shard_blocks = ("regularization_blocks",)

    #: The input is one coil-combined image; the coils enter only through the DC steps.
    takes_sense_combined_input = True
    solver_data_consistency_slot = True

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        image_size: tuple[int, int] = (256, 256),
        num_cascades: int = 5,
        features: int = 64,
        kernel_size: int = 3,
        lambda_dc: float = 1.0,
        num_coils: int = 1,
        activation: str = "relu",
        output_activation: str = "tanh",
        residual: bool = False,
        learnable_dc: bool = False,
        dc_mode: str = "soft",
        data_consistency: nn.Module | None = None,
        joint_images: int | None = None,
    ):
        """
        Args:
            num_coils: coils the measured k-space and the maps carry (checked).
            output_activation: ``"tanh"`` (default) or ``"none"``; a tanh after the
                last DC step clips the image above 1 and undoes the DC (#2327).
            residual: each regulariser refines the estimate (``x + r(x)``, last conv
                zero-initialised) instead of replacing it.
            learnable_dc: train one soft-DC step per unroll, initialised at ``lambda_dc``.
            dc_mode: ``"soft"`` (gradient step) or ``"hard"`` (k-space replacement), set
                from ``physics.data_consistency.method`` when that block is enabled.
            data_consistency: a solver layer shared by every unroll, in place of the steps of
                ``dc_mode``, which is then refused, as are ``lambda_dc`` and ``learnable_dc``.
            joint_images: images of a series, adjacent rows of the batch, that each regulariser
                refines together; data consistency stays per image. ``None``: every row alone.
        """
        super().__init__()
        if data_consistency is not None and (learnable_dc or lambda_dc != 1.0 or dc_mode != "soft"):
            raise ValueError(
                "data_consistency replaces the steps that lambda_dc, learnable_dc and dc_mode set."
            )
        if dc_mode not in ("soft", "hard"):
            raise ValueError(f"unrolled_reconstruction runs 'soft' or 'hard' DC, got {dc_mode!r}")

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.img_size = image_size
        self.num_unrolls = num_cascades
        self.num_coils = int(num_coils)
        self.residual = bool(residual)
        self.joint_images = joint_images
        if output_activation not in _OUTPUT_ACTIVATIONS:
            raise ValueError(f"Unknown output_activation {output_activation!r}")

        # Initial reconstruction (e.g., zero-filled reconstruction)
        self.initial_recon = nn.Conv2d(in_channels, out_channels, 1)

        # Unified Physics Operator
        self.forward_operator = MultiCoilForwardOperator(
            coil_sensitivities=None,  # Dynamic
            mask=None,  # Dynamic
        )

        # Unrolled blocks
        # Uses shared forward operator for all steps
        self.dc_layers = nn.ModuleList(
            [
                MultiCoilDataConsistency(
                    self.forward_operator, mode=dc_mode, lambda_dc=lambda_dc, learnable=learnable_dc
                )
                for _ in range(num_cascades if data_consistency is None else 0)
            ],
        )
        self.data_consistency = data_consistency

        self.regularization_blocks = nn.ModuleList(
            [
                RegularizationBlock(
                    in_channels=joint_channels(out_channels, joint_images),
                    out_channels=joint_channels(out_channels, joint_images),
                    features=features,
                    kernel_size=kernel_size,
                    activation=activation,
                )
                for _ in range(num_cascades)
            ],
        )
        if self.residual:
            # Each stage starts as the identity, so the cascade begins at plain DC iterations.
            for block in self.regularization_blocks:
                nn.init.zeros_(block.model[-1].weight)
                nn.init.zeros_(block.model[-1].bias)

        self.output_activation = _OUTPUT_ACTIVATIONS[output_activation]()

    def forward(
        self,
        x: torch.Tensor,
        kspace_measured: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
        sensitivity_maps: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Forward pass through unrolled reconstruction.

        Args:
            x: Low-resolution input [B, C, H, W]
            kspace_measured: Measured k-space data [B, C, H, W]
            mask: Sampling mask [B, 1, H, W] or [H, W]
            sensitivity_maps: Coil sensitivity maps [B, num_coils, H, W]

        Returns:
            Reconstructed high-resolution image [B, C, H, W]"""
        payload = enter(self, x, kspace_measured, mask, sensitivity_maps)
        payload = cascade(self, range(self.num_unrolls), payload)
        return self.output_activation(payload[0])

    def pipeline_stages(self, n: int) -> list[CascadeStage]:
        """``n`` contiguous, balanced runs of regulariser/DC pairs (pipeline parallelism).

        ``initial_recon`` belongs to the first stage and ``output_activation`` to the
        last. The forward operator holds no state-dict entries; every stage that owns a
        DC layer reaches it as ``dc_layer.A`` and sets its mask and maps per call.
        """

        if self.data_consistency is not None:
            raise ValueError("the cascades share one data_consistency layer; no stage can own it.")

        def paths(cascades: range, first: bool, last: bool) -> list[str]:
            owned = [f"{g}.{i}" for i in cascades for g in ("regularization_blocks", "dc_layers")]
            return owned + ["initial_recon"] * first + ["output_activation"] * last

        return build_cascade_stages(
            self, n, self.num_unrolls, UnrolledStage, paths,
            num_coils=self.num_coils, residual=self.residual, joint_images=self.joint_images,
        )

    def generate(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        """Generate method for IGenerator interface."""
        kspace_measured = kwargs.get("kspace_measured")
        mask = kwargs.get("mask")
        sensitivity_maps = kwargs.get("sensitivity_maps")

        return self.forward(
            x,
            kspace_measured=kspace_measured,
            mask=mask,
            sensitivity_maps=sensitivity_maps,
        )

    def _check_coils(self, kspace: torch.Tensor, maps: torch.Tensor | None) -> None:
        check_coils(self.num_coils, kspace, maps)

    @property
    def name(self) -> str:
        return "unrolled_reconstruction"

    def get_output_shape(self, input_shape: tuple[int, ...]) -> tuple[int, ...]:
        """Get output shape for given input shape."""
        return (input_shape[0], self.out_channels, self.img_size[0], self.img_size[1])

    def get_parameter_count(self) -> int:
        """Get total number of parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


@register_model(name="varnet", training_mode="reconstruction", spatial_dims=(2,))
class VariationalNetworkGenerator(nn.Module, IGenerator):
    """Variational Network for MRI reconstruction.

    Similar to unrolled reconstruction but with learned gradient steps
    and physics-informed regularization.
    """

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        image_size: tuple[int, int] = (256, 256),
        num_stages: int = 5,
        features: int = 64,
        step_size: float = 0.1,
        num_coils: int = 1,
        output_activation: str | None = None,
    ):
        super().__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.img_size = image_size
        self.num_stages = num_stages
        self.step_size = step_size
        self.num_coils = num_coils

        from spectramr.models.layers.complex_conv import ComplexConv2d

        # Initial reconstruction (literal pytorch channel-count convention).
        self.initial_recon = nn.Conv2d(in_channels, out_channels, 1)

        # ComplexAwareBlock wraps ``ComplexConv2d``, which counts COMPLEX
        # coils in its ``in_channels`` arg. The caller below passes
        # ``out_channels`` (the real-channel count from the YAML) — so we
        # convert with ``// 2`` here. Fixes smoke crash at iter 1 with
        # ``weight of size [32, 4, 3, 3], expected input[4, 2, 256, 256]
        # to have 4 channels`` (experiment_38_parallel_imaging_deep_sense,
        # smoke 2026-05-10).
        class ComplexAwareBlock(nn.Module):
            def __init__(self, in_c, out_c, features=32):
                super().__init__()
                if in_c % 2 != 0 or out_c % 2 != 0:
                    raise ValueError(
                        "ComplexAwareBlock requires even in_c / out_c "
                        f"(real/imag pairs); got in_c={in_c}, out_c={out_c}"
                    )
                self.conv1 = ComplexConv2d(in_c // 2, features, 3, padding=1)
                self.conv2 = ComplexConv2d(features, features, 3, padding=1)
                self.conv3 = ComplexConv2d(features, out_c // 2, 3, padding=1)

            def forward(self, x):
                is_complex = x.is_complex()
                # ComplexConv2d handles complex automatically but returns interleaved real tensor
                # So we must map it back to complex if necessary
                h = self.conv1(x)
                h = F.relu(h)
                h = self.conv2(h)
                h = F.relu(h)
                h = self.conv3(h)
                if is_complex:
                    h = torch.complex(h[:, 0::2], h[:, 1::2])
                return h

        # Variational stages (learned gradient steps)
        # Upgraded to ComplexAware block to handle k-space/image phase robustly.
        self.variational_stages = nn.ModuleList(
            [
                ComplexAwareBlock(out_channels, out_channels, features=max(1, features // 2))
                for _ in range(num_stages)
            ],
        )

        # Unified Physics Operator
        self.forward_operator = MultiCoilForwardOperator(
            coil_sensitivities=None,
            mask=None,
        )

        # Data consistency operator
        self.dc_operator = MultiCoilDataConsistency(self.forward_operator, mode="soft", lambda_dc=1.0)

        # Output activation (configurable, defaults to None for k-space data)
        if output_activation is None or output_activation.lower() == "none":
            self.output_activation = nn.Identity()
        elif output_activation.lower() == "tanh":
            self.output_activation = nn.Tanh()
        elif output_activation.lower() == "sigmoid":
            self.output_activation = nn.Sigmoid()
        elif output_activation.lower() == "relu":
            self.output_activation = nn.ReLU()
        else:
            raise ValueError(
                f"Unknown output_activation '{output_activation}'. "
                "Valid options: None, 'none', 'tanh', 'sigmoid', 'relu'."
            )

    def forward(
        self,
        x: torch.Tensor,
        kspace_measured: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
        sensitivity_maps: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Forward pass through variational network."""
        # A half-supplied pair would silently skip every DC step.
        if (kspace_measured is None) != (mask is None):
            raise ValueError(
                "data consistency needs both kspace_measured and mask; got only "
                f"{'kspace_measured' if mask is None else 'mask'}."
            )

        # The estimate and the measurement share one scale per sample: the DC step compares them.
        dims = tuple(range(1, x.dim()))
        scale = x.square().mean(dim=dims, keepdim=True).sqrt() + 1e-8
        x = self.initial_recon(x / scale)
        if kspace_measured is not None:
            kspace_measured = kspace_measured / scale
            self.forward_operator.set_coil_sensitivities(sensitivity_maps)
            self.forward_operator.set_mask(mask)  # ty: ignore[invalid-argument-type]

        for stage in self.variational_stages:
            x = x - self.step_size * stage(x)
            if kspace_measured is not None:
                x = self.dc_operator(x, kspace_measured)

        return self.output_activation(x * scale)

    def generate(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        """Generate method for IGenerator interface."""
        kspace_measured = kwargs.get("kspace_measured")
        mask = kwargs.get("mask")
        sensitivity_maps = kwargs.get("sensitivity_maps")

        return self.forward(
            x,
            kspace_measured=kspace_measured,
            mask=mask,
            sensitivity_maps=sensitivity_maps,
        )

    @property
    def name(self) -> str:
        return "variational_network"

    def get_output_shape(self, input_shape: tuple[int, ...]) -> tuple[int, ...]:
        """Get output shape for given input shape."""
        return (input_shape[0], self.out_channels, self.img_size[0], self.img_size[1])

    def get_parameter_count(self) -> int:
        """Get total number of parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
