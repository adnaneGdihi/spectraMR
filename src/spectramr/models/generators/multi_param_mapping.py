"""One-shot multi-parameter mapping: a U-Net trunk and per-parameter heads.

The co-registered T1/T2/FLAIR triplet goes through a configurable U-Net whose output
is a ``base_channels`` feature map; :class:`MultiParameterHead` turns it into
positive T1 and T2 (ms) and PD maps, plus optional segmentation logits.
``predict_parameters`` exposes (rho, T1, T2) under the names the TSE/IR render
(``tse_signal``) and ``CalibratedQMapStrategy`` read, so the maps are trained
self-supervised: each series is re-rendered with its header protocol and compared
with the acquired one. M4Raw carries no reference maps.

``adc_from_diffusion`` computes the ADC from the diffusion pair of the input and averages it with
the ADC the network expects, by a weight the network predicts per voxel. A network without the
measurement learns that lesions have a raised ADC, which is wrong for acute stroke, whose only
clear sign is on the diffusion image; the measurement alone is noisier in normal tissue.

``acquisition_conditioning`` adds each contrast's ``acquisition_vector`` to the trunk's input, so
the protocol of a channel may differ from item to item. ``uncertainty`` adds ``<map>_log_var``, the
log variance of each map's log error. ``neighbor_slices = k`` adds the contrasts of the ``k``
slices on either side as input channels. All are off by default.

``contrast_fusion: set`` reads the contrasts through :class:`SetFusion` instead of as input
channels, so their number and order are free. ``acquisition_extras`` widens the conditioning.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import cast

import torch
from torch import nn

from spectramr.infrastructure.physics.signal_models.spin_echo_maps import (
    diffusion_adc,
    diffusion_adc_present,
)
from spectramr.models.multi_param.acquisition_embedding import (
    ACQUISITION_WIDTH,
    AcquisitionEmbedding,
    check_extras,
)
from spectramr.models.multi_param.multi_parameter_mapping import MultiParameterHead
from spectramr.models.multi_param.set_fusion import SetFusion
from spectramr.models.reconstruction.unet import UNet, UNetConfig
from spectramr.models.registry import register_model

__all__ = ["MultiParamMapping"]

#: Below this ADC (mm^2/s) a tissue voxel's measurement is noise.
_ADC_FLOOR = 5e-5


@register_model(
    name="multi_param_mapping",
    training_mode="multi_param_mapping",
    spatial_dims=(2,),
    input_domain="image",
    output_domain="image",
)
class MultiParamMapping(nn.Module):
    """U-Net trunk + :class:`MultiParameterHead`; ``forward`` returns the parameter maps."""

    #: FSDP units under ``auto_wrap_policy: declared_blocks``.
    shard_blocks = ("trunk",)

    #: The Tier-2 probe scores one map, and rebuilds these inputs for each probe image.
    synthetic_forward_probe_output_channels = 1
    synthetic_forward_probe_kwargs_follow_input = True

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 1,
        spatial_dims: int = 2,
        base_channels: int = 64,
        depth: int = 4,
        t1_scale_ms: float = 1000.0,
        t2_scale_ms: float = 100.0,
        num_seg_classes: int = 0,
        adc_scale: float = 0.0,
        adc_from_diffusion: bool = False,
        acquisition_conditioning: bool = False,
        uncertainty: bool = False,
        neighbor_slices: int = 0,
        perfusion_scale: float = 0.0,
        contrast_fusion: str = "stacked",
        acquisition_extras: Sequence[str] = (),
    ) -> None:
        super().__init__()
        #: Contrasts of ``x``; the trunk may be wider.
        self.in_channels = in_channels
        if contrast_fusion not in ("stacked", "set"):
            raise ValueError(f"contrast_fusion must be 'stacked' or 'set', got {contrast_fusion!r}")
        if acquisition_extras and not acquisition_conditioning:
            raise ValueError("acquisition_extras needs acquisition_conditioning")
        if contrast_fusion == "set" and neighbor_slices:
            raise ValueError("contrast_fusion 'set' does not read neighbor_slices")
        if adc_from_diffusion and not adc_scale:
            raise ValueError("adc_from_diffusion needs adc_scale, the scale of the expected ADC")
        #: The strategy then hands ``forward`` the (TR, TE, b) of each contrast.
        self.reads_protocols = adc_from_diffusion
        # The heads start constant; the measured ADC is the map that reads the input from step 0.
        self.synthetic_forward_probe_output_key = "adc" if adc_from_diffusion else None
        if spatial_dims != 2:
            raise ValueError(f"multi_param_mapping is 2-D; got spatial_dims={spatial_dims}")
        if depth < 1 or base_channels < 1:
            raise ValueError(f"depth={depth} and base_channels={base_channels} must be >= 1")
        #: The strategy then hands ``forward`` each contrast's ``acquisition_vector``.
        self.reads_acquisition = acquisition_conditioning
        #: ``forward`` takes ``present``, so contrasts may be withheld.
        self.reads_presence = True
        self.predicts_variance = uncertainty
        #: The strategy appends these to each contrast's ``acquisition_vector``.
        self.acquisition_extras = check_extras(acquisition_extras)
        extra, code_width = 0, 0
        if acquisition_conditioning:
            self.acquisition = AcquisitionEmbedding(extras=len(self.acquisition_extras))
            code_width = self.acquisition.width + 1
            extra = in_channels * code_width
        self.fusion = SetFusion(code_width) if contrast_fusion == "set" else None
        #: Set by a network with further heads: ``forward`` then returns ``features`` too.
        self.returns_features = False
        if neighbor_slices < 0:
            raise ValueError(f"neighbor_slices must be >= 0, got {neighbor_slices}")
        #: ``[B, 2 k N_c, H, W]``: the contrasts of the neighbouring slices.
        self.neighbor_channels = 2 * neighbor_slices * in_channels
        self.reads_neighbors = neighbor_slices > 0
        extra += self.neighbor_channels
        self.trunk = UNet(
            UNetConfig(
                in_channels=(in_channels + extra if self.fusion is None else self.fusion.out_channels)
                + adc_from_diffusion,
                out_channels=base_channels,
                features=tuple(base_channels * 2**i for i in range(depth + 1)),
                depth=depth,
            )
        )
        self.head = MultiParameterHead(
            base_channels,
            num_seg_classes=num_seg_classes,
            t1_scale_ms=t1_scale_ms,
            t2_scale_ms=t2_scale_ms,
            adc_scale=adc_scale,
            perfusion_scale=perfusion_scale,
        )

        #: Logit of the measurement's weight; zero at the start, so both count equally.
        self.adc_trust = nn.Conv2d(base_channels, 1, 1) if adc_from_diffusion else None
        #: Zero at the start: unit variance of the log error.
        maps = ("t1_ms", "t2_ms", "pd") + (("adc",) if adc_scale > 0 else ())
        maps += ("perfusion",) if perfusion_scale > 0 else ()
        self.log_var_names = tuple(f"{m}_log_var" for m in maps) if uncertainty else ()
        self.log_var_head = nn.Conv2d(base_channels, len(maps), 1) if uncertainty else None
        for conv in (self.adc_trust, self.log_var_head):
            if conv is not None:
                nn.init.zeros_(conv.weight)
                nn.init.zeros_(cast(torch.Tensor, conv.bias))

    def forward(
        self,
        x: torch.Tensor,
        protocols: Sequence[tuple[float, float, float]] | None = None,
        *,
        acquisition: torch.Tensor | None = None,
        present: torch.Tensor | None = None,
        neighbors: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """``present`` ``[B, N_c]`` 1 for a contrast that was acquired; the others are read as 0."""
        if (acquisition is None) == self.reads_acquisition:
            raise ValueError(
                "multi_param_mapping: acquisition is read if and only if acquisition_conditioning"
            )
        if (neighbors is None) == self.reads_neighbors:
            raise ValueError("multi_param_mapping: neighbors go with neighbor_slices > 0")
        if neighbors is not None and neighbors.shape[1] != self.neighbor_channels:
            raise ValueError(
                f"neighbors must hold {self.neighbor_channels} channels, got {neighbors.shape[1]}"
            )
        if present is not None:
            x = x * present[:, :, None, None]
            if neighbors is not None:
                # Ordered slice by slice: contrast c of slice s is channel s * N_c + c.
                repeat = neighbors.shape[1] // present.shape[1]
                neighbors = neighbors * present.repeat(1, repeat)[:, :, None, None]
        codes = None
        if self.reads_acquisition:
            codes = self.acquisition(acquisition, present, x.shape[-2:])
        inputs = [x]
        if self.fusion is not None:
            per_contrast = None if codes is None else codes.unflatten(1, (x.shape[1], -1))
            inputs = [self.fusion(x, per_contrast, present)]
        if self.adc_trust is not None:
            if protocols is None:
                raise ValueError("adc_from_diffusion needs the (TR, TE, b) of each contrast")
            if present is None:
                measured, valid = diffusion_adc(x, protocols), None
            else:
                measured, valid = diffusion_adc_present(x, protocols, present)
            measured = measured.clamp_min(_ADC_FLOOR)
            log_measured = (measured / 1e-3).log()
            inputs.append(log_measured if valid is None else log_measured * valid)
        if codes is not None and self.fusion is None:
            inputs.append(codes)
        if neighbors is not None:
            inputs.append(neighbors)
        features = torch.relu(self.trunk(torch.cat(inputs, dim=1)))
        maps = self.head(features)
        if self.returns_features:
            maps["features"] = features
        if self.log_var_head is not None:
            maps.update(zip(self.log_var_names, self.log_var_head(features).split(1, 1), strict=True))
        if self.adc_trust is None:
            return maps
        expected = maps["adc"].clamp_min(_ADC_FLOOR).log()
        trust = torch.sigmoid(self.adc_trust(features))
        if valid is not None:
            trust = trust * valid
        return {**maps, "adc": torch.lerp(expected, measured.log(), trust).exp()}

    def synthetic_forward_probe_kwargs(self, x: torch.Tensor) -> dict[str, object]:
        """What the strategy hands ``forward`` beside ``x``; the last contrast is the diffusion
        one."""
        batch, contrasts = x.shape[:2]
        out: dict[str, object] = {}
        if self.reads_protocols:
            out["protocols"] = [
                (4000.0, 90.0, 1000.0 if i == contrasts - 1 else 0.0) for i in range(contrasts)
            ]
        if self.reads_acquisition:
            width = ACQUISITION_WIDTH + len(self.acquisition_extras)
            out["acquisition"] = x.new_full((batch, contrasts, width), 0.5)
        if self.reads_neighbors:
            out["neighbors"] = x.repeat(1, self.neighbor_channels // contrasts, 1, 1)
        return out

    def predict_parameters(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """(rho, T1 ms, T2 ms) in the render's names; PD is the apparent proton density."""
        maps = self(x)
        return {"rho": maps["pd"], "t1": maps["t1_ms"], "t2": maps["t2_ms"]}
