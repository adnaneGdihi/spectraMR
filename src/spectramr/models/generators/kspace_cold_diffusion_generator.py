"""The k-space cold-diffusion generator: the public names, kept at their old import path.

The code lives in ``spectramr.models.generators.kspace_cold_diffusion``; importing this module registers the model.
"""

from spectramr.models.generators.kspace_cold_diffusion.fourier_bridge.network import (
    FourierBridgeNetwork,
)
from spectramr.models.generators.kspace_cold_diffusion.generator import (
    KSpaceColdDiffusionGenerator,
)
from spectramr.models.generators.kspace_cold_diffusion.kwarg_refusals.branch_knobs import (
    KwargRefusal,
)
from spectramr.models.generators.kspace_cold_diffusion.kwarg_refusals.refusals import (
    attention_plan_args,
)
from spectramr.models.generators.kspace_cold_diffusion.kwarg_refusals.seat_facts import (
    built_geometry_planes,
    network_seat_inputs,
)
from spectramr.models.generators.kspace_cold_diffusion.kwarg_refusals.smaps import (
    config_expects_smaps_concat,
    model_expects_smaps_concat,
)
from spectramr.models.generators.kspace_cold_diffusion.pure_unet import PureKSpaceUNet
from spectramr.models.generators.kspace_cold_diffusion.unet_blocks.channel_adapter import (
    ChannelAdapter,
)
from spectramr.models.generators.kspace_cold_diffusion.unet_blocks.crop_pad import (
    KSpaceCrop,
)
from spectramr.models.generators.kspace_cold_diffusion.unet_blocks.down_block import (
    KSpaceDownsampleBlock,
)
from spectramr.models.generators.kspace_cold_diffusion.unet_blocks.unet_block import (
    KSpaceUNetBlock,
)
from spectramr.models.generators.kspace_cold_diffusion.unet_blocks.up_block import (
    KSpaceUpsampleBlock,
)

__all__ = [
    "ChannelAdapter",
    "FourierBridgeNetwork",
    "KSpaceColdDiffusionGenerator",
    "KSpaceCrop",
    "KSpaceDownsampleBlock",
    "KSpaceUNetBlock",
    "KSpaceUpsampleBlock",
    "KwargRefusal",
    "PureKSpaceUNet",
    "attention_plan_args",
    "built_geometry_planes",
    "config_expects_smaps_concat",
    "model_expects_smaps_concat",
    "network_seat_inputs",
]
