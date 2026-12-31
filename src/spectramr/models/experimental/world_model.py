from typing import cast

import torch
import torch.nn as nn
import torch.nn.functional as F

from spectramr.models.blocks.swin import SwinBlock
from spectramr.models.registry import register_model


class FourierNeuralOperator2D(nn.Module):
    """
    Paradigm 1 & 4: Resolution-Agnostic Generator.
    Learns the continuous function of the MRI signal in frequency domain.
    """

    def __init__(self, in_channels, out_channels, modes1=16, modes2=16, width=64):
        super().__init__()
        self.modes1 = modes1
        self.modes2 = modes2
        self.width = width
        self.fc0 = nn.Linear(in_channels, width)

        self.conv0 = SpectralConv2d(width, width, modes1, modes2)
        self.conv1 = SpectralConv2d(width, width, modes1, modes2)
        self.w0 = nn.Conv2d(width, width, 1)
        self.w1 = nn.Conv2d(width, width, 1)

        self.fc1 = nn.Linear(width, 128)
        self.fc2 = nn.Linear(128, out_channels)

    def forward(self, x):
        # x: [Batch, C, H, W]
        B, C, H, W = x.shape
        x = x.permute(0, 2, 3, 1)  # [B, H, W, C]
        x = self.fc0(x)
        x = x.permute(0, 3, 1, 2)  # [B, Width, H, W]

        x1 = self.conv0(x)
        x2 = self.w0(x)
        x = F.gelu(x1 + x2)

        x1 = self.conv1(x)
        x2 = self.w1(x)
        x = F.gelu(x1 + x2)

        x = x.permute(0, 2, 3, 1)
        x = self.fc1(x)
        x = F.gelu(x)
        x = self.fc2(x)
        return x.permute(0, 3, 1, 2)


class SpectralConv2d(nn.Module):
    """SpectralConv2d class."""

    def __init__(self, in_channels, out_channels, modes1, modes2):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes1 = modes1
        self.modes2 = modes2

        self.scale = 1 / (in_channels * out_channels)
        self.weights1 = nn.Parameter(
            self.scale * torch.rand(in_channels, out_channels, modes1, modes2, dtype=torch.cfloat)
        )
        self.weights2 = nn.Parameter(
            self.scale * torch.rand(in_channels, out_channels, modes1, modes2, dtype=torch.cfloat)
        )

    def compl_mul2d(self, input, weights):
        return torch.einsum("bixy,ioxy->boxy", input, weights)

    def forward(self, x):
        batchsize = x.shape[0]
        # Compute Fourier coeff
        x_ft = torch.fft.rfft2(x)

        # Multiply relevant Fourier modes
        out_ft = torch.zeros(
            batchsize,
            self.out_channels,
            x.size(-2),
            x.size(-1) // 2 + 1,
            dtype=torch.cfloat,
            device=x.device,
        )

        out_ft[:, :, : self.modes1, : self.modes2] = self.compl_mul2d(
            x_ft[:, :, : self.modes1, : self.modes2], self.weights1
        )
        out_ft[:, :, -self.modes1 :, : self.modes2] = self.compl_mul2d(
            x_ft[:, :, -self.modes1 :, : self.modes2], self.weights2
        )

        # Return to physical space
        x = torch.fft.irfft2(out_ft, s=(x.size(-2), x.size(-1)))
        return x


class _ChangeConditioning(nn.Module):
    """FiLM of the latent by the elapsed days and the treatment, and a full-resolution branch; its
    last layers start at zero, so the forecast starts at no change. ``gate`` adds the logit of "this
    voxel changes"."""

    def __init__(
        self, in_channels: int, out_channels: int, num_treatments: int, width: int, gate: bool
    ):
        super().__init__()
        self.num_treatments = num_treatments
        self.film = nn.Sequential(
            nn.Linear(2 + num_treatments, 64), nn.GELU(), nn.Linear(64, 2 * width)
        )
        self.stem = nn.Conv2d(in_channels, 32, 3, padding=1)
        self.local = nn.Sequential(nn.Conv2d(32, 32, 3, padding=1), nn.GELU())
        self.head = nn.Conv2d(32, out_channels, 3, padding=1)
        self.local_film = nn.Linear(2 + num_treatments, 64)
        for layer in (self.film[-1], self.head, self.local_film):
            nn.init.zeros_(cast(torch.Tensor, layer.weight))
            nn.init.zeros_(cast(torch.Tensor, layer.bias))
        self.gate = nn.Conv2d(32, 1, 3, padding=1) if gate else None
        if self.gate is not None:
            nn.init.zeros_(self.gate.weight)
            nn.init.constant_(cast(torch.Tensor, self.gate.bias), -2.0)

    def code(self, days: torch.Tensor, treatment: torch.Tensor) -> torch.Tensor:
        days = days.reshape(-1, 1).float()
        # One-hot by scatter: ``F.one_hot`` reads the values on the host to size itself.
        onehot = days.new_zeros(days.shape[0], self.num_treatments)
        onehot.scatter_(1, treatment.reshape(-1, 1), 1.0)
        return torch.cat([days / 180.0, days.log1p() / 5.0, onehot], dim=1)

    def forward(self, x: torch.Tensor, latent: torch.Tensor, code: torch.Tensor):
        gain, bias = self.film(code)[:, :, None, None].chunk(2, dim=1)
        local_gain, local_bias = self.local_film(code)[:, :, None, None].chunk(2, dim=1)
        fine = F.gelu(self.stem(x)) * (1 + local_gain) + local_bias
        fine = self.local(fine)
        gate = None if self.gate is None else self.gate(fine)
        return latent * (1 + gain) + bias, self.head(fine), gate


class _SwinEncoder(nn.Module):
    """Pixels to ``[B, 256, H/4, W/4]`` by a strided stem and two pairs of Swin blocks, the second of
    each pair with shifted windows. H and W are multiples of ``4 * window``."""

    def __init__(self, in_channels: int, width: int = 256, window: int = 8) -> None:
        super().__init__()
        self.window = window
        self.stem = nn.Conv2d(in_channels, width, 4, stride=4)
        self.blocks = nn.ModuleList(
            SwinBlock(width, num_heads=8, window_size=window, shift_size=shift)
            for shift in (0, window // 2, 0, window // 2)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        size = (x.shape[-2], x.shape[-1])
        if any(n % self.window for n in size):
            raise ValueError(f"encoder swin: the image sides must be multiples of {4 * self.window}")
        tokens = x.flatten(2).transpose(1, 2)
        for block in self.blocks:
            tokens = block(tokens, size)
        return tokens.transpose(1, 2).unflatten(2, size)


def _conv_encoder(in_channels: int) -> nn.Module:
    return nn.Sequential(
        nn.Conv2d(in_channels, 64, 3, padding=1),
        nn.GELU(),
        nn.Conv2d(64, 128, 3, stride=2, padding=1),  # 128
        nn.GELU(),
        nn.Conv2d(128, 256, 3, stride=2, padding=1),  # 64
    )


_ENCODERS = {"conv": _conv_encoder, "swin": _SwinEncoder}


@register_model(
    name="generative_world_model",
    training_mode="experimental",
    input_domain="image",
    output_domain="image",
)
class GenerativeWorldModel(nn.Module):
    """
    An encoder (``conv`` or ``swin``) and a Fourier neural operator that decodes its latent.

    ``num_treatments > 0`` makes it forecast a course: ``forward`` takes the elapsed ``days`` and the
    ``treatment`` index and returns ``x``'s first ``out_channels`` plus a predicted change.
    ``change_gate`` multiplies the change by a predicted probability of change (its logit is one more
    output channel); in ``eval`` the gate is 0 or 1, so an unchanged voxel is passed through exactly.
    ``reads_history`` adds the change per 30 days since an earlier visit ``before``, ``days_before``
    days ago, to the input.
    """

    def __init__(
        self,
        image_size: int = 256,
        in_channels: int = 1,
        out_channels: int = 1,
        num_treatments: int = 0,
        change_gate: bool = False,
        encoder: str = "conv",
        reads_history: bool = False,
    ):
        super().__init__()
        if encoder not in _ENCODERS:
            raise ValueError(f"encoder {encoder!r} is not one of {tuple(_ENCODERS)}")
        if reads_history and num_treatments <= 0:
            raise ValueError("generative_world_model: reads_history needs num_treatments > 0")
        self.reads_history = reads_history
        read = in_channels * (2 if reads_history else 1)
        self.encoder = _ENCODERS[encoder](read)

        # FNO Generator (Resolution Agnostic)
        self.generator = FourierNeuralOperator2D(256, out_channels, width=64)

        #: The strategy then hands ``forward`` the days and the treatment.
        self.reads_course = num_treatments > 0
        if change_gate and not self.reads_course:
            raise ValueError("generative_world_model: change_gate needs num_treatments > 0")
        self.gates_change = change_gate
        if num_treatments:
            if out_channels > in_channels:
                raise ValueError("a forecast adds its change to the input: out_channels <= in_channels")
            nn.init.zeros_(self.generator.fc2.weight)
            nn.init.zeros_(self.generator.fc2.bias)
            self.change = _ChangeConditioning(read, out_channels, num_treatments, 256, change_gate)

    def forward(self, x, days=None, treatment=None, before=None, days_before=None):
        # x: [Batch, 1, H, W] ULF Image
        if (days is None or treatment is None) == self.reads_course:
            raise ValueError("generative_world_model: days and treatment go with num_treatments > 0")
        if (before is None or days_before is None) == self.reads_history:
            raise ValueError("generative_world_model: before and days_before go with reads_history")
        now = x
        if self.reads_history:
            months = cast(torch.Tensor, days_before).reshape(-1, 1, 1, 1).to(x.dtype) / 30.0
            x = torch.cat([x, (x - before) / months.clamp_min(1.0 / 30.0)], dim=1)
        latent = self.encoder(x)
        if self.reads_course:
            code = self.change.code(cast(torch.Tensor, days), cast(torch.Tensor, treatment))
            latent, local, gate = self.change(x, latent, code)
        # Latent: [Batch, 256, H/4, W/4]

        # FNO takes the latent physics representation and "hallucinates" the continuous signal
        # We might need to upsample latent to query arbitrary points
        out = self.generator(latent)

        # Ideally FNO outputs at any resolution, here we assume it matches training grid
        # Upsample to original size if FNO operates in latent space
        out = F.interpolate(out, size=x.shape[-2:], mode="bilinear")
        if self.reads_course:
            now, delta = now[:, : out.shape[1]], out + local
            if gate is None:
                return now + delta
            opened = torch.sigmoid(gate) if self.training else (gate > 0).to(delta.dtype)
            return torch.cat([now + opened * delta, gate], dim=1)
        return out
