"""The tiny seed-0 cohort and linear model the certificate goldens and the operation tests share."""

import torch
from torch import nn

SUBJECTS = ("s0", "s1", "s2", "s3")


class Scale(nn.Module):
    """pred = w * x: a fixed linear model whose weight round-trips through a checkpoint."""

    def __init__(self, w: float = 0.0) -> None:
        super().__init__()
        self.w = nn.Parameter(torch.tensor(w))

    def forward(self, x, **_):
        return self.w * x


def cohort(per_subject: int = 2, batch: int | None = None) -> list[dict]:
    """4 subjects x ``per_subject`` 8x8 images; each batch holds one subject's images."""
    gen = torch.Generator().manual_seed(0)
    out = []
    for sid in SUBJECTS:
        x = torch.rand(per_subject, 1, 8, 8, generator=gen) + 0.5
        y = x * 0.9 + 0.05 * torch.rand(per_subject, 1, 8, 8, generator=gen)
        step = batch or per_subject
        for i in range(0, per_subject, step):
            n = len(x[i : i + step])
            out.append(
                {"input": x[i : i + step], "target": y[i : i + step], "subject_id": [sid] * n}
            )
    return out
