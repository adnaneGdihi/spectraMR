"""Frozen copy of the torch k-t sampler and radial/EPI trajectory builders removed by the move to spectramr_io.masks, kept as the characterization reference."""

import torch


def _gaussian_log_density(grid: tuple[int, ...], sigma: float) -> torch.Tensor:
    axes = [torch.linspace(-1.0, 1.0, n) for n in grid]
    r2 = torch.zeros(grid)
    for g in torch.meshgrid(*axes, indexing="ij"):
        r2 = r2 + g**2
    return -r2 / (2 * sigma**2)


def _centre_box(grid: tuple[int, ...], fraction: float) -> torch.Tensor:
    box = torch.zeros(grid, dtype=torch.bool)
    index = []
    for n in grid:
        width = max(1, round(n * fraction))
        start = n // 2 - width // 2
        index.append(slice(start, start + width))
    box[tuple(index)] = True
    return box


def kt_variable_density_mask(
    shape: tuple[int, ...],
    acceleration: float,
    *,
    grid_ndim: int = 2,
    center_fraction: float = 0.08,
    sigma: float = 0.3,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    if grid_ndim not in (1, 2) or len(shape) < grid_ndim:
        raise ValueError(f"grid_ndim must be 1 or 2 and fit in shape {shape}; got {grid_ndim}")
    if acceleration < 1.0:
        raise ValueError(f"acceleration must be >= 1, got {acceleration}")
    if sigma <= 0.0 or not 0.0 <= center_fraction < 1.0:
        raise ValueError(
            f"need sigma > 0 and 0 <= center_fraction < 1; got {sigma}, {center_fraction}"
        )
    grid = tuple(shape[len(shape) - grid_ndim :])
    leading = tuple(shape[: len(shape) - grid_ndim])
    n_points = 1
    for n in grid:
        n_points *= n
    budget = round(n_points / acceleration)
    centre = _centre_box(grid, center_fraction).flatten()
    n_centre = int(centre.sum())
    if n_centre > budget:
        raise ValueError(
            f"the centre box holds {n_centre} points but R={acceleration} allows {budget} per frame on a {grid} grid; lower center_fraction or acceleration"
        )
    frames = 1
    for n in leading:
        frames *= n
    uniform = torch.rand((frames, n_points), generator=generator).clamp_(1e-12, 1.0 - 1e-07)
    keys = _gaussian_log_density(grid, sigma).flatten() - torch.log(-torch.log(uniform))
    keys = keys.masked_fill(centre, float("inf"))
    chosen = torch.topk(keys, budget, dim=1).indices
    mask = torch.zeros((frames, n_points), dtype=torch.bool)
    mask.scatter_(1, chosen, True)
    return mask.reshape(shape)


class TrajectoryFactory:
    @staticmethod
    def get_radial_trajectory(
        im_size: tuple[int, int] = (320, 320),
        num_spokes: int = 128,
        samples_per_spoke: int | None = None,
        golden_angle: bool = False,
        device: str | torch.device = "cpu",
    ) -> tuple[torch.Tensor, torch.Tensor]:
        N = max(im_size)
        if samples_per_spoke is None:
            samples_per_spoke = N
        if golden_angle:
            ga = torch.pi * (5**0.5 - 1) / 2
            angles = torch.arange(num_spokes, device=device) * ga
        else:
            angles = torch.arange(num_spokes, device=device) * torch.pi / num_spokes
        r = torch.linspace(-0.5, 0.5, samples_per_spoke, device=device)
        kx = r.unsqueeze(0) * torch.cos(angles.unsqueeze(1))
        ky = r.unsqueeze(0) * torch.sin(angles.unsqueeze(1))
        kx = kx.flatten() * 2 * torch.pi
        ky = ky.flatten() * 2 * torch.pi
        trajectory = torch.stack([kx, ky], dim=0)
        r_flat = torch.abs(r).repeat(num_spokes)
        dcf = r_flat / (r_flat.sum() + 1e-08) * r_flat.numel()
        dcf[dcf == 0] = dcf[dcf > 0].min()
        return (trajectory, dcf.to(device))

    @staticmethod
    def get_epi_trajectory(
        im_size: tuple[int, int] = (320, 320),
        acceleration: int = 1,
        device: str | torch.device = "cpu",
    ) -> tuple[torch.Tensor, torch.Tensor]:
        H, W = im_size
        if acceleration < 1:
            raise ValueError(f"acceleration must be >= 1, got {acceleration}")
        num_pe = H // acceleration
        kx_line = torch.linspace(-0.5, 0.5, W, device=device)
        ky_lines = torch.linspace(-0.5, 0.5, num_pe, device=device)
        all_kx = []
        all_ky = []
        for i, ky in enumerate(ky_lines):
            if i % 2 == 0:
                all_kx.append(kx_line)
            else:
                all_kx.append(kx_line.flip(0))
            all_ky.append(torch.full((W,), ky, device=device))
        kx = torch.cat(all_kx) * 2 * torch.pi
        ky = torch.cat(all_ky) * 2 * torch.pi
        trajectory = torch.stack([kx, ky], dim=0)
        dcf = torch.ones(trajectory.shape[1], device=device)
        return (trajectory, dcf)
