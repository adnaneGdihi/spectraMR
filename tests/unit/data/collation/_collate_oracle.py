"""``ImageCollateStrategy.collate`` as it stood before the per-batch trims: the parity oracle.

Logic verbatim from the previous revision; only comments and the docstring were dropped.
"""

from __future__ import annotations

from typing import Any

import torch

from spectramr.data.collation.strategies import ImageCollateStrategy


class OracleImageCollate(ImageCollateStrategy):
    """The previous ``collate`` on the current class (every other method is shared)."""

    def collate(self, batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        import logging

        logger = logging.getLogger(__name__)

        if batch and isinstance(batch[0], dict):
            elem_keys = list(batch[0].keys())
            logger.debug(f"[COLLATE] batch[0] keys: {elem_keys}")

        from spectramr.data.batch_types import TrainingBatch

        if batch and isinstance(batch[0], TrainingBatch):
            new_batch = []
            for item in batch:
                d = {
                    "input": item.input,
                    "target": item.target,
                }
                if item.mask is not None:
                    d["mask"] = item.mask

                if item.metadata:
                    d.update(item.metadata)
                new_batch.append(d)
            batch = new_batch

        self.validate_batch(batch)

        elem = batch[0]
        collated = {}
        depth_dim = 1  # Track depth for 3D to 2D flattening

        _key_sets = [set(d.keys()) for d in batch]
        _union: set = set().union(*_key_sets) if _key_sets else set()
        _missing = {k: sum(k not in ks for ks in _key_sets) for k in _union}
        _partial = {k: n for k, n in _missing.items() if n}
        if _partial:
            raise ValueError(
                f"Batch samples disagree about which keys they carry: "
                f"{ {k: f'{n}/{len(batch)} samples missing' for k, n in sorted(_partial.items())} }. "
                "Collating the intersection would silently drop a mechanism's "
                "input; collating the union would stack absent tensors. Emit "
                "the same keys for every sample, or route this dataset through "
                "the 'robust' collate strategy, which is built for ragged "
                "batches."
            )

        for key in elem:
            items = [d[key] for d in batch]

            if hasattr(items[0], "data") and hasattr(items[0], "affine"):
                tensors = [item.data for item in items]
            elif isinstance(items[0], torch.Tensor):
                tensors = items
            else:
                collated[key] = items
                continue

            shapes = [t.shape for t in tensors]

            if self.allow_variable_shapes:
                if all(s == shapes[0] for s in shapes):
                    stacked = torch.stack(tensors)
                else:
                    collated[key] = tensors
                    collated[f"{key}_shapes"] = shapes
                    continue
            else:
                max_shape = (
                    tuple(max(s) for s in zip(*shapes, strict=False)) if shapes else shapes[0]
                )

                if all(s == max_shape for s in shapes):
                    stacked = torch.stack(tensors)
                else:
                    _channel_counts = {int(t.shape[0]) for t in tensors}
                    if len(_channel_counts) > 1:
                        raise ValueError(
                            f"Batch key {key!r} mixes channel counts "
                            f"{sorted(_channel_counts)}. Channels are physical "
                            "(coils / contrasts), so padding them to a common "
                            "size aligns element c of one sample against a "
                            "different element c of another — and centre "
                            "padding additionally SHIFTS the indices. Group "
                            "samples by receive array, or compress coils to a "
                            "fixed rank before collation."
                        )
                    if self.on_unequal_extent == "raise":
                        raise ValueError(
                            f"Training batch key {key!r} mixes spatial extents "
                            f"{sorted({tuple(s) for s in shapes})}. Padding them would feed "
                            "zeros to the loss as real pixels (training has no un-pad "
                            "step). Fix the extents (data.crop_or_pad, data.resample, "
                            "batch_size 1) or set "
                            "data.collation.train_unequal_extents: pad."
                        )

                    padded = []
                    pad_record: list[list[tuple[int, int]] | None] = []
                    for t in tensors:
                        if t.shape == max_shape:
                            padded.append(t)
                            pad_record.append(None)
                        else:
                            pad_amounts = []
                            for i in range(len(max_shape)):
                                diff = max_shape[i] - t.shape[i]
                                pad_before = diff // 2
                                pad_after = diff - pad_before
                                pad_amounts.append((pad_before, pad_after))

                            pad_flat = []
                            for pad in reversed(pad_amounts):
                                pad_flat.extend(pad)

                            fpad_mode = (
                                "constant" if self.padding_mode == "zeros" else self.padding_mode
                            )
                            padded_t = torch.nn.functional.pad(
                                t,
                                pad_flat,
                                mode=fpad_mode,
                                value=self.padding_value,
                            )
                            padded.append(padded_t)
                            pad_record.append(pad_amounts)
                    stacked = torch.stack(padded)
                    if any(rec is not None for rec in pad_record):
                        collated[f"{key}_padding"] = pad_record

            if self.squeeze_depth_dim and stacked.ndim == 5 and stacked.shape[-1] == 1:
                stacked = stacked.squeeze(-1)
            elif self.flatten_3d_to_2d and stacked.ndim == 5:
                B, C, H, W, D = stacked.shape
                depth_dim = D
                stacked = stacked.permute(0, 4, 1, 2, 3).reshape(B * D, C, H, W)

            collated[key] = stacked

        if "contrast_idx" not in collated and any("contrast_idx" in b for b in batch):
            collated["contrast_idx"] = torch.stack(
                [b.get("contrast_idx", torch.tensor(0, dtype=torch.long)) for b in batch]
            )

        if self.flatten_3d_to_2d and depth_dim > 1:
            for key, value in collated.items():
                if (
                    isinstance(value, torch.Tensor)
                    and value.ndim in (1, 2)
                    and value.shape[0] == len(batch)
                ):
                    collated[key] = value.repeat_interleave(depth_dim, dim=0)

        if self.validate_nans:
            for key, value in collated.items():
                if not isinstance(value, torch.Tensor):
                    continue
                if not value.is_floating_point() and not value.is_complex():
                    continue
                if bool(torch.isfinite(value.sum())):
                    continue
                finite = torch.isfinite(value)
                if bool(finite.all()):
                    continue
                bad = int((~finite).sum().item())
                nan_count = int(torch.isnan(value).sum().item())
                raise ValueError(
                    f"[COLLATE] Key {key!r} carries {bad}/{value.numel()} "
                    f"non-finite values ({nan_count} NaN, {bad - nan_count} +/-inf) "
                    f"in a batch of {len(batch)} sample(s); shape={tuple(value.shape)}, "
                    f"dtype={value.dtype}. The batch was NOT repaired: substituting "
                    "zeros here would train the model on fabricated background and "
                    "hide the corrupt source volume. Find the offending file (the "
                    "dataset layer logs the path on load) and exclude or re-export "
                    "it, or set data.collation.validate_nans: false to pass the "
                    "values through unmodified."
                )

        return collated
