"""Cold k-space normalisation stage of the model-input preparation."""

import torch

from spectramr.data.batch_types import read_batch_field


def normalize_cold_kspace(self, ctx):
    batch_data = ctx.batch_data
    current_step = ctx.current_step
    input_batch = ctx.input_batch
    scale = ctx.scale
    target_batch = ctx.target_batch
    # Apply normalization for cold diffusion
    if self._is_cold_diffusion() and self._cached_normalize_kspace:
        # Check if dataloader already provided kspace_scale. This MUST go
        # through the mapping protocol: ``batch_data`` here is the object the
        # training loop built with ``BatchAdapter.from_dict`` (see
        # ``pipelines/training_loop.py``), i.e. a TrainingBatch, whose
        # ``kspace_scale`` lives in ``.metadata`` and is unreachable by
        # ``hasattr``. Reading it as absent made the branch below normalize
        # an already-normalized batch a SECOND time.
        kspace_scale_from_batch = read_batch_field(batch_data, "kspace_scale")

        if self._batch_is_already_normalized(batch_data, kspace_scale_from_batch, current_step):
            # Dataloader already normalized the tensors. Extract the scale.
            scale = kspace_scale_from_batch
            if not torch.is_tensor(scale):
                scale = torch.tensor(scale, device=target_batch.device)
            scale = scale.to(target_batch.device)
        else:
            input_batch, target_batch, scale = self.apply_kspace_normalization(
                input_batch, target_batch, current_step=current_step
            )
    ctx.input_batch = input_batch
    ctx.scale = scale
    ctx.target_batch = target_batch
