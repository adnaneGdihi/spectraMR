"""The values `prepare_validation` resolves once and the later stages of a validation pass read."""

import dataclasses
from typing import Any


@dataclasses.dataclass(slots=True)
class ValidationPass:
    """What `prepare_validation` resolves once and the later stages read; per-batch counters stay locals."""

    _pre_visual_ids: Any
    capture_images: Any
    log_difference_images: Any
    log_input_images: Any
    logging_config: Any
    max_images_per_batch: Any
    save_validation_images: Any
    batch_rows: Any
    _mem_trace: Any
    _ema_swap_context: Any
    _batch_axes: Any
    _max_val_batches: Any
    _device_prefetch: int
    _gen_timesteps_cache: Any
    _held_out: Any
    _embeds: Any
    _vs_params: Any
