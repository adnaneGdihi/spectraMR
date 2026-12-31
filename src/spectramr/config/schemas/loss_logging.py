"""Loss CSV logging configuration schema.

Three fields are consumed:

- ``frequency`` (``training_loop.py``, via :func:`resolve_loss_row_every`): the loss CSV
  row cadence, on the steps ``logging.intervals.log`` already transfers to the host.
- ``output_dir`` (``pinn_strategy.py``, ``hpo.py``): directory for per-step loss CSV files.
- ``csv_path`` (``hpo.py``, ``paired_arms_audit.py``): the loss CSV itself.

``csv_path`` was dropped in the 2026-05 sweep as "never wired", but it has both a
producer and a consumer: ``hpo.py:438`` writes it into every trial YAML and
``paired_arms_audit.py:111`` audits it. Under ``extra='ignore'`` the write was
silently discarded on load, so the audit read a key that could not survive the
trip -- producer and consumer, no transport (issue #795). 323 arms declare it.

The remaining fields removed in that sweep (include_metrics, buffer_size,
flush_interval, compute_psnr/ssim/mae/mse/fid/lpips/hfen, metric_interval,
domain, transform, enabled, enable_tracking) genuinely have no reader and stay
out: declaring an unread knob is pitfall #15. ``DEAD_KEYS`` keeps the arms
that still set them loadable.
"""

from pydantic import BaseModel, Field

from spectramr.config.schemas.strictness import DeadKeySchema


class LossLoggingConfigSchema(DeadKeySchema):
    """Loss CSV logging — frequency and output directory."""

    model_config = {
        "protected_namespaces": (),
        "extra": "ignore",
        "frozen": True,
    }
    DEAD_KEYS = frozenset(
        {
            "buffer_size",
            "enable_tracking",
            "enabled",
            "include_metrics",
            "log_interval",
        }
    )

    frequency: int = Field(
        default=1,
        ge=1,
        description=(
            "Write a loss CSV row every N steps: 1 (every logged step) or a multiple of "
            "logging.intervals.log"
        ),
    )
    output_dir: str | None = Field(
        default=None,
        description="Directory for per-step loss CSV files (used by HPO and PINN strategy)",
    )
    csv_path: str | None = Field(
        default=None,
        description="Per-step loss CSV file (written by hpo.py, audited by paired_arms_audit.py)",
    )


def resolve_loss_row_every(
    loss_logging: LossLoggingConfigSchema | None, log_interval: int
) -> int:
    """The step cadence of loss CSV rows; raises unless it rides ``logging.intervals.log``.

    Rows are written only on logged steps, the loop's one host transfer, so a cadence finer
    than ``log_interval`` or off its multiples cannot be honoured without new syncs.
    """
    every = 1 if loss_logging is None else loss_logging.frequency
    if every != 1 and every % log_interval != 0:
        raise ValueError(
            f"loss_logging.frequency={every} must be 1 or a multiple of "
            f"logging.intervals.log={log_interval}: loss CSV rows are written only on "
            "logged steps. Set it to 1, or to a multiple of the log interval."
        )
    return every


__all__ = ["LossLoggingConfigSchema", "resolve_loss_row_every"]
