"""Creation and schema migration of the training metrics CSV header."""

from __future__ import annotations

import csv
import os
from pathlib import Path

from spectramr.core.seeding import seed_stamp
from spectramr.infrastructure.training.strategies.tall_locality import TALL_LOCALITY_LOSS_KEY
from spectramr.models.losses.build_set import declared_build_set
from spectramr.pipelines.training.loop.context import LoopContext
from spectramr.pipelines.training.loop.csv_columns import (
    _csv_metric_names,
    lr_column_names,
    resolve_producer_declared_columns,
    resolve_scheduler_lr_columns,
    strategy_reports_train_metrics,
)


def init_metrics_csv(ctx: LoopContext) -> None:
    config = ctx.config
    is_main_process = ctx.is_main_process
    logging_service = ctx.logging_service
    output_paths = ctx.output_paths
    pipeline = ctx.pipeline
    strategy = ctx.strategy
    # SSOT: Write to output_paths["csv_log_file"] which comes from config.training.output_dir
    # Initialize with standard fields + all configured losses upfront to avoid duplication
    csv_file = None
    csv_fieldnames = None
    # Keys already reported as column-less, so the check below warns ONCE per
    # key rather than once per row. See the write site for why it exists.
    csv_discarded_keys_warned: set[str] = set()
    # Schedulers already reported as yielding no LR, so the emission site
    # warns ONCE per scheduler rather than once per row.
    csv_empty_lr_warned: set[str] = set()
    csv_initialized_once = False
    # Consecutive validation events whose monitor value was non-finite. Reset by
    # the first finite one; escalates to a raise at `patience` (see the monitor
    # block below), because in that state neither early stopping nor best-
    # checkpoint selection can ever fire again.
    consecutive_nonfinite_monitor = 0
    if output_paths and "csv_log_file" in output_paths and is_main_process:
        csv_file = output_paths["csv_log_file"]
        try:
            # Create parent directories if needed
            Path(csv_file).parent.mkdir(parents=True, exist_ok=True)

            # Initialize fieldnames with standard fields + all configured losses
            csv_fieldnames = ["iteration", "epoch"]

            # Add all configured loss fieldnames from config upfront
            # This prevents dynamic header rewrites that can cause duplication
            expected_loss_keys = {"g_total_loss", "loss"}

            # [SSOT] Get expected keys from strategy itself
            if hasattr(strategy, "loss_weights"):
                for loss_name in strategy.loss_weights.keys():  # noqa: SIM118
                    expected_loss_keys.add(loss_name)

            if hasattr(config, "losses") and config.losses is not None:
                enabled_losses = declared_build_set(config.losses)
                # enabled_losses is a flat dict: {loss_name: weight}, not nested
                for loss_name, weight in enabled_losses.items():
                    if weight > 0:
                        expected_loss_keys.add(loss_name)
                        # GAN specific cases
                        if loss_name == "adversarial":
                            expected_loss_keys.add("g_adv_loss")
                            expected_loss_keys.add("d_real_loss")
                            expected_loss_keys.add("d_fake_loss")
                            expected_loss_keys.add("d_total_loss")
                        elif loss_name == "gradient_penalty":
                            expected_loss_keys.add("gradient_penalty")

            # The TALL locality term is folded into the loss dict only when its weight is > 0.
            tall_cfg = getattr(config.training, "tall_sr", None)
            if tall_cfg is not None and tall_cfg.lambda_locality > 0:
                expected_loss_keys.add(TALL_LOCALITY_LOSS_KEY)

            # [DISENTANGLED] Add strategy-specific metrics
            # Check if strategy is disentangled-based (could be in strategy_class name or task designation)
            is_disentangled = (
                config.training
                and hasattr(config.training, "strategy_class")
                and config.training.strategy_class
                and "disentangled" in config.training.strategy_class.lower()
            ) or (
                config.training
                and hasattr(config.training, "task")
                and config.training.task
                and "disentangled" in str(config.training.task).lower()
            )
            if is_disentangled:
                expected_loss_keys.update(
                    [
                        "recon_a",
                        "recon_b",
                        "recon_ba",
                        "style_latent",
                        "content_latent",
                        "kl",
                        "bloch",
                        "anat_lock",
                        "g_adv_loss",
                        "d_total_loss",
                    ]
                )
                # Add components that might be enabled
                for l_name in [
                    "mind_ssc",
                    "ssim",
                    "ms_ssim",
                    "perceptual",
                    "hfen",
                    "ffl",
                    "hist",
                    "explicit_gradient",
                ]:
                    expected_loss_keys.add(l_name)

            # Learning-rate columns, one per scheduler: the row producer writes
            # `losses_scalar[lr_column_name(sched_name)]` for every entry in
            # `pipeline.schedulers`, and `extrasaction="ignore"` drops any key the
            # header lacks. Derived from the SAME mapping the producer iterates, not
            # from a config re-read (non-negotiable 17); schedulers are built during
            # bootstrap, so the names are known at header time.
            expected_lr_keys = lr_column_names(getattr(pipeline, "schedulers", None))

            # Dynamically extract training metrics from config.metrics
            expected_metrics = set()
            metrics_block = getattr(config, "metrics", None)
            if strategy_reports_train_metrics(strategy) and metrics_block is not None:
                metrics_dict = (
                    config.metrics.model_dump() if hasattr(config.metrics, "model_dump") else {}
                )

                for metric_name in _csv_metric_names(metrics_dict):
                    expected_metrics.add(f"train_{metric_name}")

            # [#1682] A CSV row has THREE upstream sources, and only one of them
            # is the config. Resolving the header from the config alone is what
            # made three measured values vanish every step on
            # ``experiment_11_attention_none``. The sources are:
            #
            #   (a) the step executor -- ``f"{name}_loss"``. Excluded on purpose;
            #       see ``_EXECUTOR_ALIAS_KEYS`` at module scope for why.
            #   (b) the strategy -- ``_last_step_metrics`` / ``_loss_dict_reuse``.
            #       Config-derivable EXCEPT where the producer renames between
            #       knob and metric, which only the producer can bridge, so it
            #       declares those keys itself.
            #   (c) this loop -- ``lr_{sched_name}`` at the emission site below.
            #       Loop-owned start to finish, so the loop seeds them here.
            #
            # (c): ``pipeline.schedulers`` is assigned once when the training
            # environment is constructed (``builders/environment.py``) and
            # never mutated afterwards, so its keys are already final here --
            # this is the same dict the emission site iterates, not a guess at
            # what it will hold.
            expected_metrics.update(resolve_scheduler_lr_columns(pipeline))

            # (b): producer-declared keys. These join the LOSS set, not the
            # metric set, so they also appear in the "Configured Losses in
            # Header" startup line -- they are loss terms, and that line is how
            # an operator confirms a declared term reached the header.
            expected_loss_keys.update(resolve_producer_declared_columns(strategy))

            # NO `validation.scoring.compute` NAMES HERE EITHER. The training-metric
            # computer is fed ONLY `_extract_metrics_from_config(config.metrics)`; no
            # path carries `validation.scoring.compute` to a training batch, so a
            # `train_*` column for it would stay permanently empty.

            # NO `val_*` COLUMNS IN THIS FILE. This writer cannot populate them,
            # and a header that promises them is pitfall #15 in artifact form.
            #
            # The row written below is `{"iteration", "epoch", **losses_scalar}`,
            # and `losses_scalar` derives from `losses_history` -- the TRAINING
            # step's losses. Validation metrics go to their own file, written by
            # `train.py` (`validation_csv_for`) on its own cadence. Measured
            # across every populated training CSV in `tests_experiments/`:
            # **70 files, 20,959 data rows, zero `val_*` cells populated.**
            #
            # An always-empty column is worse than an absent one: a reader cannot
            # tell "validation did not run" from "this file never carries this
            # column". Three independent downstream workarounds exist for exactly
            # that ambiguity, and each becomes a no-op once the columns are gone:
            #   * `_summarise_best_metrics_from_csv` reads the validation CSV as
            #     well -- feeding `final_metrics.best` from this file alone made
            #     every headline artifact say validation produced nothing, on runs
            #     where it produced alarming numbers (#481);
            #   * `_select_current_run_rows` plus the `final_iteration` filter
            #     empty the window rather than attribute a previous run's curve to
            #     this one (#586);
            #   * `_melt_metrics_csv` drops all-empty columns so they cannot
            #     surface as phantom all-NaN series in the learning-curve figure.
            # All three key off the header actually present, so dropping the
            # columns is safe for every known consumer.

            # The cascading acceleration sweep is NOT a set of columns here. It lands
            # in its own TALL file, one row per (iteration, severity point) -- see
            # `core/cascading_validation.py`. This file stays one row per ITERATION:
            # a tall layout would repeat every training loss once per level in a file
            # the report aggregator reads as one row per pass.
            csv_fieldnames.extend(sorted(expected_loss_keys))
            csv_fieldnames.extend(sorted(expected_metrics))
            csv_fieldnames.extend(sorted(expected_lr_keys))
            csv_fieldnames.extend(seed_stamp())
            csv_fieldnames = list(
                dict.fromkeys(csv_fieldnames)
            )  # Remove duplicates while preserving order

            # Only write header once at startup
            file_exists = os.path.isfile(csv_file)
            if not file_exists:
                with open(csv_file, "w", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=csv_fieldnames)
                    writer.writeheader()
                logging_service.log_info(
                    f"Initialized training metrics CSV with {len(csv_fieldnames)} fields: {csv_file}"
                )
                logging_service.log_info(
                    f"[CSV] Configured Losses in Header: "
                    f"{', '.join([k for k in csv_fieldnames if k in expected_loss_keys and k not in ['g_total_loss', 'loss', 'diffusion']])}"
                )
                csv_initialized_once = True  # noqa: F841
            elif file_exists:
                # ⚠️ CRITICAL: If file exists, MUST update header to include new enabled losses
                # This handles the case where config changed between runs
                try:
                    with open(csv_file, newline="") as f:
                        reader = csv.DictReader(f)
                        existing_fieldnames = list(reader.fieldnames) if reader.fieldnames else []

                    # Sanity-check: if the file was written without a proper header
                    # (e.g. a previous crash left raw data rows as the first line),
                    # the DictReader will misinterpret the data row as the header.
                    # Detect this by checking whether "iteration" appears as a field.
                    is_corrupted = (
                        len(existing_fieldnames) == 0 or "iteration" not in existing_fieldnames
                    )
                    if is_corrupted:
                        logging_service.log_warning(
                            f"[CSV] Existing file appears corrupted (no 'iteration' column). "
                            f"Recreating with correct header. existing_fieldnames={existing_fieldnames[:5]}"
                        )
                        with open(csv_file, "w", newline="") as f:
                            writer = csv.DictWriter(f, fieldnames=csv_fieldnames)
                            writer.writeheader()
                        # csv_fieldnames already correct — nothing more to do
                    else:
                        # Merge: existing fields + newly configured losses
                        # This ensures new losses added to config show up in CSV
                        merged_fieldnames = list(
                            dict.fromkeys(existing_fieldnames + csv_fieldnames)
                        )

                        if merged_fieldnames != existing_fieldnames:
                            # Schema changed: read all data, rewrite with new header
                            logging_service.log_info(
                                f"[CSV] Schema evolution detected: {len(existing_fieldnames)} → {len(merged_fieldnames)} fields"
                            )
                            logging_service.log_info(
                                f"[CSV] Added {len(set(merged_fieldnames) - set(existing_fieldnames))} new columns: "
                                f"{sorted(set(merged_fieldnames) - set(existing_fieldnames))}"
                            )

                            # Read existing data (might be large)
                            data_rows = []
                            try:
                                with open(csv_file, newline="") as f:
                                    reader = csv.DictReader(f)
                                    data_rows = list(reader)

                                # Rewrite with merged headers
                                with open(csv_file, "w", newline="") as f:
                                    writer = csv.DictWriter(f, fieldnames=merged_fieldnames)
                                    writer.writeheader()
                                    writer.writerows(data_rows)

                                logging_service.log_info(
                                    f"[CSV] Migrated {len(data_rows)} rows with new schema"
                                )
                            except Exception as e:
                                logging_service.log_error(f"[CSV] Failed to migrate schema: {e}")

                        csv_fieldnames = merged_fieldnames

                except Exception as e:
                    logging_service.log_warning(f"Failed to merge existing CSV fieldnames: {e}")
        except Exception as e:
            logging_service.log_warning(f"Failed to initialize training_metrics.csv: {e}")
    ctx.consecutive_nonfinite_monitor = consecutive_nonfinite_monitor
    ctx.csv_discarded_keys_warned = csv_discarded_keys_warned
    ctx.csv_empty_lr_warned = csv_empty_lr_warned
    ctx.csv_fieldnames = csv_fieldnames
    ctx.csv_file = csv_file
