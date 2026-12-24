"""Conformal Calibration Strategy (PR-3 / H1 + ULF-PR-20..24).

This strategy does NOT train a model. It runs the relevant
calibration/certification primitive (``ConformalCalibrator``,
``CalibratedHallucinationDetector``, ``PathologyRecallCertificate``,
``PACBayesCertificate``, ``DiceRiskCertificate``) on the held-out
calibration split, and writes the resulting JSON artefact to
``certification.<name>.output_artefact``.

The model to certify is the generator wired onto ``self.env``, and it MUST be a
trained network: certifying a randomly-initialised model is scientifically
meaningless (pitfall #20). ``dice_risk`` and ``pac_bayes`` load
``certification.<name>.checkpoint_path``; ``conformal`` and ``chd`` reload
``model.checkpoint_path`` exactly, because the build-time warm start uses the
``overlap`` policy and would leave unmatched layers at random init. All RAISE when
the path is unset or absent.

The strategy is dispatched by the ``training.strategy_class`` field
(directly importable path) rather than by ``training_mode``; it
therefore plays nicely with the existing factory.

When multiple ``certification.*`` blocks have ``enabled=True``, every
matching certificate is computed in one pass.
"""

from __future__ import annotations

import json
import logging
from dataclasses import replace
from pathlib import Path
from typing import Any, ClassVar

from spectramr.config.schemas.enums import LifecycleStage
from spectramr.infrastructure.calibration import cohort
from spectramr.infrastructure.checkpointing.restore import weights
from spectramr.infrastructure.training.step_io import accepts_step_io

from .reconstruction import ReconstructionTrainingStrategy
from .rng_streams import run_plan

logger = logging.getLogger(__name__)

# Names the strategy's callers and tests import; the owner is ``calibration.cohort``.
_batch_size = cohort.batch_size
_batch_to_device = cohort.batch_to_device
_calibration_input_target = cohort.calibration_input_target
_cap_images = cohort.cap_images
_count_images = cohort.count_images


def _lesion_recall_inputs(model: Any, batches: list[Any], classes: list[str]) -> dict:
    """Per-class ``(empirical_recall, n_positives)``. No lesion detector exists (#3041)."""
    raise NotImplementedError(
        "pathology_recall needs a lesion detector that turns reconstructions into "
        f"empirical_recall for {classes}; none is implemented, so the certificate is not "
        "computable (#3041)."
    )


class ConformalCalibrationStrategy(ReconstructionTrainingStrategy):
    """Calibration-only strategy. Does not perform gradient updates.

    Subclassing ``ReconstructionTrainingStrategy`` lets us reuse the loss
    plumbing, FFT transformer, and DC layer without re-implementing
    them, even though we never call ``optimizer.step()``.
    """

    capabilities = replace(
        ReconstructionTrainingStrategy.capabilities,
        paradigm="calibration",
        workflows=None,
        lifecycle_stage=LifecycleStage.CALIBRATE,
        required_witnesses=("calibration_split_disjoint",),
    )
    trains_nothing: ClassVar[bool] = True
    prepares_model_input: ClassVar[bool] = False
    validation_feeds_loaded_input: ClassVar[bool] = True  # super().validation_step scores it

    #: Canonical opt-in certificate keys, in evaluation order. Single source of
    #: truth for both ``__init__`` and ``_collect_enabled_certs`` so a test can
    #: drive the SAME collection logic the strategy uses (no copied loop).
    _CERT_KEYS: tuple[str, ...] = (
        "conformal",
        "chd",
        "pathology_recall",
        "pac_bayes",
        "dice_risk",
        "badge",
    )

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        # All certificates are opt-in — collect those flagged enabled.
        cert = getattr(self.config, "certification", None)
        self._enabled_certs: list[str] = self._collect_enabled_certs(cert)
        logger.info(
            "ConformalCalibrationStrategy initialised. Enabled certificates: %s",
            self._enabled_certs or "<none — strategy is a no-op>",
        )

    def validation_step(
        self,
        input_batch: Any,
        target_batch: Any,
        field_strength: Any = None,
        field_strength_target: Any = None,
        contrast_id: Any = None,
        **kwargs: Any,
    ) -> Any:
        """Fold the per-sample source/target fields + contrast into ``batch_context``.

        The pipeline's gated validation seam forwards a batch key ONLY when its name
        literally appears in this signature (``_VALIDATION_FORWARD_FIELDS`` in
        ``pipelines/train.py``). Without this override the seam dropped both keys, so
        ``_prepare_generator_inputs`` resolved ``field_strength = None`` and called the
        renderer bare — and ``AnatomyFieldRenderer.forward`` takes ``field_strength`` as
        a REQUIRED keyword-only argument. Every validation batch raised TypeError, the
        loop hit "Validation produced zero successful batches", and the run died before
        ``_maybe_run_calibration`` ever ran: the b17 Dice-risk RCPS certificate, which is
        this arm's entire deliverable, was never written. Mirrors the override its
        CrossFieldTranslationStrategy sibling already carries.
        """
        bc = kwargs.pop("batch_context", None) or {}
        if field_strength is not None:
            bc["field_strength"] = field_strength
        if field_strength_target is not None:
            bc["field_strength_target"] = field_strength_target
        if contrast_id is not None:
            bc["contrast_id"] = contrast_id
        return super().validation_step(input_batch, target_batch, batch_context=bc, **kwargs)

    @classmethod
    def _collect_enabled_certs(cls, cert: Any) -> list[str]:
        """Return the enabled certificate keys from a ``certification`` config.

        Extracted so the unit test exercises the real collection logic instead
        of a hand-copied duplicate (the copied-loop test could not detect a
        certificate being dropped from ``_CERT_KEYS``)."""
        if cert is None:
            return []
        return [
            letter
            for letter in cls._CERT_KEYS
            if getattr(cert, letter, None) is not None
            and getattr(getattr(cert, letter), "enabled", False)
        ]

    # Override training step — calibration takes no gradient steps.
    @accepts_step_io
    def train_step(
        self, batch: Any, epoch: int = 0, step: int = 0, **kwargs: Any
    ) -> list:  # pragma: no cover - exercised in integration tests
        """No-op train step (no optimizer steps); certificates run in
        ``run_calibration``. Returns an EMPTY step-config list — the old dict
        return hit KeyError('optimizer') in Trainer.execute_step."""
        return []

    def _chained_calibration_batch(self, batch: Any) -> Any:
        """The batch as validation hands it to the model: the declared adapter chains applied.

        ``train_step`` is a no-op here, so the certificates are the only other forward;
        without the chains they score the model on an input validation never showed it.
        """
        chains = getattr(self, "adapter_chains", None) or {}
        if not (chains.get("pre_model") or chains.get("pre_loss_target")):
            return batch
        model_input, target = self._validation_chained_pair(*_calibration_input_target(batch))
        if isinstance(batch, dict):
            return {**batch, "input": model_input, "target": target}
        return type(batch)([model_input, target, *batch[2:]])

    def run_calibration(self, dataloader: Any) -> dict[str, dict[str, Any]]:
        """Iterate the calibration loader once and emit the requested certificates.

        Returns a dict mapping certificate-letter to the report dict.
        Side-effect: writes each report to its declared ``output_artefact``.
        """
        cert_cfg = getattr(self.config, "certification", None)
        if cert_cfg is None:
            return {}

        # Lazy-import primitives so the strategy class is still importable when
        # downstream models / packages are missing.
        from spectramr.infrastructure.calibration import PathologyRecallCertificate
        from spectramr.infrastructure.calibration.chd_payload import chd_payload
        from spectramr.infrastructure.calibration.dice_risk_payload import dice_risk_payload
        from spectramr.infrastructure.calibration.r1_conformal_payload import r1_conformal_payload
        from spectramr.infrastructure.reporting.validation_badge import (
            ValidationBadge,
            require_producible_gates,
        )

        reports: dict[str, dict[str, Any]] = {}
        model = getattr(self.env, "generator", None)
        if model is None:
            logger.warning("No generator on context — cannot run calibration.")
            return reports
        certified_ckpt: str | None = None
        if {"conformal", "chd"} & set(self._enabled_certs):
            certified_ckpt = self._load_model_under_certification(model)

        # Materialise the cohort once: every certificate re-iterates it. Calibration
        # and test are split by subject (no subject on both sides) on the plan's split root.
        batches: list[Any] = [self._chained_calibration_batch(batch) for batch in dataloader]
        calib_all: list[Any] = []
        test_all: list[Any] = []
        split_info: dict[str, Any] = {}
        if {"conformal", "chd"} & set(self._enabled_certs):
            calib_all, test_all, split_info = self._subject_split(batches, self._split_seed())

        # Conformal / R1 — score function from the calibration-score registry.
        if "conformal" in self._enabled_certs:
            cc = cert_cfg.conformal
            payload = r1_conformal_payload(
                model,
                calib_all,
                test_all,
                split_info,
                score_fn=cc.score_fn,
                alpha=cc.alpha,
                foreground_threshold=cc.foreground_threshold,
                n_calibration=cc.n_calibration,
                marker_basis_path=getattr(cc, "marker_basis_path", None),
                device=self.device,
                checkpoint_path=certified_ckpt,
                maps_dir=Path(cc.output_artefact).parent / "report_artifacts" if cc.maps else None,
            )
            reports["r1_cdfc"] = payload
            self._write_artefact(cc.output_artefact, payload)

        # CHD / R2 — threshold fit on calibration pixels (taken as non-hallucinated, H=0),
        # FPR measured on the disjoint test half.
        if "chd" in self._enabled_certs:
            ch = cert_cfg.chd
            payload = chd_payload(
                model,
                calib_all,
                test_all,
                split_info,
                beta=ch.beta,
                delta=ch.delta,
                n_calibration=ch.n_calibration,
                foreground_threshold=ch.foreground_threshold,
                device=self.device,
                checkpoint_path=certified_ckpt,
            )
            reports["r2_chd"] = payload
            self._write_artefact(ch.output_artefact, payload)

        # Pathology recall / R4 — per class, Hoeffding lower bound on lesion recall.
        # The lesion detector that yields empirical_recall does not exist; the config
        # schema rejects enabled=true, and the input helper refuses if reached anyway.
        if "pathology_recall" in self._enabled_certs:
            prc = cert_cfg.pathology_recall
            recalls = _lesion_recall_inputs(model, batches, prc.classes)
            per_class: dict[str, dict[str, Any]] = {}
            for cls in prc.classes:
                empirical_recall, n_positives = recalls[cls]
                cert = PathologyRecallCertificate(
                    pathology_class=cls, target_recall=prc.target_recall, delta=prc.delta
                )
                per_class[cls] = cert.certify(empirical_recall, n_positives).to_dict()
            payload = {
                "classes": per_class,
                "is_certified": all(r["is_certified"] for r in per_class.values()),
            }
            reports["r4_prc"] = payload
            self._write_artefact(prc.output_artefact, payload)

        # PAC-Bayes / R5 — McAllester bound with Gaussian Q around the certified checkpoint
        # and Gaussian P around the prior checkpoint.
        if "pac_bayes" in self._enabled_certs:
            pac = cert_cfg.pac_bayes
            payload = self._pac_bayes_payload(pac, model, batches)
            reports["r5_pac_bayes"] = payload
            self._write_artefact(pac.output_artefact, payload)

        # Dice-risk RCPS / B-1.7 — segment pred+target over the calibration cohort,
        # certify a Hoeffding upper bound on the expected Dice-risk (1 - Dice).
        if "dice_risk" in self._enabled_certs:
            dr = cert_cfg.dice_risk
            # ANTI-#20: a Dice-risk certificate over an untrained model is
            # meaningless. Require an explicit checkpoint and load it into the
            # generator before certifying — never silently certify random weights.
            ckpt_path = getattr(dr, "checkpoint_path", None)
            if not ckpt_path:
                raise ValueError(
                    "certification.dice_risk.checkpoint_path is required: certifying "
                    "the Dice-risk of an uninitialised/untrained synthesiser is "
                    "scientifically meaningless (pitfall #20). Point it at the trained "
                    "synthesis arm's <output_dir>/checkpoints/best.<format>."
                )
            self._load_generator_checkpoint(model, ckpt_path)
            payload = dice_risk_payload(
                model,
                batches,
                alpha=dr.alpha,
                delta=dr.delta,
                segmenter_backend=dr.segmenter_backend,
                n_classes=dr.n_classes,
                independence_unit=str(getattr(dr, "independence_unit", "subject")),
                device=self.device,
                checkpoint_path=str(ckpt_path),
            )
            reports["r6_dice_risk"] = payload
            self._write_artefact(dr.output_artefact, payload)

        # V.3 — bundles the upstream JSONs into a single ValidationBadge artefact.
        if "badge" in self._enabled_certs:
            require_producible_gates(cert_cfg.badge.gates)
            badge = ValidationBadge.from_certificate_paths(
                cert_cfg.badge.upstream_certificate_artefacts,
                required_gates=cert_cfg.badge.gates,
            )
            reports["v3_badge"] = badge.to_dict()
            self._write_artefact(cert_cfg.badge.output_path, reports["v3_badge"])

        return reports

    def _pac_bayes_payload(self, pac: Any, model: Any, batches: list[Any]) -> dict[str, Any]:
        """Load Q's mean and the prior, then certify (the computation is ``pac_bayes_payload``)."""
        from spectramr.infrastructure.calibration.pac_bayes_payload import pac_bayes_payload
        from spectramr.infrastructure.checkpointing.restore import read_part

        self._load_generator_checkpoint(model, pac.checkpoint_path)
        prior = read_part(Path(pac.prior_checkpoint_path), "generator")
        return pac_bayes_payload(
            model,
            prior,
            batches,
            delta=pac.delta,
            mc_delta=pac.mc_delta,
            tv_tolerance_tau=pac.tv_tolerance_tau,
            loss_bound_M=pac.loss_bound_M,
            kl_estimator=pac.kl_estimator,
            posterior_sigma=pac.posterior_sigma,
            prior_sigma=pac.prior_sigma,
            num_mc_samples=pac.num_mc_samples,
            risk_loss=pac.risk_loss,
            loss_out_of_range=pac.loss_out_of_range,
            independence_unit=pac.independence_unit,
            seed=run_plan().stream_bits("strategy_rng", "pac_bayes_mc", bits=31),
            device=self.device,
            checkpoint_path=str(pac.checkpoint_path),
            prior_checkpoint_path=str(pac.prior_checkpoint_path),
        )

    def _split_seed(self) -> int:
        """Held-out subject split: shared by every rank, on the split root."""
        return run_plan().split_seed("conformal_subject_split", "calibration")

    _subject_split = staticmethod(cohort.subject_split)
    _subject_ids = staticmethod(cohort.subject_ids)
    _unpack_calibration_pair = staticmethod(cohort.unpack_calibration_pair)

    def _load_model_under_certification(self, model: Any) -> str:
        """Load ``model.checkpoint_path`` (the producer arm's weights) strictly into ``model``."""
        path = getattr(self.config.model, "checkpoint_path", None)
        if not path:
            raise ValueError(
                "model.checkpoint_path is required: the conformal and CHD certificates "
                "certify a trained reconstructor, and without its checkpoint they would "
                "certify random weights (pitfall #20). Point it at the producer arm's "
                "<output_dir>/checkpoints/best.<format> (checkpoint.produced_by_arm)."
            )
        if not Path(path).exists():
            produced_by = getattr(self.config.checkpoint, "produced_by_arm", None)
            raise FileNotFoundError(
                f"model.checkpoint_path not found: {path}. Run the producer arm "
                f"(checkpoint.produced_by_arm={produced_by!r}) before calibrating."
            )
        self._load_generator_checkpoint(model, path)
        return str(path)

    @staticmethod
    def _load_generator_checkpoint(model: Any, path: str) -> None:
        """Load a trained generator state-dict into ``model`` in place.

        Reads the generator part of a RunState, strictly. RAISES on a missing file,
        a file with no generator part, a partial state, or a model with no
        ``load_state_dict`` — never silently leaves the model at its random init
        (pitfall #9/#20).
        """
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(
                f"dice_risk checkpoint not found: {path}. Train the synthesis arm "
                "first (its <output_dir>/checkpoints/best.<format>) before certifying."
            )
        if not hasattr(model, "load_state_dict"):
            raise TypeError(
                f"Cannot load a checkpoint into {type(model).__name__}: no "
                "load_state_dict. The generator must be an nn.Module to be certified."
            )
        weights(p, "generator", model, policy="exact")
        logger.info("dice_risk: loaded synthesiser checkpoint %s", path)

    @staticmethod
    def _write_artefact(path: str | None, payload: dict[str, Any]) -> None:
        if not path:
            return
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, indent=2, default=str))
        logger.info("Wrote calibration artefact to %s", out)


class ValidationBadgeStrategy(ConformalCalibrationStrategy):
    """Alias subclass — exists so YAMLs that point at a separate
    ``validation_badge_strategy.ValidationBadgeStrategy`` class still
    resolve. Behaviour is identical to ``ConformalCalibrationStrategy``;
    the badge is rolled in via the same ``run_calibration`` call.
    """

    capabilities = replace(
        ReconstructionTrainingStrategy.capabilities,
        paradigm="validation_badge",
        workflows=None,
        lifecycle_stage=None,
    )
