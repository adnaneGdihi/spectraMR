"""Split-conformal OOD gate with Mondrian field-strength groups (SPEC-LIFECYCLE-001 U2, U4).

The gate never computes a quantile: it counts ``s_i >= s_new`` through ``conformal_p_value``, so
``conformal.py`` stays the one owner of the conformal math. Scores are produced by the caller
(the shared ``dc_residual_sums`` kernel on the predict route); the gate only compares them.
"""

import hashlib
import math
from collections.abc import Mapping, Sequence

import torch
from torch import Tensor

from spectramr.config.schemas.ood_gate import GateDecision, OODGroupingConfig
from spectramr.domain.exceptions import ConfigurationError
from spectramr.infrastructure.calibration.conformal import conformal_p_value

JSONValue = str | int | float | bool | None | list | dict

MARGINAL = "__marginal__"
SCORES_PREFIX = "scores/"
_DEGENERATE_EPS = 1e-6


def _bin_index(grouping: OODGroupingConfig, field_strengths: Tensor) -> tuple[list[str], Tensor]:
    """Bin names by ascending lower edge and, per value, its bin position (-1 in no bin)."""
    items = sorted(grouping.bins.items(), key=lambda kv: kv[1])
    lo = torch.tensor([b[0] for _, b in items], dtype=torch.float64, device=field_strengths.device)
    hi = torch.tensor([b[1] for _, b in items], dtype=torch.float64, device=field_strengths.device)
    fs = field_strengths.to(torch.float64).reshape(-1)
    idx = torch.searchsorted(lo, fs, right=True) - 1
    inside = (idx >= 0) & (fs < hi[idx.clamp(min=0)])
    return [name for name, _ in items], torch.where(inside, idx, torch.full_like(idx, -1))


def label_groups(grouping: OODGroupingConfig, field_strengths: Sequence[float]) -> list[str]:
    """Bin name per calibration volume; a value in no bin raises at fit (U4).

    Host-side once per fit.
    """
    names, idx = _bin_index(grouping, torch.as_tensor(list(field_strengths), dtype=torch.float64))
    outside = idx < 0
    if bool(outside.any()):
        bad = [float(v) for v in torch.as_tensor(list(field_strengths))[outside].tolist()]
        raise ValueError(
            f"field strength(s) {bad} T fall in no declared bin {sorted(grouping.bins)}; "
            "bins are half-open [lo, hi)."
        )
    return [names[i] for i in idx.tolist()]


def _table_sha256(tables: Mapping[str, Tensor]) -> str:
    digest = hashlib.sha256()
    for name in sorted(tables):
        digest.update(tables[name].detach().cpu().to(torch.float64).contiguous().numpy().tobytes())
    return digest.hexdigest()


class ConformalOODGate:
    """Per-group sorted calibration scores plus the declared grouping and ``alpha``."""

    def __init__(self, alpha: float, grouping: OODGroupingConfig | None) -> None:
        if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not 0.0 < alpha < 1.0:
            raise ValueError(f"alpha must lie in (0, 1); got {alpha!r}.")
        self.alpha = float(alpha)
        self.grouping = grouping
        self._tables: dict[str, Tensor] = {}
        self._pooled: dict[str, bool] = {}
        self._own_n: dict[str, int] = {}
        self._n_total = 0

    @property
    def size_floor(self) -> int:
        """Smallest set that can ever reject: ``max(min_group_size, ceil(1/alpha) - 1)``."""
        declared = self.grouping.min_group_size if self.grouping else None
        return max(declared or 0, math.ceil(1.0 / self.alpha) - 1)

    def fit(self, scores: Tensor, groups: Sequence[str] | None) -> "ConformalOODGate":
        """Sort one score vector per group (host-side once per run).

        Raises when a group has fewer than ``size_floor`` scores unless ``small_group='pool'``
        (stamped ``pooled``), and when more than half the scores are below 1e-6 (the
        hard-data-consistency case; use ``null_energy``).
        """
        if scores.ndim != 1:
            raise ValueError(
                f"scores must be 1-D, one per calibration volume; got {tuple(scores.shape)}."
            )
        s = scores.detach().to(torch.float64)
        if not bool(torch.isfinite(s).all()):
            raise ValueError("calibration scores contain NaN or inf.")
        if float((s < _DEGENERATE_EPS).to(torch.float64).mean()) > 0.5:
            raise ValueError(
                "more than half the calibration scores are below 1e-6: the residual score is "
                "degenerate under hard data consistency; use the null_energy score instead."
            )
        marginal = s.sort().values
        floor = self.size_floor
        if self.grouping is None:
            if groups is not None:
                raise ValueError("groups were given but no grouping is declared.")
            self._check_size(MARGINAL, marginal.numel(), floor)
            self._set(marginal, {}, {})
            return self
        if groups is None or len(groups) != s.numel():
            raise ValueError("a grouping is declared: pass one group name per calibration score.")
        unknown = sorted(set(groups) - set(self.grouping.bins))
        if unknown:
            raise ValueError(
                f"groups {unknown} are not declared bins {sorted(self.grouping.bins)}."
            )
        order = {name: i for i, name in enumerate(sorted(self.grouping.bins))}
        index = torch.tensor([order[g] for g in groups], device=s.device)
        tables: dict[str, Tensor] = {}
        own_n: dict[str, int] = {}
        pooled: dict[str, bool] = {}
        for name, i in order.items():
            members = s[index == i].sort().values
            own_n[name] = members.numel()
            pooled[name] = members.numel() < floor
            if pooled[name]:
                if self.grouping.small_group == "raise":
                    self._check_size(name, members.numel(), floor)
                self._check_size(MARGINAL, marginal.numel(), floor)
            else:
                tables[name] = members
        self._set(marginal, tables, pooled, own_n)
        return self

    @staticmethod
    def _check_size(name: str, n: int, floor: int) -> None:
        if n < floor:
            raise ValueError(
                f"group {name!r} has {n} calibration scores; at least {floor} are needed for the "
                "gate to be able to reject (set groups.small_group: pool to score it against the "
                "marginal set)."
            )

    def _set(
        self,
        marginal: Tensor,
        tables: dict[str, Tensor],
        pooled: dict[str, bool],
        own_n: dict[str, int] | None = None,
    ) -> None:
        self._n_total = marginal.numel()
        self._tables = dict(tables)
        if self.grouping is None or any(pooled.values()):
            self._tables[MARGINAL] = marginal
        self._pooled = pooled
        self._own_n = own_n or {}

    def _table(self, name: str) -> Tensor:
        return self._tables[MARGINAL] if self._pooled.get(name, False) else self._tables[name]

    def p_values(
        self, scores: Tensor, field_strengths: Tensor | None
    ) -> tuple[list[str], Tensor, Tensor]:
        """``(group names, p [N], bin position [N])``; one ``searchsorted`` per group, no host sync.

        ``p`` is NaN where the field strength falls in no fitted bin (``bin position`` -1).
        """
        if not self._tables:
            raise ValueError("the gate is not fitted.")
        scores = scores.reshape(-1)
        if self.grouping is None:
            return (
                [],
                conformal_p_value(self._tables[MARGINAL], scores),
                torch.zeros_like(scores, dtype=torch.long),
            )
        if field_strengths is None:
            raise ValueError("a grouping is declared: decisions need the volume's field strength.")
        names, position = _bin_index(self.grouping, field_strengths.to(scores.device))
        p = torch.full(scores.shape, float("nan"), dtype=torch.float64, device=scores.device)
        for k, name in enumerate(names):
            p = torch.where(position == k, conformal_p_value(self._table(name), scores), p)
        return names, p, position

    def decide_batch(
        self, case_ids: Sequence[str], scores: Tensor, field_strengths: Tensor | None
    ) -> list[GateDecision]:
        """One decision per volume; ``p <= alpha`` rejects. One host transfer for the whole batch."""
        names, p, position = self.p_values(scores, field_strengths)
        s_host, p_host, pos_host = scores.reshape(-1).tolist(), p.tolist(), position.tolist()
        out = []
        for case_id, s, pv, pos in zip(case_ids, s_host, p_host, pos_host, strict=True):
            if pos < 0 and self.grouping is not None:
                if self.grouping.unseen_group == "raise":
                    raise ValueError(
                        f"{case_id}: field strength is in no fitted bin (unseen group)."
                    )
                out.append(
                    GateDecision(case_id, s, None, 0.0, self.alpha, 0, "unseen_group", "flagged")
                )
                continue
            name = names[pos] if names else None
            reject = pv <= self.alpha
            verdict = "reject" if reject else "accept"
            n_group = self._table(name or MARGINAL).numel()
            action = "flagged" if reject else "model"
            out.append(GateDecision(case_id, s, name, pv, self.alpha, n_group, verdict, action))
        return out

    def decide(self, case_id: str, score: float, field_strength: float | None) -> GateDecision:
        """``p <= alpha`` rejects; a value in no fitted bin follows ``unseen_group``, never the pooled set."""
        fs = None if field_strength is None else torch.tensor([field_strength], dtype=torch.float64)
        return self.decide_batch([case_id], torch.tensor([score], dtype=torch.float64), fs)[0]

    def ops_tensors(self) -> dict[str, Tensor]:
        """Sorted float64 score vectors keyed ``scores/<group>`` for ``ops['fit_ood_gate']``."""
        return {
            SCORES_PREFIX + k: v.detach().cpu().to(torch.float64) for k, v in self._tables.items()
        }

    def to_manifest(self) -> dict[str, JSONValue]:
        """Scalars and hashes for ``meta['manifest']['calibration']``, with ``tie_rule: 'ge'``."""
        if not self._tables:
            raise ValueError("the gate is not fitted.")
        return {
            "alpha": self.alpha,
            "n": self._n_total,
            "tie_rule": "ge",
            "grouping": self.grouping.model_dump(mode="json") if self.grouping else None,
            "groups": {
                g: {"n": self._own_n[g], "pooled": self._pooled[g]} for g in sorted(self._pooled)
            },
            "table_sha256": _table_sha256(self.ops_tensors()),
        }

    @classmethod
    def from_manifest(
        cls, section: Mapping[str, JSONValue], ops_tensors: Mapping[str, Tensor]
    ) -> "ConformalOODGate":
        """Rebuild from the manifest section and ``ops['fit_ood_gate']``; a ``table_sha256`` mismatch raises."""
        if section.get("tie_rule") != "ge":
            raise ConfigurationError(
                f"calibration tie_rule {section.get('tie_rule')!r} is not 'ge'."
            )
        raw = section["grouping"]
        grouping = OODGroupingConfig(**raw) if raw else None  # type: ignore[arg-type]
        gate = cls(float(section["alpha"]), grouping)  # type: ignore[arg-type]
        groups: Mapping[str, Mapping[str, JSONValue]] = section["groups"]  # type: ignore[assignment]
        if grouping is not None and set(groups) != set(grouping.bins):
            raise ConfigurationError(
                f"calibration groups {sorted(groups)} differ from the declared bins."
            )
        pooled = {g: bool(v["pooled"]) for g, v in groups.items()}
        needed = [g for g in groups if not pooled[g]]
        if grouping is None or any(pooled.values()):
            needed.append(MARGINAL)
        tables: dict[str, Tensor] = {}
        for name in needed:
            if SCORES_PREFIX + name not in ops_tensors:
                raise ConfigurationError(
                    f"ops['fit_ood_gate'] has no {SCORES_PREFIX + name!r} table."
                )
            tables[name] = (
                ops_tensors[SCORES_PREFIX + name].detach().cpu().to(torch.float64).reshape(-1)
            )
        if (
            _table_sha256({SCORES_PREFIX + k: v for k, v in tables.items()})
            != section["table_sha256"]
        ):
            raise ConfigurationError(
                "calibration table_sha256 differs from the stored score tables: the gate was edited "
                "after it was fitted; refit it."
            )
        for name, t in tables.items():
            if t.numel() > 1 and not bool((t[1:] >= t[:-1]).all()):
                raise ConfigurationError(f"calibration table {name!r} is not sorted ascending.")
        gate._tables, gate._pooled = tables, pooled
        gate._own_n = {g: int(v["n"]) for g, v in groups.items()}  # type: ignore[arg-type]
        gate._n_total = int(section["n"])  # type: ignore[arg-type]
        return gate
