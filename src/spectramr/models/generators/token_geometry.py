"""Token geometry of the token transformers: stem, tail, grid (dit, uvit, diffit) and positions.

Three opt-in departures from the published patch embedding, each defaulting to the
build every existing arm uses, so a default build keeps its state-dict keys and
gains no buffer:

* ``token_stem: overlap`` -- a circular conv whose kernel reaches ``p // 2`` bins into
  each neighbouring tile, so a token sees across its tile edge. The padding wraps rather
  than zero-filling the outermost tokens. On the even grid that wrap is the DFT's own
  N-periodicity; on the odd grid it is 255-periodic, joining bin +127 to bin -127 across
  the dropped Nyquist bin.
* ``token_tail: circular3x3`` -- a residual ``x + conv(x)`` after the un-patchify, the
  conv circular 3x3, bias-free and zero-initialised, to smooth the per-tile response a
  shared head stamps on every tile (``infrastructure/physics/patch_periodicity.py``).
  Residual so weight decay pulls the tail toward the identity, not the output toward zero.
* ``token_grid: odd_dc_centred`` -- k-space only. ``fft2c`` puts DC at ``N // 2``; an
  even patch tiles from index 0, so DC sits on a tile corner and a bin and its
  ``-k`` partner fall in tiles that are not mirror images. Dropping the unpaired
  Nyquist row and column (index 0) leaves ``N - 1`` bins, DC at ``(N - 2) / 2``; an
  odd patch dividing ``N - 1`` then centres DC in its tile and the tiling is closed
  under ``k -> -k``. The crop runs after ``CrossDomainLift``, so every FFT still sees
  ``N``; the head re-inserts the Nyquist row and column as zeros.
* ``token_positions: physical | learned_physical`` -- k-space only, and also read by the
  line backbones (kspace_ar, kspace_masked): a code of each token's signed frequency and
  its distance to the measured lines (:mod:`physical_positions`), alone or added to the
  learned table.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any, Literal, get_args

import torch
import torch.nn as nn

from spectramr.domain.exceptions import ConfigurationError

if TYPE_CHECKING:
    from spectramr.models.generators.backbone_builders import BackboneBuildContext

StemKind = Literal["patch", "overlap"]
TailKind = Literal["none", "circular3x3"]
GridKind = Literal["even", "odd_dc_centred"]
PosKind = Literal["learned", "physical", "learned_physical"]

#: ``model_kwargs`` key -> the values it accepts; the first is the default.
TOKEN_GEOMETRY_KNOBS: dict[str, tuple[str, ...]] = {
    "token_stem": get_args(StemKind),
    "token_tail": get_args(TailKind),
    "token_grid": get_args(GridKind),
    "token_positions": get_args(PosKind),
}
#: Every ``backbone_type`` spelling whose builder reads the patch knobs above.
TOKEN_GEOMETRY_BACKBONES = frozenset({"dit", "uvit", "diffit"})
#: The line backbones read ``token_positions`` only.
LINE_POSITION_BACKBONES = frozenset({"kspace_ar", "kspace_masked"})
#: ``token_positions`` -> (build the learned table, build the physical code).
POSITION_PARTS: dict[str, tuple[bool, bool]] = {
    "learned": (True, False),
    "physical": (False, True),
    "learned_physical": (True, True),
}
#: ``model_kwargs`` key -> the backbones that read it, and how a defect names them.
_KNOB_READERS: dict[str, tuple[frozenset[str], str]] = {
    "token_stem": (TOKEN_GEOMETRY_BACKBONES, "dit/uvit/diffit"),
    "token_tail": (TOKEN_GEOMETRY_BACKBONES, "dit/uvit/diffit"),
    "token_grid": (TOKEN_GEOMETRY_BACKBONES, "dit/uvit/diffit"),
    "token_positions": (
        TOKEN_GEOMETRY_BACKBONES | LINE_POSITION_BACKBONES,
        "dit/uvit/diffit/kspace_ar/kspace_masked",
    ),
}
#: The builders' ``patch_size`` default for these three backbones.
DEFAULT_PATCH_SIZE = 8
#: The bridge's field-size default when the arm declares none.
DEFAULT_SIDE = 256
TOKEN_GEOMETRY_KEY = "token_geometry"


@dataclass(frozen=True)
class TokenGeometry:
    """How a patch transformer tiles its field into tokens and writes it back."""

    stem: StemKind = "patch"
    tail: TailKind = "none"
    grid: GridKind = "even"
    positions: PosKind = "learned"

    def __post_init__(self) -> None:
        for (knob, legal), value in zip(TOKEN_GEOMETRY_KNOBS.items(), self._values(), strict=True):
            if value not in legal:
                raise ValueError(f"{knob}={value!r}; expected one of {legal}.")

    def _values(self) -> tuple[str, str, str, str]:
        return (self.stem, self.tail, self.grid, self.positions)

    def is_default(self) -> bool:
        return self == TokenGeometry()

    @property
    def odd(self) -> bool:
        """True on the DC-centred odd grid, which drops the Nyquist row and column."""
        return self.grid == "odd_dc_centred"

    def code(self) -> list[int]:
        """Index of each choice in its knob's legal values: the stamped buffer's content."""
        return [
            legal.index(v)
            for legal, v in zip(TOKEN_GEOMETRY_KNOBS.values(), self._values(), strict=True)
        ]


def _field(side: int | tuple[int, ...] | list[int] | None) -> tuple[int, int]:
    if side is None:
        return DEFAULT_SIDE, DEFAULT_SIDE
    if isinstance(side, (tuple, list)):
        return int(side[0]), int(side[-1])
    return int(side), int(side)


def _value_defects(
    feature_domain: str, patch_size: int | None, side: Any, kw: Mapping[str, Any]
) -> list[str]:
    """The knob values' own rules, for a backbone that reads them."""
    defects = [
        f"model_kwargs.{knob}={kw[knob]!r}; expected one of {legal}."
        for knob, legal in TOKEN_GEOMETRY_KNOBS.items()
        if kw.get(knob) is not None and kw[knob] not in legal
    ]
    if defects:
        return defects
    p = DEFAULT_PATCH_SIZE if patch_size is None else int(patch_size)
    if kw.get("token_stem") == "overlap" and p < 2:
        defects.append(f"token_stem: overlap needs patch_size >= 2 to overlap; got {p}.")
    if kw.get("token_positions", "learned") != "learned" and feature_domain != "kspace":
        defects.append(
            f"token_positions: {kw['token_positions']} codes each token's k-space frequency, so "
            "it needs force_pure_kspace: true; an image-domain token has no frequency."
        )
    if kw.get("token_grid") == "odd_dc_centred":
        if feature_domain != "kspace":
            defects.append(
                "token_grid: odd_dc_centred centres the k-space DC bin in a token, so it needs "
                "force_pure_kspace: true; an image-domain field has no DC bin to centre."
            )
        h, w = _field(side)
        if p % 2 == 0:
            defects.append(f"token_grid: odd_dc_centred needs an odd patch_size; got {p}.")
        elif (h - 1) % p or (w - 1) % p:
            defects.append(
                f"token_grid: odd_dc_centred tiles the {h - 1}x{w - 1} field left after "
                f"dropping the Nyquist row and column; patch_size={p} does not divide it."
            )
    return defects


def token_geometry_defects(
    backbone_type: str,
    feature_domain: str,
    patch_size: int | None,
    side: int | tuple[int, int] | None,
    kw: Mapping[str, Any],
) -> list[str]:
    """Every reason the ``token_*`` knobs in ``kw`` cannot build, as messages; [] when absent."""
    declared = sorted(k for k in TOKEN_GEOMETRY_KNOBS if kw.get(k) is not None)
    if not declared:
        return []
    unread: dict[str, list[str]] = {}
    for knob in declared:
        readers, named = _KNOB_READERS[knob]
        if backbone_type not in readers:
            unread.setdefault(named, []).append(knob)
    if unread:
        return [
            f"{knobs} are read only by backbone_type: {named} (got {backbone_type!r}). Remove them."
            for named, knobs in unread.items()
        ]
    defects = _line_mask_defects(kw)
    if backbone_type in LINE_POSITION_BACKBONES:
        positions = {"token_positions": kw["token_positions"]}
        return [*_value_defects(feature_domain, None, side, positions), *defects]
    return [*_value_defects(feature_domain, patch_size, side, kw), *defects]


def _line_mask_defects(kw: Mapping[str, Any]) -> list[str]:
    """A physical code's distance features read measured LINES; a 2-D point mask zeroes them."""
    kind = kw.get("token_positions")
    if kind not in POSITION_PARTS or not POSITION_PARTS[kind][1]:
        return []
    from spectramr.infrastructure.physics.sampling import family_reads_line_axis
    from spectramr.models.diffusion.kspace_process import resolve_undersampling_kwargs

    try:
        resolved = resolve_undersampling_kwargs(
            kw.get("acceleration_config"), kw, phase_encode_axis=kw.get("phase_encode_axis")
        )
        family = str(resolved["mask_type"])
        is_line = family_reads_line_axis(family)
    except (KeyError, ValueError) as exc:
        return [f"token_positions: {kind} cannot resolve the acquisition mask: {exc}"]
    if is_line and resolved.get("mask_direction") is not None:
        return []
    return [
        f"token_positions: {kind} codes each token's distance to the nearest measured line, "
        f"which only a 1-D Cartesian line mask has; acceleration_type={family!r} with "
        f"mask_direction={resolved.get('mask_direction')!r} measures points, so every row and "
        "column reads as measured and the feature is 0. Use a line family with "
        "undersampling.mask_direction, or token_positions: learned."
    ]


def token_geometry_from_params(
    ctx: BackboneBuildContext, patch_size: int | None, knobs: Mapping[str, Any]
) -> TokenGeometry:
    """The geometry a dit/uvit/diffit node declares (``None`` is the default), or raise on a defect."""
    declared = {k: v for k, v in knobs.items() if v is not None}
    defects = _value_defects(
        ctx.feature_domain,
        DEFAULT_PATCH_SIZE if patch_size is None else patch_size,
        ctx.img_size,
        declared,
    )
    if defects:
        raise ValueError(defects[0])
    return TokenGeometry(*(declared.get(k, legal[0]) for k, legal in TOKEN_GEOMETRY_KNOBS.items()))


def token_positions_from_params(ctx: BackboneBuildContext, positions: str | None) -> PosKind:
    """The ``token_positions`` a line-backbone node declares, or raise on a defect."""
    kind = "learned" if positions is None else positions
    defects = _value_defects(ctx.feature_domain, None, ctx.img_size, {"token_positions": kind})
    if defects:
        raise ValueError(defects[0])
    return kind


def stamp_token_geometry(module: nn.Module, geometry: TokenGeometry) -> None:
    """Register the geometry buffer and its load guard; a default geometry adds nothing."""
    if geometry.is_default():
        return
    module.register_buffer(TOKEN_GEOMETRY_KEY, torch.tensor(geometry.code(), dtype=torch.long))
    module.register_load_state_dict_pre_hook(_refuse_other_geometry)


def _refuse_other_geometry(module: nn.Module, state_dict: dict, prefix: str, *args: Any) -> None:
    built = getattr(module, TOKEN_GEOMETRY_KEY)
    found = state_dict.get(prefix + TOKEN_GEOMETRY_KEY)
    if found is None or found.tolist() != built.tolist():
        raise ConfigurationError(
            f"{type(module).__name__} checkpoint has token geometry "
            f"{'default' if found is None else found.tolist()}, this build "
            f"{built.tolist()} ({list(TOKEN_GEOMETRY_KNOBS)}). The weights tile the field "
            "differently; build the arm with the geometry it was trained with."
        )


def token_geometry_record(geometry: TokenGeometry, patch_size: int) -> dict[str, Any]:
    """The provenance record a stem reports under ``model_token_geometry``."""
    return {**asdict(geometry), "patch_size": int(patch_size)}
