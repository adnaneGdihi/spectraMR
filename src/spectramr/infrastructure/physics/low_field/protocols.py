"""What is known of each low-field protocol: fitted on paired scans, or read from raw data.

Contrast coefficients multiply the tissue shares and the two 3 T images of a voxel (in units of
white matter), so they are a regression unless ``basis`` says otherwise. The displacement is an empirical
map whose origin is unknown; it did not transfer to a scan of another protocol.
"""

from __future__ import annotations

from dataclasses import dataclass, field

__all__ = [
    "FEATURES", "LOW_FIELD_PROTOCOLS", "TISSUES", "LowFieldContrast", "LowFieldHistogram",
    "LowFieldNoise",
    "LowFieldProtocol", "low_field_protocol",
]  # fmt: skip

#: SynthSeg / FreeSurfer labels of each tissue share.
TISSUES: dict[str, tuple[int, ...]] = {
    "white_matter": (2, 41),
    "cortex": (3, 42),
    "deep_grey": (10, 11, 12, 13, 17, 18, 26, 28, 49, 50, 51, 52, 53, 54, 58, 60),
    "cerebellar_white": (7, 46),
    "cerebellar_cortex": (8, 47),
    "brainstem": (16,),
    "ventricles": (4, 5, 14, 15, 43, 44),
    "csf": (24,),
}
#: Order of the contrast coefficients. ``outside_*`` are the images times the share of no tissue:
#: the scalp, which the tissue fit does not know.
FEATURES = (*TISSUES, "t1w", "t2w", "outside_t1w", "outside_t2w")


@dataclass(frozen=True)
class LowFieldNoise:
    """Noise of one contrast: variance over (brain mean)^2, its law and its correlations."""

    variance: float
    law: str
    row: tuple[float, ...]
    column: tuple[float, ...]
    slice: tuple[float, ...]
    people: int


@dataclass(frozen=True)
class LowFieldHistogram:
    """Mean quantiles of the real scans inside the brain, over the brain mean (``QUANTILES``)."""

    values: tuple[float, ...] = ()
    people: int = 0


@dataclass(frozen=True)
class LowFieldContrast:
    """One contrast: coefficients in the order of ``FEATURES``, in-plane blur, noise, distortion."""

    coefficients: tuple[float, ...]
    blur_mm: float
    noise: LowFieldNoise
    #: ``[20][3]`` RAS mm in the order of ``displacement.EXPONENTS``; empty when not measured.
    displacement: tuple[tuple[float, float, float], ...] = ()
    histogram: LowFieldHistogram = LowFieldHistogram()
    basis: str = "regression on tissue shares and 3 T images"
    #: Effects of the real scanner that no number here describes; stamped on every volume.
    not_measured: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if len(self.coefficients) != len(FEATURES):
            raise ValueError(f"{len(self.coefficients)} coefficients for {len(FEATURES)} features")

    def measured_displacement(self) -> tuple[tuple[float, float, float], ...]:
        """The fitted map; raises when this protocol has none."""
        if not self.displacement:
            raise ValueError(
                "this protocol has no measured displacement: use displacement none, or random "
                "with your own displacement_rms_mm"
            )
        return self.displacement


@dataclass(frozen=True)
class LowFieldProtocol:
    """A scanner protocol: its grid ``(slice, row, column)`` and its contrasts.

    ``people`` were scanned at both fields for the fit; 0: nothing was fitted.
    """

    name: str
    field_t: float
    spacing_mm: tuple[float, float, float]
    shape: tuple[int, int, int]
    people: int
    contrasts: dict[str, LowFieldContrast] = field(default_factory=dict)

    def contrast(self, name: str) -> LowFieldContrast:
        """The fit of one contrast; raises on one that was not fitted."""
        if name not in self.contrasts:
            raise ValueError(f"{self.name} has no {name!r}; fitted: {sorted(self.contrasts)}")
        return self.contrasts[name]


def low_field_protocol(name: str) -> LowFieldProtocol:
    """The protocol called ``name``; raises on an unknown one."""
    if name not in LOW_FIELD_PROTOCOLS:
        raise ValueError(
            f"unknown low-field protocol {name!r}; known: {sorted(LOW_FIELD_PROTOCOLS)}"
        )
    return LOW_FIELD_PROTOCOLS[name]


#: Ten healthy people, mean of their quantiles.
_HISTOGRAMS = {
    "T1w": (
        0.0059, 0.1674, 0.2138, 0.2863, 0.444, 0.6136, 0.724, 0.7992, 0.8536, 0.8981,
        0.9374, 0.9733, 1.0078, 1.0409, 1.0726, 1.1039, 1.1346, 1.1658, 1.1976, 1.2307,
        1.267, 1.3104, 1.3725, 1.4429, 1.4927, 1.5398, 1.9495,
    ),
    "T2w": (
        0.0052, 0.2724, 0.3138, 0.3533, 0.4118, 0.4683, 0.5112, 0.5498, 0.586, 0.622, 0.659,
        0.6979, 0.7399, 0.7856, 0.8374, 0.8962, 0.9684, 1.0569, 1.1723, 1.3261, 1.5415,
        1.8645, 2.4069, 3.0173, 3.4129, 3.7512, 5.2728,
    ),
}  # fmt: skip

#: White and cortical grey matter have mean 1; the images and the scalp are not used.
_COEFFICIENTS_47MT = {
    "T1w": (0.8406, 1.1594, 1.1594, 0.8406, 1.1594, 0.8406, 0.7553, 0.7553, 0.0, 0.0, 0.0, 0.0),
    "T2w": (0.7068, 1.2932, 1.2932, 0.7068, 1.2932, 0.7068, 2.9412, 2.9412, 0.0, 0.0, 0.0, 0.0),
}  # fmt: skip
_EQUATION = "signal equation on the header's TR, TE and TI with literature T1, T2 and PD"
_NOT_MEASURED = ("blur", "displacement", "scalp (left black)", "receive shading")

LOW_FIELD_PROTOCOLS: dict[str, LowFieldProtocol] = {
    # Paired healthy volunteers, axial scans of software rc8.7.0 (1.6 x 1.6 x 5 mm).
    "hyperfine_rc8_axial": LowFieldProtocol(
        name="hyperfine_rc8_axial",
        field_t=0.064,
        spacing_mm=(5.0, 1.6, 1.6),
        shape=(40, 136, 112),
        people=4,
        contrasts={
            "T1w": LowFieldContrast(
                coefficients=(
                    0.6825,
                    0.8128,
                    0.7542,
                    0.5396,
                    0.6349,
                    0.6322,
                    0.3652,
                    0.3904,
                    0.6497,
                    -0.1296,
                    0.7313,
                    0.5614,
                ),
                blur_mm=2.5,
                noise=LowFieldNoise(
                    variance=0.00636,
                    law="constant",
                    row=(1.0, 0.2279, -0.1537, 0.0208, 0.0166, -0.0105, -0.0018),
                    column=(1.0, 0.3184, 0.096, 0.0707, 0.0052, -0.0096, -0.0192),
                    slice=(1.0, 0.1126),
                    people=9,
                ),
                displacement=(
                    (0.084, 0.226, -0.564),
                    (-0.061, -0.402, 1.742),
                    (-0.178, -0.673, 1.238),
                    (0.182, 1.364, 0.088),
                    (-0.306, -1.085, -1.557),
                    (3.941, 0.734, -0.371),
                    (0.822, -1.805, 4.59),
                    (-0.921, 0.053, 1.471),
                    (0.243, 0.159, 5.579),
                    (1.312, 2.861, 2.163),
                    (-0.719, -0.342, 0.282),
                    (0.783, 1.43, -0.582),
                    (-0.776, 2.387, -0.503),
                    (-1.513, 3.793, -4.258),
                    (-2.524, 2.454, -3.186),
                    (4.989, -1.426, 0.044),
                    (0.687, -0.488, 0.053),
                    (0.113, -1.205, -1.48),
                    (-2.05, -4.004, -1.344),
                    (-1.444, 0.124, -0.282),
                ),
                histogram=LowFieldHistogram(_HISTOGRAMS["T1w"], people=10),
            ),
            "T2w": LowFieldContrast(
                coefficients=(
                    -0.082,
                    -0.2422,
                    -0.1466,
                    0.02,
                    -0.1457,
                    -0.0397,
                    0.3152,
                    0.5201,
                    -0.452,
                    1.0573,
                    0.582,
                    -0.5262,
                ),
                blur_mm=1.5,
                noise=LowFieldNoise(
                    variance=0.01205,
                    law="brightness",
                    row=(1.0, 0.3582, -0.0353, 0.0559, 0.0428, 0.0094, 0.0496),
                    column=(1.0, 0.466, 0.1677, 0.0823, 0.0419, 0.0247, 0.0068),
                    slice=(1.0, 0.3319),
                    people=9,
                ),
                displacement=(
                    (0.275, 0.249, -0.616),
                    (0.487, -0.07, -0.97),
                    (-0.829, -0.397, 1.316),
                    (-0.571, 0.367, -0.193),
                    (-0.387, -1.554, 1.032),
                    (4.498, -0.263, -0.395),
                    (-0.222, -4.689, -1.03),
                    (-1.056, -0.528, 0.639),
                    (0.165, -1.439, 4.317),
                    (1.183, 2.222, -1.429),
                    (-0.213, -0.148, 0.371),
                    (0.552, 0.779, 1.335),
                    (-2.014, 1.44, 0.698),
                    (-1.553, 3.069, -3.233),
                    (-2.827, 0.119, 0.184),
                    (5.647, -2.593, -0.074),
                    (0.538, -0.292, 1.061),
                    (0.122, 0.261, -1.918),
                    (-1.505, -1.393, -2.3),
                    (-0.948, 0.013, -0.333),
                ),
                histogram=LowFieldHistogram(_HISTOGRAMS["T2w"], people=10),
            ),
        },
    ),
    # In-house 47 mT Halbach magnet, 3-D TSE (Zenodo 19661402). Grid, field and timing are the raw
    # files' headers; the noise is measured by ``scripts/data/scanner_twin/measure_low_field_noise.py``.
    # T1w: TR 1200, TI 90, TE 20 ms (grey matter is brighter than white). T2w: TR 2500, TE 160 ms, the
    # middle of 15 linear echoes 20 ms apart. T1, T2 and PD: ``tissue_table`` at this field, white
    # matter for the brainstem.
    "osi2one_47mt_tse": LowFieldProtocol(
        name="osi2one_47mt_tse",
        field_t=0.0466,
        spacing_mm=(5.0, 1.5, 1.5074),
        shape=(38, 150, 136),
        people=0,
        contrasts={
            "T1w": LowFieldContrast(
                coefficients=_COEFFICIENTS_47MT["T1w"],
                blur_mm=0.0,
                noise=LowFieldNoise(
                    variance=0.00329,
                    law="uniform",
                    row=(1.0, 0.1178, 0.0063, 0.0029, -0.0028, 0.004, -0.0009),
                    column=(1.0, 0.2559, -0.0483, 0.0294, -0.0241, 0.02, -0.0143),
                    slice=(1.0, 0.2763),
                    people=9,
                ),
                basis=_EQUATION,
                not_measured=_NOT_MEASURED,
            ),
            "T2w": LowFieldContrast(
                coefficients=_COEFFICIENTS_47MT["T2w"],
                blur_mm=0.0,
                noise=LowFieldNoise(
                    variance=0.00614,
                    law="uniform",
                    row=(1.0, 0.12, 0.0041, 0.0043, -0.003, 0.0008, -0.0025),
                    column=(1.0, 0.2715, -0.0332, 0.0434, -0.0167, 0.0165, -0.0183),
                    slice=(1.0, 0.2816),
                    people=9,
                ),
                basis=_EQUATION,
                not_measured=_NOT_MEASURED,
            ),
        },
    ),
}
