"""Perfusion, spectroscopy and acquisition-metadata blocks."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from spectramr.config.schemas.data.acquisition_params import _default_scan_fields, _ScanField
from spectramr.config.schemas.data.modality_maps import AcquisitionMetadataSource


class PerfusionConfigSchema(BaseModel):
    """DCE tracer-kinetic perfusion ingestion (regime: ``mri_perfusion``).

    When ``enabled=true`` the dataset yields a batch dict like::

        {
            "input": Tensor[B, T, H, W],   # measured concentration-time curve C_t(t)
            "t_s":   Tensor[T],            # time axis, SECONDS, uniformly sampled
            "aif":   Tensor[T],            # only if aif_source == "measured"
        }

    Concentrations are in mM and the time axis in seconds — both
    ``extended_tofts_forward`` and ``parker_population_aif`` assume it (the AIF
    converts to minutes internally). No rescale to [-1, 1].

    Used by: ``PerfusionKineticMappingStrategy``,
    ``models/losses/perfusion_losses.py``,
    ``infrastructure/physics/signal_models/perfusion_kinetics.py``.
    """

    model_config = ConfigDict(protected_namespaces=(), extra="forbid", frozen=True)

    enabled: bool = Field(
        default=False,
        description="Master toggle. When False the block is inert.",
    )
    kinetic_model: Literal["extended_tofts"] = Field(
        default="extended_tofts",
        description="Tracer-kinetic forward model. A closed Literal with one "
        "member: only extended_tofts is wired into ToftsResidualLoss. "
        "'gamma_variate' exists in signal_models but no loss consumes it, so "
        "listing it here would advertise a knob nothing reads (pitfall #15).",
    )
    aif_source: Literal["population", "measured"] = Field(
        default="population",
        description="'population' = the Parker analytic AIF; 'measured' = the "
        "dataset's 'aif' batch key. 'learned' is deliberately ABSENT: it would "
        "need a generator.predict_aif head that no registered model implements "
        "(pitfall #15). Backlogged.",
    )
    num_frames: int = Field(
        default=60,
        ge=2,
        description="T, the number of dynamic frames. Must equal "
        "model.in_channels — the strategy checks this and raises.",
    )
    temporal_resolution_s: float = Field(
        default=5.0,
        gt=0,
        description="Seconds between dynamic frames. Builds the uniform t_s "
        "axis that extended_tofts_forward assumes.",
    )


class SpectroscopyConfigSchema(BaseModel):
    """MRS / MRSI ingestion (regime: ``mri_spectroscopy``).

    When ``enabled=true`` the dataset yields a batch dict like::

        {
            "input": Tensor[B, 2*T, H, W],  # FID, real and imag as channels
            "t_s":   Tensor[T],             # acquisition time axis, SECONDS, from 0
        }

    The FID is **complex**, carried as ``2*T`` interleaved real/imag channels so a
    standard 2-D conv generator can consume it — the same trick ``data.perfusion``
    uses for its dynamic frames. Time starts at 0: an FID is causal, and that is
    why ``fid_to_spectrum`` shifts only its output (see the signal model).

    Used by: ``MRSQuantificationStrategy``,
    ``models/losses/spectroscopy_losses.py``,
    ``infrastructure/physics/signal_models/spectroscopy.py``.
    """

    model_config = ConfigDict(protected_namespaces=(), extra="forbid", frozen=True)

    enabled: bool = Field(
        default=False,
        description="Master toggle. When False the block is inert.",
    )
    signal_model: Literal["mrs_lorentzian"] = Field(
        default="mrs_lorentzian",
        description="Spectral forward model, resolved through the "
        "SignalModelRegistry by the strategy. A closed Literal with one member: "
        "only mrs_lorentzian is implemented. A metabolite-basis (LCModel) model "
        "would need a basis set the repo does not ship, so listing it here would "
        "advertise a knob nothing reads (pitfall #15).",
    )
    num_points: int = Field(
        default=1024,
        ge=8,
        description="T, the number of complex FID samples. model.in_channels must "
        "equal 2*T (real and imag); the strategy checks this and raises.",
    )
    dwell_time_s: float = Field(
        default=5e-4,
        gt=0,
        description="Seconds between FID samples. Sets the spectral bandwidth "
        "(1/dwell) and builds the uniform t_s axis the signal model assumes.",
    )
    num_resonances: int = Field(
        default=3,
        ge=1,
        description="M, the number of Lorentzian resonances fitted per voxel. "
        "model.out_channels must equal 4*M — amplitude, frequency, linewidth and "
        "phase per resonance.",
    )
    field_strength_t: float = Field(
        default=3.0,
        gt=0,
        description="B0 in tesla. Only used to convert chemical shift (ppm, "
        "field-independent) to frequency (Hz) for reporting.",
    )


class AcquisitionMetadataConfigSchema(BaseModel):
    """Per-sample acquisition-parameter ingestion (TE / TR / TI / FA / B0).

    When ``enabled=true``, every sample carries an ``acquisition_metadata``
    dict::

        sample["acquisition_metadata"] = {
            "TE":  float (ms),
            "TR":  float (ms),
            "TI":  float (ms),    # -1 sentinel when no IR
            "FA":  float (deg),
            "B0":  float (T),
            "PLD": float (ms),    # and asl_label, offset_ppm, mt_state: one per image
            "contrast_type": "spin_echo" | "inversion_recovery" | "gradient_echo" | "diffusion_weighted",
        }

    Multi-echo / DWI: when the input has C > 1 contrast channels, each scalar
    becomes a length-C list (one per echo / b-value).

    Used by:

    - ``AcquisitionEmbedding`` (encodes the scalars into a learnable embedding
      consumed via FiLM/cross-attention)
    - ``BlochConsistencyLoss`` (synthesizes the contrast from (T1, T2, PD) and
      compares to the input)
    - Vendor / protocol-aware harmonization

    Distinguish from :class:`MultiContrastConfigSchema.acquisition_params`:
    that one carries fixed per-class parameters (one row per contrast type);
    this one carries actual per-sample values from the scan headers.
    """

    model_config = ConfigDict(protected_namespaces=(), extra="forbid", frozen=True)

    enabled: bool = Field(
        default=False,
        description="Master toggle. When False, no metadata is loaded or "
        "emitted (preserves pre-Phase-4b behavior; legacy AcquisitionEmbedding "
        "callers can still inject their own dict downstream).",
    )
    source: AcquisitionMetadataSource = Field(
        default="bids_json",
        description="Where to read scan parameters from. ``bids_json`` looks "
        "for a sibling ``.json`` next to each image file (BIDS spec). "
        "``dicom`` reads DICOM headers (TE / TR / FA tags). ``h5_attrs`` reads "
        "HDF5 root attributes (FastMRI-style). ``ismrmrd_header`` parses the "
        "ISMRMRD XML header of an ``.h5`` (M4Raw). ``yaml_inline`` uses the "
        "``defaults`` dict below — primarily for smoke tests and synthetic data.",
    )
    fields: list[_ScanField] = Field(
        default_factory=_default_scan_fields,
        description="Which scan parameters to read. ``TI`` only meaningful for "
        "inversion-recovery sequences; ``b_value``/``bvec`` only for DWI; ``PLD``, ``LD`` (label duration, ms) "
        "and ``asl_label`` (1 control, -1 label) for ASL; ``offset_ppm`` for CEST and WASSR; "
        "``mt_state`` (1 with the MT pulse) for magnetisation transfer. A quantitative record may "
        "state ``b_values``, ``post_label_delay_ms``, ``asl_label`` or ``saturation_offset_ppm`` "
        "itself when they differ between records; the field is then named here and not in "
        "``defaults``.",
    )
    defaults: dict[str, float | str | list[float]] = Field(
        default_factory=dict,
        description="Fallback values for fields missing from the source (e.g. "
        "{'TI': -1.0, 'B0': 3.0}). Required keys when source='yaml_inline'. "
        "list[float] for multi-echo / multi-bvalue defaults.",
    )
    strict: bool = Field(
        default=True,
        description="When True, raise if a required field is missing from the "
        "source (and not provided in ``defaults``). When False, log a warning "
        "and fall back to the default. CLAUDE.md #9 says strict=True is the "
        "right answer for production training — silent fallbacks corrupt "
        "Bloch-loss residuals.",
    )
