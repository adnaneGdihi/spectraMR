"""The ``--eval-mode`` and later arguments of ``spectramr meta-evaluate``."""

import argparse
from pathlib import Path


def add_flags(meta_parser: argparse.ArgumentParser) -> None:
    meta_parser.add_argument(
        "--eval-mode",
        type=str,
        default="2d",
        dest="eval_mode",
        choices=["2d", "3d"],
        help="Evaluation dimensionality. '2d' (default) is the per-slice path. "
        "'3d' (volumetric) is not implemented and raises at startup "
        "(fail-loud: an unimplemented option must not "
        "silently degrade). The resolved value is stamped "
        "into the summary JSON as 'eval_mode' so every bundle is "
        "self-describing about its dimensionality.",
    )
    meta_parser.add_argument(
        "--betting",
        action="store_true",
        dest="betting",
        help="Also emit the L2⁺ variance-adaptive, anytime-valid betting "
        "certification (Waudby-Smith–Ramdas confidence sequence; Lean "  # noqa: RUF001
        "Sim2Rank.Betting) alongside the always-on Hoeffding-powered gate. "
        "Omit for the 'real' powered-only implementation (the default).",
    )
    meta_parser.add_argument(
        "--betting-alpha",
        type=float,
        default=0.05,
        dest="betting_alpha",
        help="Mis-coverage budget α for the betting confidence sequence "  # noqa: RUF001
        "(only consumed when --betting is set). Must be in (0, 1).",
    )
    meta_parser.add_argument(
        "--blackwell",
        action="store_true",
        dest="blackwell",
        help="Also run the opt-in Blackwell consistency ranker (does each metric respect "
        "the certified information order of a Fourier-diagonal catalogue?). It reports "
        "in its own 'blackwell' summary block and never enters the aggregate.",
    )
    meta_parser.add_argument(
        "--blackwell-draws",
        type=int,
        default=4,
        dest="blackwell_draws",
        help="Noise draws per content and experiment for --blackwell (>= 2: the envelope "
        "filter is chosen on even draws and scored on odd ones).",
    )
    meta_parser.add_argument(
        "--blackwell-q-fdr",
        type=float,
        default=0.1,
        dest="blackwell_q_fdr",
        help="e-BH false-discovery level for --blackwell violation counts, in (0, 1).",
    )
    meta_parser.add_argument(
        "--blackwell-catalogue",
        default="radial",
        choices=["radial", "registry", "multicoil", "nuisance", "garbling"],
        dest="blackwell_catalogue",
        help="Experiments for --blackwell: 'radial' (analytic noise, blur and truncation) or "
        "'registry' (the audited registry masks and k-space filters, probed at the content "
        "shape, plus a noise ladder) or 'multicoil' (Cartesian masks on shared synthetic "
        "coils, with a Lanczos incomparability witness; no probes or coherence LP) or "
        "'nuisance' (the phase-only registry codes, related to noise alone by unitary "
        "absorption) or 'garbling' (clipping, quantisation and a CS recon applied to noisy "
        "data, each dominated by its base). The catalogue's provenance is stamped in the block.",
    )
    meta_parser.add_argument(
        "--blackwell-max-contents",
        type=int,
        default=16,
        dest="blackwell_max_contents",
        help="Clean 2-D contents --blackwell evaluates (>= 2; a volume gives four central "
        "slices). e-BH needs about 40 before it can certify a single violation.",
    )
    meta_parser.add_argument(
        "--blackwell-envelope",
        default="gaussian_blur",
        choices=["gaussian_blur", "oracle_wiener"],
        dest="blackwell_envelope",
        help="Post-filter class for the --blackwell canonicalised rate: Gaussian blurs "
        "(composition-closed) or the oracle Wiener family, which uses the clean spectrum, "
        "is exact for squared error, and undoes post-noise low-pass displays. It is not "
        "closed under composition, so for other metrics the rate is a diagnostic. Diagonal "
        "catalogues (radial, registry) only.",
    )
    meta_parser.add_argument(
        "--blackwell-max-groups",
        type=int,
        default=2048,
        dest="blackwell_max_groups",
        help="Coefficient groups above which the --blackwell coherence LP is binned "
        "(binned infeasibility is reported as inconclusive). Raise it for an exact test "
        "on small images; the LP grows with it.",
    )
    meta_parser.add_argument(
        "--aggregator",
        type=str,
        default="z",
        choices=["z", "kemeny"],
        help="Cross-axis consensus combiner. 'z' (default) is the Pareto-"
        "consistent z-weighted mean; 'kemeny' is the Condorcet-consistent "
        "L3⁺ Kemeny median (Lean Sim2Rank.Kemeny). NB: the two write "
        "different events into 'defensibility_flags' (breadth-of-agreement vs "
        "Condorcet winner) — the chosen semantics is stamped into the summary "
        "as 'defensibility_semantics'.",
    )
    meta_parser.add_argument(
        "--screen-pool",
        action="store_true",
        dest="screen_pool",
        help="Pool hygiene: screen clone / broken metrics out of the voting pool "
        "before ranking (§8 repair). Off by default (it changes the voting "
        "set). The screened pool is reported in the summary under 'screening'.",
    )
    meta_parser.add_argument(
        "--core-degradations",
        action="store_true",
        dest="core_degradations",
        help="Use the dependency-free core degradation library (8 simpler ops) "
        "instead of the audited digital-twin physics registry (the default "
        "SSOT). For physics-less environments / core-only smoke runs. The "
        "resolved library is recorded in the summary's 'degradation_provenance'.",
    )
    meta_parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Simulator seed.",
    )
    meta_parser.add_argument(
        "--out",
        "-o",
        type=Path,
        default=Path("experiments/results/meta_evaluation/summary.json"),
        help="Where to write the JSON summary.",
    )
    meta_parser.add_argument(
        "--figures",
        action="store_true",
        help="Render the diagnostic figures alongside the JSON summary.",
    )
    meta_parser.add_argument(
        "--figures-dir",
        type=Path,
        default=None,
        dest="figures_dir",
        help="Directory for rendered figures (defaults to <out>.parent/figures).",
    )
    meta_parser.add_argument(
        "--tables",
        action="store_true",
        help="Write the CSV exports (summary, per-family, correlation, raw).",
    )
    meta_parser.add_argument(
        "--tables-dir",
        type=Path,
        default=None,
        dest="tables_dir",
        help="Directory for CSV exports (defaults to <out>.parent/tables).",
    )
    meta_parser.add_argument(
        "--nr-battery",
        action="store_true",
        dest="nr_battery",
        help=(
            "Score the no-reference (label-free) metric battery: defaults "
            "--metrics to the NR battery and drives the sweep with the audited "
            "digital-twin degradations (physics-anchored concordance, spec §8.1)."
        ),
    )
    meta_parser.add_argument(
        "--tiers",
        nargs="*",
        default=None,
        dest="tiers",
        help=(
            "Run the FULL §8 NR-metric validation harness instead of the bare "
            "ranking, emitting a per-metric pass/fail card across the requested "
            "label-free tiers. Choose any of: concordance (§8.1), fr_proxy "
            "(§8.2), cho (§8.3), construct_validity (§8.4); or 'all' for every "
            "tier. Implies --nr-battery semantics (NR battery + digital-twin "
            "sweep). The §8.7 aggregator (nr_quality_index) is fit alongside. "
            "RESEARCH-MODE: this is HOW the battery is validated — the metrics are "
            "not production-certified and never run during training."
        ),
    )
    meta_parser.add_argument(
        "--register-aggregator",
        action="store_true",
        dest="register_aggregator",
        help=(
            "When running --tiers, register the fitted nr_quality_index meta-metric "
            "into the global registry (off by default — research-mode runs do not "
            "pollute the registry)."
        ),
    )
