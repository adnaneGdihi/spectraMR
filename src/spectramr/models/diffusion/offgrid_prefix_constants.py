"""Constants of the off-grid prefix process and its inert-rung rule."""

#: Coverage radii in grid cells, chosen at 256x256 on probes held out from the reported ones:
#: the loosest pair that keeps the least-squares covered-bin ratio within 2% for radial and spiral.
COVERAGE_ON_SAMPLE = 0.17
COVERAGE_NYQUIST = 0.75

#: CG steps of the least-squares ``x_t``; each costs one NUFFT pair per ``q_sample``. Twelve
#: hold the radial covered-bin ratio within 2% at 256x256 up to R 16, where fewer than six
#: are worse than gridding. No Tikhonov term: the samples are noiseless, and from zero the
#: covered-bin error falls monotonically with the step count.
DEFAULT_LEAST_SQUARES_ITERATIONS = 12


def inert_rungs(budgets: list[int]) -> list[int]:
    """Rungs whose prefix budget equals the previous rung's (one owner, non-negotiable 17)."""
    return [t for t in range(1, len(budgets)) if budgets[t] == budgets[t - 1]]
