"""Default bounds of the radial band tokens."""

#: Per-site bound on ``|log m|``; it compounds across up-steps, hence not A's 1.6.
DEFAULT_MAX_LOG_SCALE = 0.40

#: ``DEFAULT_MAX_LOG_SCALE`` times the cohort's up-step count -- the network-level
#: ceiling the default is chosen to hit, pinned by a test so it cannot drift.
COMPOUNDED_LOG_CEILING = 1.6
