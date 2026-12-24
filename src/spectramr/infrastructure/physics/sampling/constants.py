"""Limits shared by every sampling module."""

# Global configuration for maximum acceleration factor
MAX_ACCELERATION = 64.0

#: Edge-to-DC growth of the variable-density Poisson-disc exclusion radius: the
#: radius at the inscribed ellipse is ``1 + slope`` times the radius at DC, so the
#: density there is ``(1 + slope)**-2`` of the centre's (1/16 at 3).
POISSON_DENSITY_SLOPE = 3.0
