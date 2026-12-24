"""Keys and type names shared by ``Image`` and ``Subject`` (torchio's values, byte for byte)."""

DATA = "data"
AFFINE = "affine"
TYPE = "type"
PATH = "path"
STEM = "stem"
LOCATION = "location"

INTENSITY = "intensity"
LABEL = "label"
SAMPLING_MAP = "sampling_map"

IMAGE_TYPES = (INTENSITY, LABEL, SAMPLING_MAP)
PROTECTED_KEYS = (DATA, AFFINE, TYPE, PATH, STEM)
