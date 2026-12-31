"""Remove the training machine's absolute paths and host and user names from bundle records."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

#: Fields that name a machine or a person; dropped, not rewritten.
_IDENTITY_KEYS = frozenset(
    {
        "host", "hosts", "hostname", "host_name", "user", "username", "user_name",
        "nodelist", "slurm_nodelist", "master_addr",
    }
)  # fmt: skip
_DIR = r"""[^/\s'"<>|:;]+(?: [^-/\s'"<>|:;][^/\s'"<>|:;]*)?"""
_LAST = r"""[^/\s'"<>|:;,=()\[\]{}]+/?"""
# A "/" after a word character is a unit, a key or a relative path; "-I/x" is the exception.
_PATH = re.compile(
    r"(?P<url>\b(?!file:)[A-Za-z][A-Za-z0-9+.-]*://[^\s'\"]*)"
    r"|(?:file://|(?<![\w.\-/~}$%*\])])|(?<=\s-[A-Za-z]))"
    r"(?P<path>(?:~(?:[A-Za-z_][\w.-]*)?)?(?:/+" + _DIR + r"(?=/))*/+" + _LAST + ")"
)


def _last_component(match: re.Match[str]) -> str:
    return match["url"] or match["path"].rstrip("/").rsplit("/", 1)[-1]


def scrub(value: Any) -> Any:
    """``value`` with every absolute or ``~`` path reduced to its last component.

    Walks mappings (keys too), lists and tuples; a field naming a host or a user is dropped.
    Anything else, tensors included, is returned as it is.
    """
    if isinstance(value, str):
        return _PATH.sub(_last_component, value)
    if isinstance(value, Mapping):
        return {
            scrub(key): scrub(item)
            for key, item in value.items()
            if not (str(key).lower() in _IDENTITY_KEYS and isinstance(item, (str, list)))
        }
    if isinstance(value, (list, tuple)):
        return type(value)(scrub(item) for item in value)
    return value


__all__ = ["scrub"]
