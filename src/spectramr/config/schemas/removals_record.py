"""The :class:`RemovalRecord` dataclass, split from :mod:`removals` to keep both small."""

from __future__ import annotations

from dataclasses import dataclass

#: Mount path for a key at the document root, matching :data:`renames.ROOT`.
ROOT = ""


@dataclass(frozen=True, slots=True)
class RemovalRecord:
    """One removed config key."""

    #: Dotted path of the removed key.
    legacy: str
    #: ISO date of the removal.
    since: str
    #: One line: what the key claimed, and the evidence that nothing read it.
    reason: str
    #: Dotted path of the key that governs that behaviour, if there is one.
    live: str | None = None
    #: The schema whose validator serves this record; ``None`` means the top-level
    #: block of ``legacy``. Set it for a nested block, as for :class:`RenameRecord`.
    mount: str | None = None
    #: True for a knob that code read until the behaviour it switched was removed.
    was_read: bool = False
    #: True when ``live`` takes the same value, so the refusal says to move it.
    carry_value: bool = False
    #: The whole refusal text, for a key whose value is declared elsewhere by the author.
    refusal: str | None = None

    def __post_init__(self) -> None:
        if self.mount is not None and not self.legacy.startswith(f"{self.mount}."):
            raise ValueError(f"mount={self.mount!r} does not own legacy={self.legacy!r}")

    #: Removed keys are always refused; the posture of a ``raise`` rename.
    posture = "raise"

    @property
    def mount_path(self) -> str:
        """The schema this record's validator is mounted on."""
        if self.mount is not None:
            return self.mount
        return self.legacy.split(".", 1)[0] if "." in self.legacy else ROOT

    @property
    def legacy_key(self) -> str:
        """Leaf name of the removed key, as it appears in YAML."""
        return self.legacy.rsplit(".", 1)[-1]

    def message(self) -> str:
        """The error a user sees: what was removed, why, and where the live setting is."""
        if self.refusal is not None:
            return self.refusal
        if self.was_read:
            head = (
                f"`{self.legacy}` was retired ({self.since}): it was read, and its "
                f"behaviour is gone. {self.reason}"
            )
        else:
            head = f"`{self.legacy}` was removed ({self.since}): nothing read it. {self.reason}"
        if self.live is not None:
            head += f" The setting that takes effect is `{self.live}`."
        if self.carry_value:
            return head + f" Move the value to `{self.live}`."
        return head + " Delete the key; moving its value would change what the run does."


__all__ = ["ROOT", "RemovalRecord"]
