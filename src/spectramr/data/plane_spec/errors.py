"""The one refusal of the data plane's plan, raised by the spec, its rules and its checks."""

from __future__ import annotations


class PlaneRefused(NotImplementedError, ValueError):  # noqa: N818  (the name the plan fixes)
    """The plane cannot serve this plan: an unknown or unported kind, option, rule or version.

    Both bases on purpose: callers that catch ``ValueError`` (a bad config) and callers that
    catch ``NotImplementedError`` (an unported feature) both see it. It is also a
    ``RuntimeError``, through ``NotImplementedError``.
    """

    def __init__(self, area: str, kind: str, option: str | None, reason: str) -> None:
        self.area = area
        self.kind = kind
        self.option = option
        self.reason = reason
        where = f"{area}:{kind}" if option is None else f"{area}:{kind}.{option}"
        super().__init__(f"plane refused {where}: {reason}")

    def __reduce__(self):
        return (type(self), (self.area, self.kind, self.option, self.reason))


#: Routes the plane does not port, by the owner decision; the refusal names the route.
NOT_PORTED = frozenset({"image_folder", "mrixfields"})

#: Why SVD coil compression is refused where a loader, not the chain, combines the coils.
SVD_CHAIN_OWNED_MESSAGE = (
    "physics.coil_processing.compression 'svd' is chain-owned: the composable loader path does "
    "not compress. Use the legacy none/sense combination, which the chain compresses."
)


def unserved_dataset(family: str, route: str) -> PlaneRefused:
    """The refusal of a dataset route with no derived options: by name, and why when ruled out."""
    if route in NOT_PORTED:
        why = f"the plane does not port {route} (the owner decided); choose another data.dataset_type"
        return PlaneRefused("dataset", family, None, why)
    why = f"route {route!r} has no derived options yet; no YAML spelling serves it on the plane"
    return PlaneRefused("dataset", family, None, why)
