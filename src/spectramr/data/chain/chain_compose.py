"""The Compose that holds a built chain, and the spatial-transform probe over its members."""

from typing import Any

from spectramr.data.plane_spec.chain_classes import PLANE


def _compose_copying_once(transforms: list) -> Any:
    """``Compose`` that deep-copies the subject once, not once per member.

    A torchio transform's default ``copy=True`` deep-copies the whole subject on
    entry, so an N-member chain made N+1 copies of every sample's multi-coil
    k-space; profiled at ~10% of a self_supervised run (cluster run, 2026-10-21). The
    Compose keeps its own copy, which protects a cached or prefetched subject. It is
    a ``TracedCompose``, so a snapshot step records each member's output.
    """
    stock = PLANE.stock
    stack: list[Any] = list(transforms)
    while stack:
        member = stack.pop()
        if isinstance(member, stock.Transform):
            member.copy = False
        # OneOf keeps its members in `transforms_dict`, not `transforms`.
        if isinstance(member, stock.Compose):
            stack.extend(member.transforms)
        elif isinstance(member, stock.OneOf):
            stack.extend(member.transforms_dict)
    chain = PLANE.twin("TracedCompose")(transforms)
    chain.precision_boundary = True
    return chain


def _has_spatial_transform(transform: Any) -> bool:
    """Whether ``transform`` (a Compose or OneOf tree) holds a spatial transform."""
    if isinstance(transform, PLANE.stock.SpatialTransform):
        return True
    children = getattr(transform, "transforms", None)
    if children is None and isinstance(getattr(transform, "transforms_dict", None), dict):
        children = list(transform.transforms_dict)
    return any(_has_spatial_transform(t) for t in children or ())
