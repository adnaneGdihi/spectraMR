"""The ``director`` digest section: the items a loader serves under the director's own collate
(``plane_collate``) over a stock ``SubjectsDataset`` and one with its own ``__getitem__``, at 0
and 2 workers, with and without a Python step in the chain, and the val route of
``director_build`` over both. Frozen from the Python item path the Rust one replaced."""

from __future__ import annotations

import spectramr.data.plane as T

PATCH = (16, 16, 1)


class _OwnSubjects(T.SubjectsDataset):
    """A subject dataset with its own ``__getitem__`` (not the stock one)."""

    def __getitem__(self, i):
        return super().__getitem__(i)


def _subjects():
    import torch

    g = torch.Generator().manual_seed(21)
    return [
        T.Subject(
            input=T.ScalarImage(tensor=torch.rand(1, 16, 16, 1, generator=g)),
            target=T.ScalarImage(tensor=torch.rand(1, 16, 16, 1, generator=g)),
            file_id=f"f{i}",
        )
        for i in range(5)
    ]


def _chain(lam: bool):
    from tests.unit.data.plane._digest_cases import double

    ops = [T.RandomFlip(axes=(0, 1)), T.RandomNoise(std=0.1, include=["input"])]
    if lam:
        ops.insert(1, T.Lambda(double))
    return T.Compose(ops)


def _settings():
    from tests.unit.data.plane_spec._settings import make_settings

    return make_settings(data__collation={"strategy": "image"}, data__loader={"batch_size": 2})


def director() -> dict[str, str]:
    from spectramr.core import seeding
    from spectramr.core.seeding import SeedPlan
    from spectramr.data.plane.director_build import build_plane_val_loader, plane_collate
    from tests.unit.data.plane._digest import digest
    from tests.unit.data.plane.test_loader_kwargs import _plan

    settings, out = _settings(), {}
    collate = plane_collate(settings.data, "train", PATCH)
    active, seeding._ACTIVE = seeding._ACTIVE, SeedPlan.for_data(settings)
    try:
        for name, cls in (("stock", T.SubjectsDataset), ("own", _OwnSubjects)):
            for lam in (False, True):
                ds = cls(_subjects(), transform=_chain(lam))
                for workers in (0, 2):
                    loader = T.SubjectsLoader(
                        ds, batch_size=2, num_workers=workers, shuffle=True, collate_fn=collate
                    )
                    loader.draw_role = "train"
                    with T.draw_scope("dir", seed=17):
                        out[f"director[{name} lam={lam} w={workers}]"] = digest(
                            [list(loader), list(loader)]
                        )
            ds = cls(_subjects(), transform=_chain(True))
            val = build_plane_val_loader(
                settings.data, ds, plan=_plan(0, 2), batch_size=2, shuffle=False, loader_patch=PATCH
            )  # fmt: skip
            with T.draw_scope("dir", seed=17):
                out[f"director[val {name}]"] = digest([list(val), list(val)])
    finally:
        seeding._ACTIVE = active
    return out
