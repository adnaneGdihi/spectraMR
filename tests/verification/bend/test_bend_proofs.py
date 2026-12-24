"""Every law set under verification/bend/ passes the Lean-proven kernel, and a broken model does not."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
from bend_toolchain import (
    BEND_ROOT,
    law_dirs,
    model_mutations,
    proof_dependencies,
    reduce_to_law,
)

pytestmark = pytest.mark.formal

LAW_DIRS = law_dirs()

#: Law sets whose LAWS.bend awaits owner sign-off (Article 3): model, proof and plants are
#: committed, and each check that reads LAWS.bend skips until the owner adds it.
_AWAITING_SIGNOFF: frozenset[str] = frozenset()
PENDING = sorted(
    str(p.parent.relative_to(BEND_ROOT))
    for p in BEND_ROOT.rglob("PROOF.bend")
    if not (p.parent / "LAWS.bend").is_file()
)


def _skip_unsigned(law_set: str) -> None:
    if law_set in _AWAITING_SIGNOFF:
        pytest.skip("LAWS.bend awaits owner sign-off")


def test_a_signed_law_set_leaves_the_waiting_list() -> None:
    signed = sorted(d for d in _AWAITING_SIGNOFF if (BEND_ROOT / d / "LAWS.bend").exists())
    assert not signed, f"remove {signed} from _AWAITING_SIGNOFF: its LAWS.bend is in"


def test_law_sets_exist() -> None:
    assert LAW_DIRS, f"no LAWS.bend found under {BEND_ROOT}"


def test_only_named_law_sets_await_signoff() -> None:
    """A proof without its LAWS.bend is pending only when named here, never by accident."""
    assert set(PENDING) <= _AWAITING_SIGNOFF, PENDING


@pytest.mark.parametrize("law_dir", LAW_DIRS, ids=lambda p: str(p.relative_to(BEND_ROOT)))
def test_laws_pass_the_kernel(law_dir: Path, run_bend) -> None:
    proc = run_bend(law_dir / "PROOF.bend", "--verdict")
    out = proc.stdout + proc.stderr
    assert proc.returncode == 0 and "ALL PROOFS CHECK" in out, out


# One planted model mutation per route each law set names, tagged with the law that must
# reject it on its own: in a copy holding only that law and the lemmas its proof uses (no
# model_is_spec, which equates the model with a near-transliteration and so catches any edit
# at all). Each set's table is ``MODEL`` in its ``<rule>_mutants.py``; scripts/bend reads the
# two flat views below.
_PLANTS = model_mutations()
_MUTATIONS: dict[tuple[str, str], tuple[str, str]] = {
    (s, name): (old, new) for s, table in _PLANTS.items() for name, (_, old, new) in table.items()
}
_TARGET_LAW: dict[tuple[str, str], str] = {
    (s, name): law for s, table in _PLANTS.items() for name, (law, _, _) in table.items()
}


@pytest.mark.parametrize("law_set", sorted(_AWAITING_SIGNOFF))
def test_an_unsigned_law_sets_plants_still_apply_once(law_set: str) -> None:
    model = (BEND_ROOT / law_set / "model.bend").read_text()
    stale = [k for k, (old, _) in _MUTATIONS.items() if k[0] == law_set and model.count(old) != 1]
    assert not stale, stale


def test_every_mutation_names_its_law() -> None:
    assert set(_TARGET_LAW) == set(_MUTATIONS)


def _why_not_alone(
    law_dir: Path, law: str, mutation: tuple[str, str], tmp: Path, run_bend
) -> str | None:
    """Why ``law`` alone fails to reject ``mutation``, or None when it does."""
    deps = proof_dependencies((law_dir / "PROOF.bend").read_text(), law)
    leaning = sorted(d for d in deps if d.startswith("Laws.") and d != f"Laws.{law}")
    if leaning:
        return f"{law} is proven through {leaning}"
    clean, mutated = tmp / "clean", tmp / "mutated"
    reduce_to_law(law_dir, law, clean)
    proc = run_bend(clean / "PROOF.bend")
    if proc.returncode != 0:
        return f"{law} does not prove alone: {proc.stdout[-300:]}"
    reduce_to_law(law_dir, law, mutated)
    model = mutated / "model.bend"
    model.write_text(model.read_text().replace(*mutation))
    out = (lambda p: p.stdout + p.stderr)(run_bend(mutated / "PROOF.bend"))
    if "SOME PROOFS FAIL" not in out:
        return f"{law} alone accepts the mutation"
    where = next(
        (ln.split(":", 1)[1].strip() for ln in out.splitlines() if ln.startswith("Location:")), ""
    )
    return None if where in deps else f"failed in {where!r}, outside {law} and its lemmas"


@pytest.mark.parametrize("key", sorted(_TARGET_LAW), ids=lambda k: f"{k[0]}:{k[1]}")
def test_the_named_law_alone_rejects_its_mutation(
    key: tuple[str, str], tmp_path: Path, run_bend
) -> None:
    _skip_unsigned(key[0])
    reason = _why_not_alone(
        BEND_ROOT / key[0], _TARGET_LAW[key], _MUTATIONS[key], tmp_path, run_bend
    )
    assert reason is None, reason


_LOSS = BEND_ROOT / "contribute" / "loss_reachability"


def test_planted_law_that_leans_on_model_is_spec_is_refused(tmp_path: Path, run_bend) -> None:
    reason = _why_not_alone(
        _LOSS,
        "dropped_never_reaches",
        _MUTATIONS[("contribute/loss_reachability", "fold_route_ignored")],
        tmp_path,
        run_bend,
    )
    assert reason is not None and "model_is_spec" in reason


def test_planted_law_that_misses_its_mutation_is_refused(tmp_path: Path, run_bend) -> None:
    """facade_drops_all never folds, so dropping the fold route cannot break it."""
    reason = _why_not_alone(
        _LOSS,
        "facade_drops_all",
        _MUTATIONS[("contribute/loss_reachability", "fold_route_ignored")],
        tmp_path,
        run_bend,
    )
    assert reason == "facade_drops_all alone accepts the mutation"


def test_every_law_set_plants_a_mutation() -> None:
    planted = {law for law, _ in _MUTATIONS} - _AWAITING_SIGNOFF
    assert planted == {str(d.relative_to(BEND_ROOT)) for d in LAW_DIRS}


@pytest.mark.parametrize("key", sorted(_MUTATIONS), ids=lambda k: f"{k[0]}:{k[1]}")
def test_planted_model_mutation_fails_the_proof(
    key: tuple[str, str], tmp_path: Path, run_bend
) -> None:
    _skip_unsigned(key[0])
    for src in (BEND_ROOT / key[0]).glob("*.bend"):
        shutil.copy(src, tmp_path / src.name)
    old, new = _MUTATIONS[key]
    model = tmp_path / "model.bend"
    text = model.read_text()
    assert text.count(old) == 1, "the mutation no longer applies once; update the planted shape"
    model.write_text(text.replace(old, new))
    proc = run_bend(tmp_path / "PROOF.bend")
    assert proc.returncode != 0 and "SOME PROOFS FAIL" in proc.stdout + proc.stderr


def test_planted_unsafe_def_fails_the_verdict(tmp_path: Path, run_bend) -> None:
    for src in (BEND_ROOT / "contribute" / "loss_reachability").glob("*.bend"):
        shutil.copy(src, tmp_path / src.name)
    with (tmp_path / "PROOF.bend").open("a") as fh:
        fh.write("\n@unsafe def loop(x: Nat) -> Nat:\n  loop(x)\n")
    proc = run_bend(tmp_path / "PROOF.bend", "--verdict")
    assert proc.returncode != 0 and "unsafe" in proc.stdout + proc.stderr
