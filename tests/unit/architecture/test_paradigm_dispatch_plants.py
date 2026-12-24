"""Planted violations for the paradigm-dispatch fitness function (NN15).

``tests/architecture/test_no_paradigm_dispatch.py`` claims that no behaviour branches
on a paradigm / ``training_mode`` value. Each shape that claim covers is planted
here as a small module under a synthetic ``src/spectramr/`` and must turn the
scanner red; each allowed use is planted and must stay green.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.architecture._paradigm_dispatch import scan_paradigm_branches
from tests.architecture.test_no_paradigm_dispatch import ratchet_findings, shrink_only

_HEAD = (
    "import logging\n"
    "from spectramr.infrastructure.training.strategy_factory import paradigm_of\n"
    "logger = logging.getLogger(__name__)\n"
)


def _scan(tmp_path: Path, body: str, rel: str = "pkg/mod.py") -> tuple[set[str], list[str], int]:
    target = tmp_path / "src" / "spectramr" / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(body, encoding="utf-8")
    return scan_paradigm_branches(tmp_path / "src" / "spectramr", tmp_path)


RED = {
    # sink shapes
    "if_compare": "def f(cfg):\n    if paradigm_of(cfg) == 'diffusion':\n        return 1\n",
    "elif_compare": "def f(cfg):\n    if cfg.x:\n        pass\n    elif paradigm_of(cfg) != 'gan':\n        return 1\n",
    "membership": "def f(cfg):\n    if cfg.training.training_mode in {'gan', 'latent_gan'}:\n        return 1\n",
    "not_in": "def f(cfg):\n    if paradigm_of(cfg) not in ('gan',):\n        return 1\n",
    "match_case": "def f(cfg):\n    match paradigm_of(cfg):\n        case 'gan':\n            return 1\n",
    "dict_subscript": "_T = {'gan': 1}\ndef f(cfg):\n    return _T[paradigm_of(cfg)]\n",
    "dict_get": "_T = {'gan': 1}\ndef f(cfg):\n    return _T.get(cfg.training.training_mode, 0)\n",
    "ternary": "def f(cfg):\n    return 1 if paradigm_of(cfg) == 'gan' else 2\n",
    "startswith": "def f(cfg):\n    return paradigm_of(cfg).startswith('diff')\n",
    "assert": "def f(cfg):\n    assert paradigm_of(cfg) == 'gan'\n",
    "fstring_key": "_T = {}\ndef f(cfg):\n    return _T[f'{paradigm_of(cfg)}_loss']\n",
    "concatenated_key": "_T = {}\ndef f(training_mode):\n    return _T.get('build_' + training_mode.lower())\n",
    "format_key": "_T = {}\ndef f(cfg):\n    return _T['{}_x'.format(cfg.training.training_mode)]\n",
    "dynamic_getattr": "def f(self, cfg):\n    return getattr(self, f'_build_{paradigm_of(cfg)}')()\n",
    # source shapes
    "aliased_import": (
        "from spectramr.infrastructure.training.strategy_factory import paradigm_of as po\n"
        "def f(cfg):\n    return po(cfg) == 'gan'\n"
    ),
    "function_local_import": (
        "def f(cfg):\n"
        "    from spectramr.infrastructure.training.strategy_factory import paradigm_of as po\n"
        "    return po(cfg) == 'gan'\n"
    ),
    "attribute_call": "def f(cls, cfg):\n    return cls.resolve_paradigm(cfg) == 'gan'\n",
    "declared_strategy_key": "def f(cfg):\n    return declared_strategy_key(cfg) == 'gan'\n",
    "strategy_keys": "def f(cfg):\n    return 'gan' in strategy_keys(cfg)\n",
    "capability_attr": "def f(cls):\n    return cls.capabilities.paradigm == 'gan'\n",
    "getattr_string": "def f(t):\n    return getattr(t, 'training_mode', '') == 'gan'\n",
    "string_subscript": "def f(d):\n    return d['training']['training_mode'] == 'gan'\n",
    "string_get": "def f(meta):\n    return meta.get('paradigm') == 'gan'\n",
    "comprehension": "def f(cfgs):\n    return [c for c in cfgs if paradigm_of(c) == 'gan']\n",
    "lambda": "def f(cfgs):\n    return sorted(cfgs, key=lambda c: paradigm_of(c) == 'gan')\n",
    "local_taint": (
        "def f(cfg):\n    mode = str(cfg.training.training_mode or '').lower()\n"
        "    if mode == 'gan':\n        return 1\n"
    ),
    "walrus": "def f(cfg):\n    if (m := paradigm_of(cfg)) and m == 'gan':\n        return 1\n",
    "is_enum_member": "def f(cfg):\n    return paradigm_of(cfg) is Paradigm.GAN\n",
    "eq_after_a_sentinel_check": (
        "def f(facts):\n    paradigm = facts.get('paradigm')\n"
        "    if paradigm[0] is not ABSENT and paradigm[0] == 'gan':\n        return 1\n"
    ),
    "parameter": "def f(paradigm):\n    return paradigm == 'gan'\n",
    "suffix_helper": "class C:\n    def f(self, cfg):\n        return self._training_mode(cfg) != 'ib_vf'\n",
    "same_module_wrapper": (
        "def _get_mode(cfg):\n    return cfg.training.training_mode\n"
        "def f(cfg):\n    return _get_mode(cfg) == 'gan'\n"
    ),
    "nested_function": "def outer(cfg):\n    def inner():\n        return paradigm_of(cfg) == 'gan'\n    return inner\n",
    "class_body": "class C:\n    X = 1 if paradigm_of(None) == 'gan' else 2\n",
}

GREEN = {
    "log_line": "def f(cfg):\n    logger.info('paradigm=%s', paradigm_of(cfg))\n",
    "log_line_with_compare": "def f(cfg):\n    logger.warning('gan' if paradigm_of(cfg) == 'gan' else 'other')\n",
    "provenance_stamp": "def f(cfg):\n    return {'paradigm': paradigm_of(cfg), 'tag': f'{paradigm_of(cfg)}-run'}\n",
    "pass_through": "def f(cfg, report):\n    report.add_row(paradigm=paradigm_of(cfg))\n",
    "is_none": "def f(cfg):\n    if paradigm_of(cfg) is None:\n        raise ValueError('x')\n",
    "is_sentinel": (
        "def f(facts, provenance):\n    paradigm = facts.get('paradigm')\n"
        "    if paradigm[0] is ABSENT and 'paradigm' in provenance:\n"
        "        paradigm = (provenance['paradigm'], 'provenance')\n    return paradigm\n"
    ),
    "truthiness": "def f(cfg):\n    p = paradigm_of(cfg)\n    if p:\n        return p\n    if not cfg.training.training_mode:\n        return None\n",
    "grouping_write": (
        "def f(rows):\n    groups = {}\n    for r in rows:\n"
        "        groups[paradigm_of(r)] = r\n        groups.setdefault(r.paradigm, []).append(r)\n"
        "        del groups[r.paradigm]\n    return groups\n"
    ),
    "capability_branch": "def f(cls):\n    if cls.capabilities.has_discriminator:\n        return 1\n",
    "unrelated_compare": "def f(cfg):\n    return cfg.model.model_type == 'gan'\n",
}


@pytest.mark.parametrize("shape", sorted(RED))
def test_planted_shape_turns_the_gate_red(tmp_path: Path, shape: str) -> None:
    offenders, errors, _ = _scan(tmp_path, _HEAD + RED[shape])
    assert not errors
    assert offenders, f"shape {shape!r} was not detected"


@pytest.mark.parametrize("shape", sorted(GREEN))
def test_allowed_use_stays_green(tmp_path: Path, shape: str) -> None:
    offenders, errors, _ = _scan(tmp_path, _HEAD + GREEN[shape])
    assert not errors
    assert offenders == set(), f"allowed use {shape!r} was reported: {offenders}"


def test_log_line_is_counted_as_a_label_use(tmp_path: Path) -> None:
    _offenders, _errors, labels = _scan(tmp_path, _HEAD + GREEN["log_line_with_compare"])
    assert labels == 1


_TAGS_BODY = "def derive_tags(meta):\n    return meta.get('paradigm') == 'multi_contrast'\n"


def test_label_home_is_exempt_only_at_its_path_and_qualname(tmp_path: Path) -> None:
    home = "infrastructure/validation/inference.py"
    offenders, _e, labels = _scan(tmp_path, _TAGS_BODY, rel=home)
    assert offenders == set() and labels == 1
    renamed = _TAGS_BODY.replace("derive_tags", "derive_flags")
    offenders, _e, _l = _scan(tmp_path, renamed, rel=home)
    assert offenders, "the label home must not exempt the whole file"
    offenders, _e, _l = _scan(tmp_path, _TAGS_BODY, rel="pkg/other.py")
    assert offenders, "the label home must not exempt the same name elsewhere"


def test_unparseable_file_is_an_error_not_a_skip(tmp_path: Path) -> None:
    _offenders, errors, _ = _scan(tmp_path, "def f(paradigm:\n    pass\n")
    assert errors and "mod.py" in errors[0]


def test_branch_count_is_the_measurement(tmp_path: Path) -> None:
    body = (
        _HEAD
        + "def f(cfg):\n    a = paradigm_of(cfg) == 'gan'\n    b = paradigm_of(cfg) == 'vae'\n"
    )
    offenders, _e, _l = _scan(tmp_path, body)
    assert offenders == {"src/spectramr/pkg/mod.py::f (2 branches)"}


_LISTED = {"src/a.py::f  # 1 branches", "src/a.py::g  # 2 branches"}


def test_ratchet_red_on_a_new_scope() -> None:
    found = ratchet_findings(
        _LISTED,
        {"src/a.py::f (1 branches)", "src/a.py::g (2 branches)", "src/b.py::h (1 branches)"},
    )
    assert found["new"] == ["src/b.py::h (1 branches)"]


def test_ratchet_red_on_growth_inside_a_listed_scope() -> None:
    found = ratchet_findings(_LISTED, {"src/a.py::f (2 branches)", "src/a.py::g (2 branches)"})
    assert found["grown"] == ["src/a.py::f: 1 -> 2"] and not found["new"]


def test_ratchet_red_on_a_stale_entry() -> None:
    found = ratchet_findings(_LISTED, {"src/a.py::g (2 branches)"})
    assert found["stale"] == ["src/a.py::f"]


def test_ratchet_green_when_the_debt_is_unchanged_or_lower() -> None:
    found = ratchet_findings(_LISTED, {"src/a.py::f (1 branches)", "src/a.py::g (1 branches)"})
    assert found == {"new": [], "grown": [], "stale": []}


def test_update_mode_can_only_shrink() -> None:
    current = {"src/a.py::f (3 branches)", "src/a.py::g (1 branches)", "src/b.py::h (1 branches)"}
    written = shrink_only(_LISTED, current)
    assert written == {"src/a.py::f (1 branches)", "src/a.py::g (1 branches)"}
