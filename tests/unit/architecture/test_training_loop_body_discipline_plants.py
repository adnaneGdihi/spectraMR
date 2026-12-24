"""Planted violations for the training-loop body sync gate (NN15).

``tests/architecture/test_training_loop_body_discipline.py`` claims no host sync runs on
every step of ``_execute_training_loop``'s loop. Each banned call and each shape it can take
is planted in a synthetic loop and must be reported ungated; each gate shape is planted and
must be reported *with its gate*, so a green plant still proves the call was seen.
"""

from __future__ import annotations

import pytest

from tests.architecture import _loop_body_syncs as mod
from tests.architecture import test_training_loop_discipline as strategy_gate
from tests.architecture._fitness_lib import grown_measurements
from tests.architecture._loop_body_syncs import Scope, baseline_entries, scan_loop_body_syncs

pytestmark = pytest.mark.architecture

# Assembled: tests/conftest.py marks a test ``gpu`` when the literal appears in its source.
_EMPTY_CACHE = "torch.cuda." + "empty_cache()"


def _loop(body: str, prelude: str = "", helpers: str = "") -> str:
    lines = "\n".join("        " + ln for ln in body.strip("\n").splitlines())
    return (
        f"import torch\n{prelude}\n{helpers}\n"
        "def _execute_training_loop(pbar, loss, xs, flags):\n"
        "    setup = loss.item()\n"  # before the loop: setup may sync freely
        f"    for iteration in pbar:\n{lines}\n"
    )


def _scan(src: str):
    return scan_loop_body_syncs(src, "plant.py")


def _ungated(src: str) -> list[str]:
    return [f.call for f in _scan(src) if f.gate is None]


_RED = {
    "item": ("x = loss.item()", "", "item()"),
    "cpu": ("x = loss.cpu()", "", "cpu()"),
    "numpy": ("x = loss.numpy()", "", "numpy()"),
    "tolist": ("x = loss.tolist()", "", "tolist()"),
    "empty_cache_attribute": (_EMPTY_CACHE, "", "empty_cache()"),
    "empty_cache_aliased_from_import": (
        "_ec()",
        "from torch.cuda import empty_cache as _ec",
        "empty_cache()",
    ),
    "empty_cache_module_alias": ("tc.empty_cache()", "import torch.cuda as tc", "empty_cache()"),
    "string_built": ('x = getattr(loss, "item")()', "", "getattr('item')()"),
    "to_cpu_positional": ('x = loss.to("cpu")', "", "to(cpu)"),
    "to_cpu_keyword": ('x = loss.to(device="cpu")', "", "to(cpu)"),
    "float_cast": ("x = float(loss)", "", "float(<expr>)"),
    "bool_cast": ("x = bool(loss > 0)", "", "bool(<expr>)"),
    "int_cast": ("x = int(loss.sum())", "", "int(<expr>)"),
    "attribute_chain_is_one_transfer": ("x = state.loss.detach().cpu().numpy()", "", "numpy()"),
    "in_comprehension": ("x = [v.item() for v in xs]", "", "item()"),
    "in_lambda": ("pbar.set_postfix(lambda: loss.item())", "", "item()"),
    "truth_forced_if": ("if flags.any():\n    pass", "", "if any()"),
    "indented_in_with_and_try": (
        "with ctx:\n    try:\n        x = loss.item()\n    finally:\n        pass",
        "",
        "item()",
    ),
    "not_gate": ("if not is_sanity_check:\n    x = loss.item()", "", "item()"),
    "else_of_gate": ("if is_sanity_check:\n    pass\nelse:\n    x = loss.item()", "", "item()"),
    "or_with_a_non_gate": ("if is_sanity_check or verbose:\n    x = loss.item()", "", "item()"),
    "non_gate_name": ("if logging_service:\n    x = loss.item()", "", "item()"),
    "block_ending_in_continue": ("if bad:\n    x = loss.item()\n    continue", "", "item()"),
    "except_handler_that_recovers": (
        "try:\n    step()\nexcept Exception:\n    x = loss.item()",
        "",
        "item()",
    ),
    "break_of_an_inner_for": (
        'for k, v in d.items():\n    if k == "loss":\n        x = v.item()\n        break',
        "",
        "item()",
    ),
    "break_of_an_inner_while": (
        "while more:\n    if found:\n        x = loss.item()\n        break",
        "",
        "item()",
    ),
    "function_local_import": (
        "from torch.cuda import empty_cache as _ec\n_ec()",
        "",
        "empty_cache()",
    ),
}


@pytest.mark.parametrize("shape", sorted(_RED))
def test_planted_ungated_sync_is_reported(shape: str) -> None:
    body, prelude, call = _RED[shape]
    assert _ungated(_loop(body, prelude)) == [call]


_GATED = {
    "sanity_mode": ("if is_sanity_check:\n    x = loss.item()", "sanity-mode"),
    "log_interval_modulo": (
        "if iteration % log_interval == 0:\n    x = loss.item()",
        "iteration-interval",
    ),
    "log_gate_or_first_or_last": (
        "if iteration % k == 0 or is_first_iteration or is_last_iteration:\n    x = loss.item()",
        "iteration-interval",
    ),
    "and_with_one_gate": (
        "if budget is not None and time_for_eval:\n    x = loss.item()",
        "eval-interval",
    ),
    "terminal_break": ("if verdict is not None:\n    x = loss.item()\n    break", "end-of-run"),
    "terminal_raise_in_fstring": (
        'if bad:\n    raise RuntimeError(f"{float(loss)}")',
        "end-of-run",
    ),
    "except_handler_that_raises": (
        "try:\n    step()\nexcept Exception:\n    x = loss.item()\n    raise",
        "end-of-run",
    ),
    "terminal_else": ("if ok:\n    pass\nelse:\n    x = loss.item()\n    break", "end-of-run"),
}


@pytest.mark.parametrize("shape", sorted(_GATED))
def test_planted_gated_sync_is_seen_and_allowed(shape: str) -> None:
    body, gate = _GATED[shape]
    assert [(f.call, f.gate) for f in _scan(_loop(body))] in (
        [("item()", gate)],
        [("float(<expr>)", gate)],
    )


def test_emptying_the_gate_names_makes_the_gated_plant_red(monkeypatch) -> None:
    monkeypatch.setattr(mod, "GATE_NAMES", {})
    assert _ungated(_loop(_GATED["sanity_mode"][0])) == ["item()"]


def test_emptying_the_iteration_names_makes_the_modulo_plant_red(monkeypatch) -> None:
    monkeypatch.setattr(mod, "ITERATION_NAMES", frozenset())
    assert _ungated(_loop(_GATED["log_interval_modulo"][0])) == ["item()"]


def test_the_banned_vocabulary_is_the_strategy_gates_own(monkeypatch) -> None:
    """One definition of the rule: the scanner holds the strategy gate's objects, and reads them."""
    assert mod.BANNED_ATTRS is strategy_gate.BANNED_ATTRS
    assert mod._forced_sync_in_test is strategy_gate._forced_sync_in_test
    monkeypatch.setattr(mod, "BANNED_ATTRS", frozenset())
    assert _ungated(_loop("x = loss.item()")) == []


_HELPER = "def _helper(x):\n    return x.item()\n"


def test_a_module_helper_called_per_step_is_followed() -> None:
    src = _loop("_helper(loss)", helpers=_HELPER)
    found = _scan(src)
    assert [(f.scope, f.call, f.gate) for f in found] == [("_helper", "item()", None)]
    site = src.splitlines().index("        _helper(loss)") + 1
    assert found[0].via == (f"_execute_training_loop:{site}",)


def test_a_helper_two_calls_deep_is_followed() -> None:
    helpers = _HELPER + "def _outer(x):\n    return _helper(x)\n"
    assert _ungated(_loop("_outer(loss)", helpers=helpers)) == ["item()"]


def test_a_function_nested_in_the_scope_function_is_followed() -> None:
    src = (
        "def _execute_training_loop(pbar, loss):\n"
        "    def _h(x):\n        return x.item()\n"
        "    for iteration in pbar:\n        _h(loss)\n"
    )
    assert _ungated(src) == ["item()"]


def test_the_planned_split_stays_audited_before_the_scope_list_changes() -> None:
    """The loop body moved into ``_run_iteration``: still red, through the helper."""
    helpers = "def _run_iteration(it, loss):\n    return loss.item()\n"
    assert _ungated(_loop("_run_iteration(iteration, loss)", helpers=helpers)) == ["item()"]


def test_a_helper_reached_from_a_gated_site_is_gated() -> None:
    found = _scan(_loop("if is_sanity_check:\n    _helper(loss)", helpers=_HELPER))
    assert [(f.scope, f.gate) for f in found] == [("_helper", "sanity-mode")]


def test_ungated_at_any_call_site_wins() -> None:
    body = "if is_sanity_check:\n    _helper(loss)\n_helper(loss)"
    assert _ungated(_loop(body, helpers=_HELPER)) == ["item()"]


def test_break_of_an_inner_loop_in_a_helper_is_not_end_of_run() -> None:
    helpers = "def _h(d):\n    for k, v in d.items():\n        if k:\n            x = v.item()\n            break\n"
    assert _ungated(_loop("_h(d)", helpers=helpers)) == ["item()"]


def test_return_ends_the_run_only_in_the_region_not_in_a_helper() -> None:
    helpers = "def _h(x, c):\n    if c:\n        v = x.item()\n        return v\n    return 0\n"
    assert _ungated(_loop("_h(loss, c)", helpers=helpers)) == ["item()"]


def test_float_in_the_else_of_an_isinstance_tensor_guard_is_host() -> None:
    body = "x = loss.item() if isinstance(loss, torch.Tensor) else float(loss)"
    assert _ungated(_loop(body)) == ["item()"]


_GREEN = {
    "docstring_mention": '"""never call .item() here"""',
    "constant_cast": "x = float(1.0)",
    "to_a_device_variable": "x = loss.to(device)",
    "builtin_any_over_generator": "if any(k in d for k in ks):\n    pass",
    "uncalled_helper_with_a_sync": "pass",
}


@pytest.mark.parametrize("shape", sorted(_GREEN))
def test_compliant_code_stays_green(shape: str) -> None:
    assert _scan(_loop(_GREEN[shape], helpers=_HELPER)) == []


def test_setup_before_the_loop_is_not_scanned() -> None:
    assert _scan(_loop("pass")) == []  # _loop puts `setup = loss.item()` before the for


@pytest.mark.parametrize(
    "src",
    [
        "def _execute_training_loop(p):\n    pass\n",  # no loop
        "def _execute_training_loop(p):\n    for iteration in p:\n        pass\n"
        "    for iteration in p:\n        pass\n",  # two loops
        "def other():\n    pass\n",  # the scope function is gone
    ],
)
def test_a_scope_that_does_not_resolve_to_one_loop_raises(src: str) -> None:
    with pytest.raises(LookupError):
        _scan(src)


def test_a_whole_function_scope_after_the_split() -> None:
    src = "def _run_training_iteration(loss):\n    return loss.item()\n"
    found = scan_loop_body_syncs(src, "plant.py", (Scope("_run_training_iteration", None),))
    assert [f.call for f in found] == ["item()"]


def test_an_unparseable_file_raises_rather_than_scanning_nothing() -> None:
    with pytest.raises(SyntaxError):
        _scan("def _execute_training_loop(:\n")


def test_baseline_counts_ungated_sites_and_growth_is_caught() -> None:
    found = _scan(
        _loop("a = loss.item()\nb = loss.item()\nif is_sanity_check:\n    c = loss.item()")
    )
    entries = baseline_entries(found, "f.py")
    assert entries == {"f.py::_execute_training_loop::item() (2 sites)"}
    recorded = {"f.py::_execute_training_loop::item()  # 1 sites"}
    assert grown_measurements(recorded, entries) == {"f.py::_execute_training_loop::item()": (1, 2)}


def test_a_sync_planted_in_the_real_loop_body_goes_red() -> None:
    """The real file, one ungated ``.item()`` added at the top of the loop body."""
    from tests.architecture._fitness_lib import SRC_ROOT
    from tests.architecture._loop_plant import plant_first_in_loop

    src = (SRC_ROOT / "pipelines" / "training" / "loop" / "execute.py").read_text(encoding="utf-8")
    planted = plant_first_in_loop(src, "_planted = loss.item()")
    assert baseline_entries(scan_loop_body_syncs(src, "t.py"), "t.py") == set()
    assert baseline_entries(scan_loop_body_syncs(planted, "t.py"), "t.py") == {
        "t.py::_execute_training_loop::item() (1 sites)"
    }
