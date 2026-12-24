"""The loaders of ``data.multi_domain``: spectramr_io's ``MultiDomainLoader`` per balancing
strategy, and the per-site ``ChainedDomainLoader``.

Weighted round-robin is the only strategy that can oversample a domain; the composite strategies
(``stratified``/``concat``/``domain_labelled``) refuse non-uniform weights instead of storing and
ignoring them, and ``federated_blocks`` weighs clients by sample count.
"""

from __future__ import annotations

from collections import Counter

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from spectramr.data.builders.multi_domain_loaders import build_balancer, chained_domain_loader


class _FakeLoader:
    """Yields ``n`` unique-labelled batches."""

    def __init__(self, name: str, n: int) -> None:
        self._name, self._n = name, n

    def __iter__(self):
        return iter([f"{self._name}:{i}" for i in range(self._n)])

    def __len__(self) -> int:
        return self._n


class _DictLoader:
    """Yields ``n`` collated dict batches of ``bs`` samples filled with ``value``."""

    def __init__(self, value: float, n: int, bs: int = 2, extra: str | None = None) -> None:
        self._value, self._n, self._bs, self._extra = value, n, bs, extra

    def __iter__(self):
        for i in range(self._n):
            batch = {
                "input": torch.full((self._bs, 1, 4, 4), self._value),
                "meta": {"step": torch.full((self._bs,), float(i)), "path": ["p"] * self._bs},
            }
            if self._extra:
                batch[self._extra] = torch.zeros(self._bs)
            yield batch

    def __len__(self) -> int:
        return self._n


class _Dicts(torch.utils.data.Dataset):
    def __init__(self, n: int) -> None:
        self.n = n

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, i: int) -> dict:
        return {"input": torch.tensor([float(i)]), "target": torch.tensor([float(i)])}


def _loaders(**sizes: int) -> dict[str, DataLoader]:
    return {k: DataLoader(_Dicts(n), batch_size=2) for k, n in sizes.items()}


def _fakes(**sizes: int) -> dict[str, _FakeLoader]:
    return {k: _FakeLoader(k, n) for k, n in sizes.items()}


# ── round_robin ──────────────────────────────────────────────────────────────


def test_round_robin_alternates_and_tags_each_step() -> None:
    balancer = build_balancer(_fakes(src=2, tgt=2))
    items = list(balancer)
    assert [it["domain"] for it in items] == ["src", "tgt", "src", "tgt"]
    assert items[0] == {"domain": "src", "batch": "src:0"}
    assert balancer.strategy == "round_robin" and not balancer.per_domain_validation


def test_round_robin_epoch_is_longest_loader_times_cycle_and_cycles_shorter() -> None:
    balancer = build_balancer(_fakes(src=4, tgt=1))
    items = list(balancer)
    assert len(balancer) == len(items) == 8
    assert [it["batch"] for it in items if it["domain"] == "tgt"] == ["tgt:0"] * 4


def test_round_robin_weights_oversample_interleaved() -> None:
    balancer = build_balancer(_fakes(source=4, target=4), weights={"source": 1.0, "target": 3.0})
    counts = Counter(step["domain"] for step in balancer)
    assert counts["target"] == 3 * counts["source"]
    assert len(balancer) == sum(counts.values())
    assert list(balancer.schedule) == ["source", "target", "target", "target"]


def test_round_robin_handles_three_domains() -> None:
    balancer = build_balancer(_fakes(a=1, b=1, c=1))
    assert [item["domain"] for item in balancer] == ["a", "b", "c"]


# ── stratified / concat ─────────────────────────────────────────────────────


@pytest.mark.parametrize("strategy", ["stratified", "concat"])
def test_composite_steps_hold_every_domain_for_the_shortest_loader(strategy: str) -> None:
    balancer = build_balancer(_fakes(a=4, b=2, c=3), strategy)
    items = list(balancer)
    assert len(balancer) == len(items) == 2
    assert items[1] == {"a": "a:1", "b": "b:1", "c": "c:1"}


@pytest.mark.parametrize("strategy", ["stratified", "concat"])
def test_composite_refuses_non_uniform_weights(strategy: str) -> None:
    with pytest.raises(NotImplementedError, match="differentially oversample"):
        build_balancer(_fakes(s=3, t=3), strategy, weights={"s": 1.0, "t": 3.0})
    assert build_balancer(_fakes(s=3, t=3), strategy, weights={"s": 2.0, "t": 2.0}).weights == {
        "s": 2.0,
        "t": 2.0,
    }


# ── domain_labelled ─────────────────────────────────────────────────────────


def test_domain_labelled_concatenates_and_labels_per_sample() -> None:
    balancer = build_balancer(
        {"synthetic": _DictLoader(1.0, 2, bs=2), "real": _DictLoader(-1.0, 2, bs=3)},
        strategy="domain_labelled",
    )
    batch = next(iter(balancer))
    assert batch["input"].shape == (5, 1, 4, 4)
    assert batch["domain_label"].dtype == torch.float32
    assert batch["domain_label"].tolist() == [1.0, 1.0, 0.0, 0.0, 0.0]
    assert batch["input"][:2].eq(1.0).all() and batch["input"][2:].eq(-1.0).all()
    assert batch["meta"]["step"].shape == (5,) and len(batch["meta"]["path"]) == 5


def test_domain_labelled_epoch_follows_the_source_and_cycles_the_target() -> None:
    balancer = build_balancer(
        {"synthetic": _DictLoader(1.0, 3), "real": _DictLoader(-1.0, 1)}, "domain_labelled"
    )
    assert len(balancer) == len(list(balancer)) == 3


def test_domain_labelled_refuses_mismatched_keys() -> None:
    balancer = build_balancer(
        {"synthetic": _DictLoader(1.0, 1, extra="marker"), "real": _DictLoader(-1.0, 1)},
        "domain_labelled",
    )
    with pytest.raises(ValueError, match="disagree"):
        next(iter(balancer))


def test_domain_labelled_needs_exactly_two_uniformly_weighted_domains() -> None:
    with pytest.raises(ValueError, match="exactly 2"):
        build_balancer({k: _DictLoader(0.0, 1) for k in "abc"}, "domain_labelled")
    with pytest.raises(NotImplementedError, match="non-uniform"):
        build_balancer(
            {k: _DictLoader(0.0, 1) for k in "ab"}, "domain_labelled", weights={"a": 1, "b": 3}
        )


def test_schema_rejects_domain_labelled_with_three_domains() -> None:
    from spectramr.config.schemas.data import MultiDomainConfigSchema

    domains = [{"name": n} for n in ("a", "b", "c")]
    with pytest.raises(ValueError, match="exactly 2"):
        MultiDomainConfigSchema(enabled=True, balancing="domain_labelled", domains=domains)
    ok = MultiDomainConfigSchema(enabled=True, balancing="domain_labelled", domains=domains[:2])
    assert ok.balancing == "domain_labelled"


# ── federated_blocks and per-site validation ────────────────────────────────


def test_each_client_runs_one_contiguous_block_per_round() -> None:
    bal = build_balancer(_loaders(a=4, b=6), "federated_blocks", None, 2)
    items = list(bal)
    assert [it["federated_client"] for it in items] == ["a"] * 4 + ["b"] * 6
    assert [it["federated_block_end"] for it in items].count(True) == 2
    assert items[3]["federated_block_end"] and items[9]["federated_block_end"]
    assert len(bal) == len(items) == 10
    assert bal.client_sizes() == {"a": 4, "b": 6}
    assert bal.local_epochs == 2 and bal.block_length("b") == 6
    assert "input" in items[0] and bal.per_domain_validation


def test_blocks_refuse_bad_inputs() -> None:
    with pytest.raises(ValueError, match="local_epochs"):
        build_balancer(_loaders(a=2, b=2), "federated_blocks", None, 0)
    tensors = {k: DataLoader(TensorDataset(torch.zeros(2, 1)), batch_size=1) for k in "ab"}
    with pytest.raises(TypeError, match="collated dict"):
        list(build_balancer(tensors, "federated_blocks", None, 1))


def test_local_epochs_and_weights_are_read_only_where_they_mean_something() -> None:
    with pytest.raises(ValueError, match="only 'federated_blocks' reads it"):
        build_balancer(_loaders(a=2, b=2), "round_robin", None, 2)
    with pytest.raises(ValueError, match="n_k"):
        build_balancer(_loaders(a=2, b=2), "federated_blocks", {"a": 1.0, "b": 3.0}, 1)
    with pytest.raises(ValueError, match="federated_config"):
        build_balancer(_loaders(a=2, b=2), "federated_blocks", None, None)
    with pytest.raises(AttributeError, match="client_sizes"):
        build_balancer(_loaders(a=2, b=2)).client_sizes()


def test_unknown_strategy_and_a_single_domain_raise() -> None:
    with pytest.raises(ValueError, match="Unknown balancing strategy"):
        build_balancer(_fakes(a=2, b=2), "random")
    with pytest.raises(ValueError, match="at least 2"):
        build_balancer(_fakes(only=2))


def test_chained_validation_announces_each_site_before_its_batches() -> None:
    chain = chained_domain_loader(_loaders(a=2, b=4))
    with pytest.raises(RuntimeError, match="on_site"):
        next(iter(chain))
    events: list = []
    chain.on_site = lambda name: events.append(("site", name))
    for _batch in chain:
        events.append(("batch", None))
    assert events == [
        ("site", "a"),
        ("batch", None),
        ("site", "b"),
        ("batch", None),
        ("batch", None),
    ]
    assert len(chain) == 3
