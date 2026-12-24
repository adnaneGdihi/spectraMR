"""Torch gets one intra-op thread per xdist worker, and the whole box serially (#945).

Torch sizes its thread pool from the HOST core count, not from its share of it.
Under ``-n 8`` on a 24-core machine that was 8 x 16 = 128 compute threads, which
cost a 62x wall-clock blowup *and* flipped six seeded
``loss after training < loss before`` assertions by changing reduction order
inside the matmuls. The failing subset varied run to run, so the reds could not
be baselined -- and while CI is disabled a baseline is the only gate there is.

Measured on an idle machine over the five affected strategy files (79 tests):

===============  ===================  =========
run              before               after
===============  ===================  =========
serial           79 passed / 6.7 s    unchanged
``-n 8``         5 FAILED / 412.1 s   79 passed / 14.4 s
===============  ===================  =========

This test pins the *mechanism*, not the symptom: asserting on the six
convergence tests directly would be asserting on a coin-flip.
"""

import os

import torch


def _worker_share() -> tuple[int, str]:
    """The per-worker thread count, and where it came from.

    A launcher that exported ``OMP_NUM_THREADS`` sized the job and owns the count (the CPU
    array exports 1 per worker). Otherwise each worker gets its share of the CPUs this
    process may run on: ``os.cpu_count()`` is the host's, 48 on a node whose job holds 4.
    """
    workers = _workers()
    if os.environ.get("OMP_NUM_THREADS"):
        return int(os.environ["OMP_NUM_THREADS"]), "OMP_NUM_THREADS"
    usable = _usable_cores()
    return max(1, usable // workers), f"{usable} usable cores / {workers} workers"


def _workers() -> int:
    return max(1, int(os.environ.get("PYTEST_XDIST_WORKER_COUNT") or 1))


def _usable_cores() -> int:
    if hasattr(os, "sched_getaffinity"):  # absent on macOS
        return len(os.sched_getaffinity(0))
    return os.cpu_count() or 1


def test_torch_threads_match_the_execution_mode():
    """One thread inside a worker; unconstrained in a serial session.

    ``PYTEST_XDIST_WORKER`` is set by ``pytest-xdist`` in each worker process
    and absent in a serial run, so this single test covers both directions --
    whichever way the suite is invoked, one branch is live. Both branches are
    exercised in CI, which runs serially in ``pr-required.yml`` and
    ``-n auto --dist loadfile`` in ``pr-advisory.yml``.
    """
    worker = os.environ.get("PYTEST_XDIST_WORKER")
    threads = torch.get_num_threads()

    if worker:
        expected, source = _worker_share()
        assert threads == expected, (
            f"xdist worker {worker} has {threads} torch threads, expected "
            f"{expected} ({source}). Each "
            "worker sizes its pool from the HOST core count unless told "
            "otherwise, so N workers oversubscribe by N-fold -- see "
            "tests/conftest.py"
        )
    elif os.environ.get("OMP_NUM_THREADS"):
        # A launcher that sized the job (the CPU array exports OMP_NUM_THREADS) owns the count.
        assert threads == int(os.environ["OMP_NUM_THREADS"]), (
            f"a serial session has {threads} thread(s), not the OMP_NUM_THREADS it was given"
        )
    else:
        assert threads > 1, (
            f"a serial session was pinned to {threads} thread(s). The pin is "
            "meant to apply only under xdist; serially the suite should use "
            "the whole machine"
        )


def test_the_thread_env_is_pinned_too_under_xdist():
    """The env vars matter for libraries that read them at import, not just torch.

    ``torch.set_num_threads`` covers torch's own pool. ``OMP_NUM_THREADS`` /
    ``MKL_NUM_THREADS`` are what BLAS backends and any subprocess consult, and
    they are read once -- so they are set alongside rather than instead.
    """
    if not os.environ.get("PYTEST_XDIST_WORKER"):
        return  # serial session: nothing is pinned, by design

    omp = os.environ.get("OMP_NUM_THREADS")
    assert omp and os.environ.get("MKL_NUM_THREADS") == omp, "OMP and MKL pins disagree"
    # The invariant #945 protects: the workers together do not oversubscribe the CPUs they hold.
    workers = _workers()
    assert int(omp) * workers <= max(workers, _usable_cores()), (
        f"{workers} workers x {omp} threads oversubscribe {_usable_cores()} usable cores"
    )
