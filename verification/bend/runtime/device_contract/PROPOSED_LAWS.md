# Proposed laws: rank device, process-group backend, CUDA index range

Status: **applied 2026-11-29** on the owner's instruction: the law blocks below are now in the
three `LAWS.bend` files and their proofs pass `--verdict`. The Scope text there is corrected to say
that `resolve_torch_device` enforces the device count (#4574) and that #4597 settled owner
decisions 3 to 5 below. What remains open: the proofs for those decisions (see the two sibling files).
Each block below is the exact text that `bend PROOF.bend --verdict` accepted (`ALL PROOFS CHECK`)
in a scratch copy outside the repository, on 2026-11-29, with Bend 2.0.40. Code base: the
`feat/distributed-device-v3` stack (`_rank_device`, the device-native
`resolve_distributed_backend`), which is not yet on `dev`.

Placement follows Article 9 (one production function per law set; no new set under `runtime/`):

| Law | Function | Where | Text |
|---|---|---|---|
| A. `cuda_index_out_of_range_refuses` (+ liveness, refinement) | `resolve_compute_device` | amendment to `runtime/device_contract/LAWS.bend` | this file |
| B. `rank_device_follows_run_device` (+ 4) | `pipelines.distributed._rank_device` | new set `wire/rank_device/LAWS.bend` | `verification/bend/wire/rank_device/PROPOSED_LAWS.md` |
| C. `device_tied_backend_needs_matching_device` (+ 8) | `resolve_distributed_backend` | new set `dispatch/process_group_backend/LAWS.bend` | `verification/bend/dispatch/process_group_backend/PROPOSED_LAWS.md` |

The three files are one proposal; the owner decisions for all three are at the end of this one.

Sets B and C have their `model.bend`, `PROOF.bend`, plants and differential committed and are listed
in `_AWAITING_SIGNOFF` (`tests/verification/bend/test_bend_proofs.py`). When a `LAWS.bend` below is
added, remove its set from that list. Set A's model extension (`Index`, `has_index`, `index_ok`,
`decide_indexed`) is appended to `device_contract/model.bend`; its proof and plants are paste
blocks here, because the signed `PROOF.bend` cannot name a law its `LAWS.bend` lacks.

---

## A. `runtime/device_contract`: amendment

### A.1 Scope paragraph: replace the current `# Scope:` paragraph with

Rationale: Article 13. Without this the header over-claims, because no Python implements the
device count yet.

```
# Scope: proved of `resolve_compute_device` (core/compute_device.py), safety and
# liveness, with `model_is_spec` equating the model to `spec_decide` on every input.
# The count-aware laws (`cuda_index_out_of_range_refuses`, `cuda_index_in_range_runs`,
# `indexed_is_spec`) are proved of `decide_indexed`, a model extension that takes the
# CUDA device count as an input. `resolve_compute_device` does not implement it yet: it
# takes `cuda_available` only, so `tests/verification/bend/test_bend_device_index.py`
# agrees with Python on every index the host has and records `cuda:N` at or past the
# count as a strict xfail. That heavy code reaches this function at all, rather than
# choosing `"cuda" if torch.cuda.is_available() else "cpu"` beside it, is not a Bend law:
# it is the ratchet tests/architecture/test_device_resolved_through_compute_device.py,
# whose baseline (tests/architecture/baselines/device_fallback.txt) lists the sites left.
```

### A.2 Append to `LAWS.bend` (after `law model_is_spec`)

One line of rationale per law:
- `cuda_index_out_of_range_refuses`: an explicit `cuda:N` naming a device the host does not have
  must refuse at resolution, not at the first kernel launch (non-negotiable 3, Article 6).
- `cuda_index_in_range_runs`: liveness, so the index check cannot be met by refusing every index.
- `indexed_is_spec`: the refinement law for the extension. Its proof uses `model_is_spec`, so,
  like `model_is_spec`, it is not the target of a plant.

```

# n < count, recursing on n.
def spec_lt(a: Nat, b: Nat) -> Bool:
  match a:
    case 0n:
      match b:
        case 0n:
          False{}
        case 1n+q:
          True{}
    case 1n+p:
      match b:
        case 0n:
          False{}
        case 1n+q:
          spec_lt(p, q)

# An explicit cuda:N must name a device the host has; nothing else reads the count.
def spec_index_ok(s: M.Spec, at: M.Index, count: Nat) -> Bool:
  match s:
    case M.Cuda{}:
      match at:
        case M.At{+n}:
          spec_lt(n, count)
        case M.NoIndex{}:
          True{}
    case M.Auto{}:
      True{}
    case M.Cpu{}:
      True{}
    case M.CudaBadIndex{}:
      True{}
    case M.Mps{}:
      True{}
    case M.BadSpec{}:
      True{}

def spec_gate(ok: Bool, +d: M.Dev) -> M.Dev:
  match ok:
    case True{}:
      d
    case False{}:
      M.Refused{}

# An explicit cuda:N at or past the CUDA device count refuses, on any host and env.
law cuda_index_out_of_range_refuses:
  for count: Nat
  for n: Nat
  for h: Bool
  for cuda: Bool
  for mps: Bool
  for e: M.Env
  {M.decide_indexed(M.Cuda{}, M.At{Nat.add(count, n)}, h, cuda, mps, count, e) == M.Refused{} : M.Dev}

# Liveness: an explicit cuda:N below the device count runs on CUDA.
law cuda_index_in_range_runs:
  for n: Nat
  for k: Nat
  for h: Bool
  for mps: Bool
  for e: M.Env
  {M.decide_indexed(M.Cuda{}, M.At{n}, h, True{}, mps, Nat.add(n, 1n+k), e) == valid_or_refused(e, M.OnCuda{}) : M.Dev}

# The count-aware model is the policy gated by the index check, on every input.
law indexed_is_spec:
  for +e: M.Env
  for +s: M.Spec
  for +at: M.Index
  for +h: Bool
  for +cuda: Bool
  for +mps: Bool
  for +count: Nat
  {M.decide_indexed(s, at, h, cuda, mps, count, e) == spec_gate(spec_index_ok(s, at, count), spec_decide(e, s, h, cuda, mps)) : M.Dev}
```

### A.3 Append to `PROOF.bend`

```

# has_index(count, count + n) is False: induction on the count.
def past(count: Nat, n: Nat) -> {M.has_index(count, Nat.add(count, n)) == False{} : Bool}:
  match count:
    case 0n:
      match n:
        case 0n:
          {==}
        case 1n+m:
          {==}
    case 1n+c:
      past(c, n)

def Laws.cuda_index_out_of_range_refuses(count, n, h, cuda, mps, e):
  %Equal.sym(Bool, M.has_index(count, Nat.add(count, n)), False{}, past(count, n)) : {M.when(_, M.decide(M.Cuda{}, h, cuda, mps, e), M.Refused{}) == M.Refused{} : M.Dev}
  {==}

# has_index(n + 1 + k, n) is True: induction on n.
def inside(n: Nat, k: Nat) -> {M.has_index(Nat.add(n, 1n+k), n) == True{} : Bool}:
  match n:
    case 0n:
      {==}
    case 1n+p:
      inside(p, k)

def cuda_runs(e: M.Env, h: Bool, mps: Bool) -> {M.decide(M.Cuda{}, h, True{}, mps, e) == Laws.valid_or_refused(e, M.OnCuda{}) : M.Dev}:
  match e:
    case M.EnvTrue{}:
      {==}
    case M.EnvFalse{}:
      {==}
    case M.EnvBad{}:
      {==}

def Laws.cuda_index_in_range_runs(n, k, h, mps, e):
  %Equal.sym(Bool, M.has_index(Nat.add(n, 1n+k), n), True{}, inside(n, k)) : {M.when(_, M.decide(M.Cuda{}, h, True{}, mps, e), M.Refused{}) == Laws.valid_or_refused(e, M.OnCuda{}) : M.Dev}
  cuda_runs(e, h, mps)

def lt_is(n: Nat, count: Nat) -> {M.has_index(count, n) == Laws.spec_lt(n, count) : Bool}:
  match n:
    case 0n:
      match count:
        case 0n:
          {==}
        case 1n+c:
          {==}
    case 1n+m:
      match count:
        case 0n:
          {==}
        case 1n+c:
          lt_is(m, c)

def ok_is(s: M.Spec, at: M.Index, count: Nat) -> {M.index_ok(s, at, count) == Laws.spec_index_ok(s, at, count) : Bool}:
  match s:
    case M.Cuda{}:
      match at:
        case M.NoIndex{}:
          {==}
        case M.At{n}:
          lt_is(n, count)
    case M.Auto{}:
      {==}
    case M.Cpu{}:
      {==}
    case M.CudaBadIndex{}:
      {==}
    case M.Mps{}:
      {==}
    case M.BadSpec{}:
      {==}

def gate_is(b: Bool, d: M.Dev) -> {M.when(b, d, M.Refused{}) == Laws.spec_gate(b, d) : M.Dev}:
  match b:
    case True{}:
      {==}
    case False{}:
      {==}

def Laws.indexed_is_spec(e, s, at, h, cuda, mps, count):
  %Equal.sym(Bool, M.index_ok(s, at, count), Laws.spec_index_ok(s, at, count), ok_is(s, at, count)) : {M.when(_, M.decide(s, h, cuda, mps, e), M.Refused{}) == Laws.spec_gate(Laws.spec_index_ok(s, at, count), Laws.spec_decide(e, s, h, cuda, mps)) : M.Dev}
  %Equal.sym(M.Dev, M.decide(s, h, cuda, mps, e), Laws.spec_decide(e, s, h, cuda, mps), Laws.model_is_spec(e, s, h, cuda, mps)) : {M.when(Laws.spec_index_ok(s, at, count), _, M.Refused{}) == Laws.spec_gate(Laws.spec_index_ok(s, at, count), Laws.spec_decide(e, s, h, cuda, mps)) : M.Dev}
  gate_is(Laws.spec_index_ok(s, at, count), Laws.spec_decide(e, s, h, cuda, mps))
```

### A.4 Add to `MODEL` in `tests/verification/bend/device_contract_mutants.py`

Each was checked in the scratch copy: it applies exactly once to `model.bend`, and it fails inside
its named law alone (that law plus only its own lemmas, with `model_is_spec` removed).

```python
    "index_off_by_one": (
        "cuda_index_out_of_range_refuses",
        "  match count:\n    case 0n:\n      False{}",
        "  match count:\n    case 0n:\n      match n:\n        case 0n:\n          True{}\n"
        "        case 1n+m:\n          False{}",
    ),
    "index_never_checked": (
        "cuda_index_out_of_range_refuses",
        "        case At{+n}:\n          has_index(count, n)",
        "        case At{+n}:\n          True{}",
    ),
    "in_range_index_refused": (
        "cuda_index_in_range_runs",
        "        case 0n:\n          True{}\n        case 1n+m:\n          has_index(c, m)",
        "        case 0n:\n          False{}\n        case 1n+m:\n          has_index(c, m)",
    ),
```

---

## Owner decisions this proposal does not make

1. **Placement.** The brief asked for all three laws under `runtime/device_contract`. Article 9 puts
   B and C in their own sets. If you prefer one set, say so, and the models and proofs move.
2. **`cuda:N` against the device count (A).** No Python implements it. The fix would be
   `resolve_compute_device(..., cuda_device_count=...)`, fed by
   `backend_for("cuda").device_count()` in `resolve_torch_device`. That is a behaviour change: an
   arm with `device: cuda:N` on a smaller node starts refusing.
3. **Indexed run device under torchrun (B).** `_rank_device("cuda:1", local_rank)` ignores the `1`
   and binds `cuda:<local_rank>`. Should an indexed run device refuse under a multi-rank launch,
   or is "the local rank wins" intended?
4. **Case of backend names (C).** `resolve_distributed_backend` compares names exactly, so `GLOO`
   and `NCCL` on CUDA refuse, while `runs_on_device` lower-cases them. Should a backend name be
   normalised once, or should a non-lower-case name refuse as unknown?
5. **A declared backend with no device (C).** It is accepted unchecked, so `ucc` or a typo reaches
   `init_process_group`. Should an unknown name refuse even without a device?
