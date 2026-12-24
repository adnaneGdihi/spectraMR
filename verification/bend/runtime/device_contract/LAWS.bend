import Base
import ./model.bend as M

# Intent for the accelerated-run contract (non-negotiable 9b), stated independently of
# model.bend. A heavy pipeline runs on an accelerator or refuses; CPU is reached only
# when the user dictates it (device: cpu, or the FORCE_CPU opt-in when no accelerator
# exists). An explicit accelerator request is never relaxed to CPU, an unrecognised
# request refuses, and FORCE_CPU permits CPU without forcing it. The contract is also
# live: an accelerator that is present and requested (or found by auto) is used, and
# FORCE_CPU on a host with none does run on CPU. Owned by a human.
#
# Scope: proved of `resolve_compute_device` (core/compute_device.py), safety and
# liveness, with `model_is_spec` equating the model to `spec_decide` on every input.
# The count-aware laws (`cuda_index_out_of_range_refuses`, `cuda_index_in_range_runs`,
# `indexed_is_spec`) are proved of `decide_indexed`, a model extension that takes the
# CUDA device count as an input. `resolve_compute_device` itself takes `cuda_available`
# only; the count is enforced one layer out, by `resolve_torch_device`
# (core/compute_device.py), which refuses `cuda:N` at or past the device count (#4574).
# `tests/verification/bend/test_bend_device_index.py` agrees with the pure function on
# every index the host has and records `cuda:N` at or past the count as a strict xfail.
# That heavy code reaches this function at all, rather than choosing
# `"cuda" if torch.cuda.is_available() else "cpu"` beside it, is not a Bend law: it is
# the ratchet tests/architecture/test_device_resolved_through_compute_device.py, whose
# baseline (tests/architecture/baselines/device_fallback.txt) lists the sites left.

def heavy_cpu_ok(d: M.Dev) -> Bool:
  match d:
    case M.OnCpu{+o}:
      o
    case M.OnCuda{}:
      True{}
    case M.OnMps{}:
      True{}
    case M.Refused{}:
      True{}

def not_cpu(d: M.Dev) -> Bool:
  match d:
    case M.OnCpu{+o}:
      False{}
    case M.OnCuda{}:
      True{}
    case M.OnMps{}:
      True{}
    case M.Refused{}:
      True{}

# A heavy pipeline never lands on CPU unless the user opted in.
law no_silent_cpu_on_heavy:
  for e: M.Env
  for s: M.Spec
  for cuda: Bool
  for mps: Bool
  {heavy_cpu_ok(M.decide(s, True{}, cuda, mps, e)) == True{} : Bool}

# An explicit cuda request never becomes a CPU run, on any host, under any FORCE_CPU.
law explicit_cuda_never_cpu:
  for h: Bool
  for cuda: Bool
  for mps: Bool
  for e: M.Env
  {not_cpu(M.decide(M.Cuda{}, h, cuda, mps, e)) == True{} : Bool}

# An explicit mps request never becomes a CPU run either.
law explicit_mps_never_cpu:
  for h: Bool
  for cuda: Bool
  for mps: Bool
  for e: M.Env
  {not_cpu(M.decide(M.Mps{}, h, cuda, mps, e)) == True{} : Bool}

# An unrecognised FORCE_CPU value refuses, whatever was requested.
law bad_env_refuses:
  for s: M.Spec
  for h: Bool
  for cuda: Bool
  for mps: Bool
  {M.decide(s, h, cuda, mps, M.EnvBad{}) == M.Refused{} : M.Dev}

# An unrecognised device spec refuses rather than defaulting.
law unknown_spec_refuses:
  for h: Bool
  for cuda: Bool
  for mps: Bool
  for e: M.Env
  {M.decide(M.BadSpec{}, h, cuda, mps, e) == M.Refused{} : M.Dev}

# A malformed cuda index refuses rather than resolving to device 0.
law bad_cuda_index_refuses:
  for h: Bool
  for cuda: Bool
  for mps: Bool
  for e: M.Env
  {M.decide(M.CudaBadIndex{}, h, cuda, mps, e) == M.Refused{} : M.Dev}

# device: cpu is honoured and recorded as the user's choice.
law cpu_request_is_honoured:
  for h: Bool
  for cuda: Bool
  for mps: Bool
  {M.decide(M.Cpu{}, h, cuda, mps, M.EnvFalse{}) == M.OnCpu{True{}} : M.Dev}

# FORCE_CPU permits CPU; it does not force it when CUDA is present.
law force_cpu_permits_not_forces:
  for h: Bool
  for mps: Bool
  {M.decide(M.Auto{}, h, True{}, mps, M.EnvTrue{}) == M.OnCuda{} : M.Dev}

# The independent statement of the whole policy. FORCE_CPU is read first: an
# unrecognised value refuses whatever was requested.
def spec_auto(cuda: Bool, mps: Bool, heavy: Bool, +f: Bool) -> M.Dev:
  match cuda:
    case True{}:
      M.OnCuda{}
    case False{}:
      match mps:
        case True{}:
          M.OnMps{}
        case False{}:
          match heavy:
            case True{}:
              match f:
                case True{}:
                  M.OnCpu{True{}}
                case False{}:
                  M.Refused{}
            case False{}:
              M.OnCpu{f}

def spec_valid(s: M.Spec, +heavy: Bool, +cuda: Bool, +mps: Bool, +f: Bool) -> M.Dev:
  match s:
    case M.Auto{}:
      spec_auto(cuda, mps, heavy, f)
    case M.Cpu{}:
      M.OnCpu{True{}}
    case M.Cuda{}:
      match cuda:
        case True{}:
          M.OnCuda{}
        case False{}:
          M.Refused{}
    case M.CudaBadIndex{}:
      M.Refused{}
    case M.Mps{}:
      match mps:
        case True{}:
          M.OnMps{}
        case False{}:
          M.Refused{}
    case M.BadSpec{}:
      M.Refused{}

def spec_decide(e: M.Env, s: M.Spec, +heavy: Bool, +cuda: Bool, +mps: Bool) -> M.Dev:
  match e:
    case M.EnvTrue{}:
      spec_valid(s, heavy, cuda, mps, True{})
    case M.EnvFalse{}:
      spec_valid(s, heavy, cuda, mps, False{})
    case M.EnvBad{}:
      M.Refused{}

# `d`, unless FORCE_CPU holds an unrecognised value (which refuses everything).
def valid_or_refused(e: M.Env, +d: M.Dev) -> M.Dev:
  match e:
    case M.EnvTrue{}:
      d
    case M.EnvFalse{}:
      d
    case M.EnvBad{}:
      M.Refused{}

# Liveness: auto uses CUDA when the host has it, heavy or not.
law auto_runs_on_cuda_when_present:
  for e: M.Env
  for h: Bool
  for mps: Bool
  {M.decide(M.Auto{}, h, True{}, mps, e) == valid_or_refused(e, M.OnCuda{}) : M.Dev}

# Liveness: auto uses MPS when the host has MPS and no CUDA.
law auto_runs_on_mps_without_cuda:
  for e: M.Env
  for h: Bool
  {M.decide(M.Auto{}, h, False{}, True{}, e) == valid_or_refused(e, M.OnMps{}) : M.Dev}

# Liveness: FORCE_CPU on a host with no accelerator runs on CPU, recorded as opted in.
law force_cpu_permits_cpu:
  for h: Bool
  {M.decide(M.Auto{}, h, False{}, False{}, M.EnvTrue{}) == M.OnCpu{True{}} : M.Dev}

# Liveness: an explicit cuda request on a host with CUDA runs on CUDA.
law explicit_cuda_runs_when_present:
  for e: M.Env
  for h: Bool
  for mps: Bool
  {M.decide(M.Cuda{}, h, True{}, mps, e) == valid_or_refused(e, M.OnCuda{}) : M.Dev}

# Liveness: an explicit mps request on a host with MPS runs on MPS.
law explicit_mps_runs_when_present:
  for e: M.Env
  for h: Bool
  for cuda: Bool
  {M.decide(M.Mps{}, h, cuda, True{}, e) == valid_or_refused(e, M.OnMps{}) : M.Dev}

# The model is the policy, on every input.
law model_is_spec:
  for e: M.Env
  for s: M.Spec
  for h: Bool
  for cuda: Bool
  for mps: Bool
  {M.decide(s, h, cuda, mps, e) == spec_decide(e, s, h, cuda, mps) : M.Dev}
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
