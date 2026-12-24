import Base

# core.compute_device.resolve_compute_device as a decision. Python supplies the
# classified spec, whether the pipeline is heavy, which accelerators the host has, and
# the classified FORCE_CPU value. FORCE_CPU is parsed before anything else, so an
# unrecognised value refuses whatever was requested.

type Spec is Data:
  Auto{}
  Cpu{}
  Cuda{}
  CudaBadIndex{}
  Mps{}
  BadSpec{}

type Env is Data:
  EnvTrue{}
  EnvFalse{}
  EnvBad{}

type Dev is Data:
  OnCpu{opt_in: Bool}
  OnCuda{}
  OnMps{}
  Refused{}

def env_ok(e: Env) -> Bool:
  match e:
    case EnvTrue{}:
      True{}
    case EnvFalse{}:
      True{}
    case EnvBad{}:
      False{}

def forced(e: Env) -> Bool:
  match e:
    case EnvTrue{}:
      True{}
    case EnvFalse{}:
      False{}
    case EnvBad{}:
      False{}

def when(b: Bool, +x: Dev, +y: Dev) -> Dev:
  match b:
    case True{}:
      x
    case False{}:
      y

# No accelerator: a heavy pipeline runs on CPU only with the FORCE_CPU opt-in.
def auto(heavy: Bool, cuda: Bool, mps: Bool, +force: Bool) -> Dev:
  when(cuda, OnCuda{}, when(mps, OnMps{}, when(heavy, when(force, OnCpu{True{}}, Refused{}), OnCpu{force})))

def by_spec(s: Spec, +heavy: Bool, +cuda: Bool, +mps: Bool, +force: Bool) -> Dev:
  match s:
    case Auto{}:
      auto(heavy, cuda, mps, force)
    case Cpu{}:
      OnCpu{True{}}
    case Cuda{}:
      when(cuda, OnCuda{}, Refused{})
    case CudaBadIndex{}:
      Refused{}
    case Mps{}:
      when(mps, OnMps{}, Refused{})
    case BadSpec{}:
      Refused{}

def decide(s: Spec, +heavy: Bool, +cuda: Bool, +mps: Bool, +e: Env) -> Dev:
  when(env_ok(e), by_spec(s, heavy, cuda, mps, forced(e)), Refused{})

# resolve_compute_device with the CUDA device count as an input: `cuda:N` names device N,
# which must be below the count. Python supplies the parsed index (none for a bare `cuda`)
# and the count; the rest of the decision is `decide` above, unchanged. Not yet implemented
# in Python: no caller passes a device count.

type Index is Data:
  NoIndex{}
  At{n: Nat}

# Whether a host with `count` CUDA devices has device n, by recursion on the count.
def has_index(count: Nat, n: Nat) -> Bool:
  match count:
    case 0n:
      False{}
    case 1n+c:
      match n:
        case 0n:
          True{}
        case 1n+m:
          has_index(c, m)

# Only an explicit cuda:N is checked against the count.
def index_ok(s: Spec, at: Index, count: Nat) -> Bool:
  match s:
    case Cuda{}:
      match at:
        case NoIndex{}:
          True{}
        case At{+n}:
          has_index(count, n)
    case Auto{}:
      True{}
    case Cpu{}:
      True{}
    case CudaBadIndex{}:
      True{}
    case Mps{}:
      True{}
    case BadSpec{}:
      True{}

def decide_indexed(+s: Spec, at: Index, +heavy: Bool, +cuda: Bool, +mps: Bool, +count: Nat, +e: Env) -> Dev:
  when(index_ok(s, at, count), decide(s, heavy, cuda, mps, e), Refused{})
