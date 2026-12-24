import Base
import ./model.bend as M

# Intent. The process-group backend follows the run's device and never a CUDA default
# (no silent fallback, non-negotiable 3; the accelerated-run contract, 9b). A backend
# tied to one device type (NCCL is CUDA's) refuses on any other device, since it fails
# at the first collective, long after the run reports a start; a portable backend (gloo,
# mpi) is accepted on any device; a declared `--backend` wins over `parallel.backend`;
# when nothing declares one, the device's native backend is used, and with no device to
# take it from the run refuses. Owned by a human.
#
# Scope: proved of `resolve_distributed_backend` and its `_PORTABLE` set
# (infrastructure/distributed/backend.py). The differential supplies each device's
# native backend from `backend_for(device).collective_backend()` and enumerates the three
# lower-case names the schema accepts. Not covered: `_known_backend`, which lower-cases a
# declared name and refuses any other one before this decision runs (#4597; pinned by
# `test_backend_names_are_case_insensitive` and
# `test_an_unknown_backend_is_refused_with_or_without_a_device`, not yet a law), and the
# `train-distributed` caller that passes the device.

def spec_portable(b: M.Bk) -> Bool:
  match b:
    case M.Gloo{}:
      True{}
    case M.Mpi{}:
      True{}
    case M.Nccl{}:
      False{}
    case M.Other{}:
      False{}

def spec_same(a: M.Bk, b: M.Bk) -> Bool:
  match a:
    case M.Nccl{}:
      match b:
        case M.Nccl{}:
          True{}
        case M.Gloo{}:
          False{}
        case M.Mpi{}:
          False{}
        case M.Other{}:
          False{}
    case M.Gloo{}:
      match b:
        case M.Gloo{}:
          True{}
        case M.Nccl{}:
          False{}
        case M.Mpi{}:
          False{}
        case M.Other{}:
          False{}
    case M.Mpi{}:
      match b:
        case M.Mpi{}:
          True{}
        case M.Nccl{}:
          False{}
        case M.Gloo{}:
          False{}
        case M.Other{}:
          False{}
    case M.Other{}:
      match b:
        case M.Other{}:
          True{}
        case M.Nccl{}:
          False{}
        case M.Gloo{}:
          False{}
        case M.Mpi{}:
          False{}

def spec_pick(ok: Bool, +b: M.Bk, +src: M.Src) -> M.Res:
  match ok:
    case True{}:
      M.Use{b, src}
    case False{}:
      M.Refused{}

def spec_on(+b: M.Bk, +src: M.Src, dv: M.Dv) -> M.Res:
  match dv:
    case M.NoDevice{}:
      M.Use{b, src}
    case M.Device{+n}:
      spec_pick(Bool.or(spec_portable(b), spec_same(b, n)), b, src)

# The independent statement of the whole decision.
def spec_decide(cli: M.Decl, +cfg: M.Decl, +dv: M.Dv) -> M.Res:
  match cli:
    case M.Declared{+b}:
      spec_on(b, M.Cli{}, dv)
    case M.Undeclared{}:
      match cfg:
        case M.Declared{+c}:
          spec_on(c, M.Config{}, dv)
        case M.Undeclared{}:
          match dv:
            case M.Device{+n}:
              M.Use{n, M.Native{}}
            case M.NoDevice{}:
              M.Refused{}

# A device-tied backend given on the CLI refuses on a device it is not native to.
law device_tied_backend_needs_matching_device:
  for c: M.Decl
  {M.decide(M.Declared{M.Nccl{}}, c, M.Device{M.Gloo{}}) == M.Refused{} : M.Res}

# The same holds when the backend comes from parallel.backend.
law config_tied_backend_needs_matching_device:
  {M.decide(M.Undeclared{}, M.Declared{M.Nccl{}}, M.Device{M.Gloo{}}) == M.Refused{} : M.Res}

# gloo is accepted on every device.
law gloo_runs_on_any_device:
  for c: M.Decl
  for n: M.Bk
  {M.decide(M.Declared{M.Gloo{}}, c, M.Device{n}) == M.Use{M.Gloo{}, M.Cli{}} : M.Res}

# mpi is accepted on every device.
law mpi_runs_on_any_device:
  for c: M.Decl
  for n: M.Bk
  {M.decide(M.Declared{M.Mpi{}}, c, M.Device{n}) == M.Use{M.Mpi{}, M.Cli{}} : M.Res}

# A device's own backend is accepted on it.
law native_backend_runs_on_its_device:
  for c: M.Decl
  for n: M.Bk
  {M.decide(M.Declared{n}, c, M.Device{n}) == M.Use{n, M.Cli{}} : M.Res}

# Nothing declared: the device's native backend, never a CUDA default.
law undeclared_takes_the_native_backend:
  for n: M.Bk
  {M.decide(M.Undeclared{}, M.Undeclared{}, M.Device{n}) == M.Use{n, M.Native{}} : M.Res}

# Nothing declared and no device to take a backend from: refuse.
law undeclared_without_device_refuses:
  {M.decide(M.Undeclared{}, M.Undeclared{}, M.NoDevice{}) == M.Refused{} : M.Res}

# --backend wins over parallel.backend.
law cli_backend_wins_over_config:
  for b: M.Bk
  for c: M.Bk
  {M.decide(M.Declared{b}, M.Declared{c}, M.NoDevice{}) == M.Use{b, M.Cli{}} : M.Res}

# The model is the decision, on every input.
law model_is_spec:
  for cli: M.Decl
  for cfg: M.Decl
  for dv: M.Dv
  {M.decide(cli, cfg, dv) == spec_decide(cli, cfg, dv) : M.Res}
