import Base
import ./LAWS.bend as Laws
import ./model.bend as M

# Every law ranges over enums; each proof splits only what blocks reduction.

def Laws.device_tied_backend_needs_matching_device(c):
  {==}

def Laws.config_tied_backend_needs_matching_device():
  {==}

def Laws.gloo_runs_on_any_device(c, n):
  {==}

def Laws.mpi_runs_on_any_device(c, n):
  {==}

def Laws.native_backend_runs_on_its_device(c, n):
  match n:
    case M.Nccl{}:
      {==}
    case M.Gloo{}:
      {==}
    case M.Mpi{}:
      {==}
    case M.Other{}:
      {==}

def Laws.undeclared_takes_the_native_backend(n):
  {==}

def Laws.undeclared_without_device_refuses():
  {==}

def Laws.cli_backend_wins_over_config(b, c):
  {==}

# check and spec_on agree for every backend and device.
def on_is(b: M.Bk, src: M.Src, dv: M.Dv) -> {M.check(b, src, dv) == Laws.spec_on(b, src, dv) : M.Res}:
  match b:
    case M.Nccl{}:
      match dv:
        case M.NoDevice{}:
          {==}
        case M.Device{n}:
          match n:
            case M.Nccl{}:
              {==}
            case M.Gloo{}:
              {==}
            case M.Mpi{}:
              {==}
            case M.Other{}:
              {==}
    case M.Gloo{}:
      match dv:
        case M.NoDevice{}:
          {==}
        case M.Device{n}:
          {==}
    case M.Mpi{}:
      match dv:
        case M.NoDevice{}:
          {==}
        case M.Device{n}:
          {==}
    case M.Other{}:
      match dv:
        case M.NoDevice{}:
          {==}
        case M.Device{n}:
          match n:
            case M.Nccl{}:
              {==}
            case M.Gloo{}:
              {==}
            case M.Mpi{}:
              {==}
            case M.Other{}:
              {==}

def Laws.model_is_spec(cli, cfg, dv):
  match cli:
    case M.Declared{b}:
      on_is(b, M.Cli{}, dv)
    case M.Undeclared{}:
      match cfg:
        case M.Declared{c}:
          on_is(c, M.Config{}, dv)
        case M.Undeclared{}:
          match dv:
            case M.Device{n}:
              {==}
            case M.NoDevice{}:
              {==}
