import Base

# infrastructure.distributed.backend.resolve_distributed_backend as a decision. Python
# supplies the classified `--backend` value, the classified `parallel.backend` value, and
# the run device's native collective backend from the live registry
# (`backend_for(device).collective_backend()`). Names compare exactly, so `GLOO` is Other.

type Bk is Data:
  Nccl{}
  Gloo{}
  Mpi{}
  Other{}

type Decl is Data:
  Undeclared{}
  Declared{b: Bk}

type Dv is Data:
  NoDevice{}
  Device{native: Bk}

type Src is Data:
  Cli{}
  Config{}
  Native{}

type Res is Data:
  Use{b: Bk, src: Src}
  Refused{}

def when(b: Bool, +x: Res, +y: Res) -> Res:
  match b:
    case True{}:
      x
    case False{}:
      y

# _PORTABLE: a backend that runs on every device type.
def portable(b: Bk) -> Bool:
  match b:
    case Nccl{}:
      False{}
    case Gloo{}:
      True{}
    case Mpi{}:
      True{}
    case Other{}:
      False{}

def bk_eq(a: Bk, b: Bk) -> Bool:
  match a:
    case Nccl{}:
      match b:
        case Nccl{}:
          True{}
        case Gloo{}:
          False{}
        case Mpi{}:
          False{}
        case Other{}:
          False{}
    case Gloo{}:
      match b:
        case Nccl{}:
          False{}
        case Gloo{}:
          True{}
        case Mpi{}:
          False{}
        case Other{}:
          False{}
    case Mpi{}:
      match b:
        case Nccl{}:
          False{}
        case Gloo{}:
          False{}
        case Mpi{}:
          True{}
        case Other{}:
          False{}
    case Other{}:
      match b:
        case Nccl{}:
          False{}
        case Gloo{}:
          False{}
        case Mpi{}:
          False{}
        case Other{}:
          True{}

# A declared backend is checked against the device when there is one.
def check(+b: Bk, +src: Src, dv: Dv) -> Res:
  match dv:
    case NoDevice{}:
      Use{b, src}
    case Device{+n}:
      when(Bool.or(portable(b), bk_eq(b, n)), Use{b, src}, Refused{})

def native_or_refuse(dv: Dv) -> Res:
  match dv:
    case NoDevice{}:
      Refused{}
    case Device{+n}:
      Use{n, Native{}}

def from_config(cfg: Decl, +dv: Dv) -> Res:
  match cfg:
    case Undeclared{}:
      native_or_refuse(dv)
    case Declared{+b}:
      check(b, Config{}, dv)

def decide(cli: Decl, +cfg: Decl, +dv: Dv) -> Res:
  match cli:
    case Undeclared{}:
      from_config(cfg, dv)
    case Declared{+b}:
      check(b, Cli{}, dv)
