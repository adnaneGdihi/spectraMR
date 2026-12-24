import Base

# pipelines.distributed._rank_device as a decision. Python supplies the run device's
# backend facts from the live registry (core.device_backend: device_type, is_accelerator,
# single_device), whether the node has CUDA, and the rank's local index. The node's CUDA
# is an input only so that a law can say it is never read.

type DevType is Data:
  Cuda{}
  Mps{}
  Cpu{}

type Rank is Data:
  OnIndex{kind: DevType, index: Nat}
  OnHost{}
  Refused{}

def when(b: Bool, +x: Rank, +y: Rank) -> Rank:
  match b:
    case True{}:
      x
    case False{}:
      y

# DeviceBackend.device(index): a single-device backend refuses any index but 0.
def indexed(k: DevType, single: Bool, +n: Nat) -> Rank:
  match single:
    case True{}:
      match n:
        case 0n:
          OnIndex{k, 0n}
        case 1n+p:
          Refused{}
    case False{}:
      OnIndex{k, n}

def rank_device(k: DevType, accel: Bool, single: Bool, +node_cuda: Bool, +local: Nat) -> Rank:
  when(accel, indexed(k, single, local), OnHost{})
