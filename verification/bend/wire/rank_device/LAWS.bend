import Base
import ./model.bend as M

# Intent. A distributed rank trains on the device the run resolved, never on one the node
# merely has: the accelerated-run contract (non-negotiable 9b) decides the run's device
# once, and a rank only indexes it. A run resolved to CPU binds no accelerator whatever
# the node has; an accelerator rank takes its own local index of the run's device type;
# a single-device accelerator (MPS) has index 0 only, and a second local rank refuses
# rather than sharing it silently. Owned by a human.
#
# Scope: proved of `_rank_device` (pipelines/distributed.py). The differential supplies
# each run device's backend facts (`device_type`, `is_accelerator`, `single_device`) from
# `core.device_backend.backend_for` and patches `torch.cuda.is_available` to the node's
# value, and enumerates run devices by type. Not covered: the guard in `setup_distributed`
# that calls `_rank_device` only for an accelerator device and a device-tied backend
# (`runs_on_device`); an explicit run-device index, which `_refuse_device_index` refuses
# before this function decides (#4597; pinned by `test_an_indexed_run_device_is_refused`,
# not yet a law); and whether the local index exists on the node (CUDA_VISIBLE_DEVICES).

# The independent statement of the decision.
def spec_rank(k: M.DevType, accel: Bool, single: Bool, +n: Nat) -> M.Rank:
  match accel:
    case False{}:
      M.OnHost{}
    case True{}:
      match single:
        case False{}:
          M.OnIndex{k, n}
        case True{}:
          match n:
            case 0n:
              M.OnIndex{k, 0n}
            case 1n+p:
              M.Refused{}

# A run resolved to the host binds no accelerator, whatever the node has.
law host_rank_binds_no_accelerator:
  for k: M.DevType
  for single: Bool
  for node: Bool
  for n: Nat
  {M.rank_device(k, False{}, single, node, n) == M.OnHost{} : M.Rank}

# An accelerator rank binds the run's device type at its own local index.
law rank_device_follows_run_device:
  for k: M.DevType
  for node: Bool
  for n: Nat
  {M.rank_device(k, True{}, False{}, node, n) == M.OnIndex{k, n} : M.Rank}

# Local rank 0 of a single-device accelerator binds its one device.
law single_device_rank_zero_binds_it:
  for k: M.DevType
  for node: Bool
  {M.rank_device(k, True{}, True{}, node, 0n) == M.OnIndex{k, 0n} : M.Rank}

# Any other local rank of a single-device accelerator refuses rather than share it.
law single_device_other_rank_refuses:
  for k: M.DevType
  for node: Bool
  for n: Nat
  {M.rank_device(k, True{}, True{}, node, 1n+n) == M.Refused{} : M.Rank}

# The model is the decision, on every input.
law model_is_spec:
  for k: M.DevType
  for accel: Bool
  for single: Bool
  for node: Bool
  for n: Nat
  {M.rank_device(k, accel, single, node, n) == spec_rank(k, accel, single, n) : M.Rank}
