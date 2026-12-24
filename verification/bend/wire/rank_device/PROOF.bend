import Base
import ./LAWS.bend as Laws
import ./model.bend as M

# Every law ranges over enums and one Nat; each proof splits only what blocks reduction.

def Laws.host_rank_binds_no_accelerator(k, single, node, n):
  {==}

def Laws.rank_device_follows_run_device(k, node, n):
  {==}

def Laws.single_device_rank_zero_binds_it(k, node):
  {==}

def Laws.single_device_other_rank_refuses(k, node, n):
  {==}

def Laws.model_is_spec(k, accel, single, node, n):
  match accel:
    case True{}:
      match single:
        case True{}:
          match n:
            case 0n:
              {==}
            case 1n+p:
              {==}
        case False{}:
          {==}
    case False{}:
      {==}
