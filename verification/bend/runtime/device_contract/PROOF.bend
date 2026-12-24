import Base
import ./LAWS.bend as Laws
import ./model.bend as M

# Every law ranges over finitely many values; each splits only the cases that block reduction.

def Laws.no_silent_cpu_on_heavy(e, s, cuda, mps):
  match e:
    case M.EnvTrue{}:
      match s:
        case M.Auto{}:
          match cuda:
            case True{}:
              {==}
            case False{}:
              match mps:
                case True{}:
                  {==}
                case False{}:
                  {==}
        case M.Cpu{}:
          {==}
        case M.Cuda{}:
          match cuda:
            case True{}:
              {==}
            case False{}:
              {==}
        case M.CudaBadIndex{}:
          {==}
        case M.Mps{}:
          match mps:
            case True{}:
              {==}
            case False{}:
              {==}
        case M.BadSpec{}:
          {==}
    case M.EnvFalse{}:
      match s:
        case M.Auto{}:
          match cuda:
            case True{}:
              {==}
            case False{}:
              match mps:
                case True{}:
                  {==}
                case False{}:
                  {==}
        case M.Cpu{}:
          {==}
        case M.Cuda{}:
          match cuda:
            case True{}:
              {==}
            case False{}:
              {==}
        case M.CudaBadIndex{}:
          {==}
        case M.Mps{}:
          match mps:
            case True{}:
              {==}
            case False{}:
              {==}
        case M.BadSpec{}:
          {==}
    case M.EnvBad{}:
      {==}

def Laws.explicit_cuda_never_cpu(h, cuda, mps, e):
  match cuda:
    case True{}:
      match e:
        case M.EnvTrue{}:
          {==}
        case M.EnvFalse{}:
          {==}
        case M.EnvBad{}:
          {==}
    case False{}:
      match e:
        case M.EnvTrue{}:
          {==}
        case M.EnvFalse{}:
          {==}
        case M.EnvBad{}:
          {==}

def Laws.explicit_mps_never_cpu(h, cuda, mps, e):
  match mps:
    case True{}:
      match e:
        case M.EnvTrue{}:
          {==}
        case M.EnvFalse{}:
          {==}
        case M.EnvBad{}:
          {==}
    case False{}:
      match e:
        case M.EnvTrue{}:
          {==}
        case M.EnvFalse{}:
          {==}
        case M.EnvBad{}:
          {==}

def Laws.bad_env_refuses(s, h, cuda, mps):
  {==}

def Laws.unknown_spec_refuses(h, cuda, mps, e):
  match e:
    case M.EnvTrue{}:
      {==}
    case M.EnvFalse{}:
      {==}
    case M.EnvBad{}:
      {==}

def Laws.bad_cuda_index_refuses(h, cuda, mps, e):
  match e:
    case M.EnvTrue{}:
      {==}
    case M.EnvFalse{}:
      {==}
    case M.EnvBad{}:
      {==}

def Laws.cpu_request_is_honoured(h, cuda, mps):
  {==}

def Laws.force_cpu_permits_not_forces(h, mps):
  {==}

# The liveness laws and the refinement split every binder: each is a finite table.

def Laws.auto_runs_on_cuda_when_present(e, h, mps):
  match e:
    case M.EnvTrue{}:
      match h:
        case True{}:
          match mps:
            case True{}:
              {==}
            case False{}:
              {==}
        case False{}:
          match mps:
            case True{}:
              {==}
            case False{}:
              {==}
    case M.EnvFalse{}:
      match h:
        case True{}:
          match mps:
            case True{}:
              {==}
            case False{}:
              {==}
        case False{}:
          match mps:
            case True{}:
              {==}
            case False{}:
              {==}
    case M.EnvBad{}:
      match h:
        case True{}:
          match mps:
            case True{}:
              {==}
            case False{}:
              {==}
        case False{}:
          match mps:
            case True{}:
              {==}
            case False{}:
              {==}

def Laws.auto_runs_on_mps_without_cuda(e, h):
  match e:
    case M.EnvTrue{}:
      match h:
        case True{}:
          {==}
        case False{}:
          {==}
    case M.EnvFalse{}:
      match h:
        case True{}:
          {==}
        case False{}:
          {==}
    case M.EnvBad{}:
      match h:
        case True{}:
          {==}
        case False{}:
          {==}

def Laws.force_cpu_permits_cpu(h):
  match h:
    case True{}:
      {==}
    case False{}:
      {==}

def Laws.explicit_cuda_runs_when_present(e, h, mps):
  match e:
    case M.EnvTrue{}:
      match h:
        case True{}:
          match mps:
            case True{}:
              {==}
            case False{}:
              {==}
        case False{}:
          match mps:
            case True{}:
              {==}
            case False{}:
              {==}
    case M.EnvFalse{}:
      match h:
        case True{}:
          match mps:
            case True{}:
              {==}
            case False{}:
              {==}
        case False{}:
          match mps:
            case True{}:
              {==}
            case False{}:
              {==}
    case M.EnvBad{}:
      match h:
        case True{}:
          match mps:
            case True{}:
              {==}
            case False{}:
              {==}
        case False{}:
          match mps:
            case True{}:
              {==}
            case False{}:
              {==}

def Laws.explicit_mps_runs_when_present(e, h, cuda):
  match e:
    case M.EnvTrue{}:
      match h:
        case True{}:
          match cuda:
            case True{}:
              {==}
            case False{}:
              {==}
        case False{}:
          match cuda:
            case True{}:
              {==}
            case False{}:
              {==}
    case M.EnvFalse{}:
      match h:
        case True{}:
          match cuda:
            case True{}:
              {==}
            case False{}:
              {==}
        case False{}:
          match cuda:
            case True{}:
              {==}
            case False{}:
              {==}
    case M.EnvBad{}:
      match h:
        case True{}:
          match cuda:
            case True{}:
              {==}
            case False{}:
              {==}
        case False{}:
          match cuda:
            case True{}:
              {==}
            case False{}:
              {==}

def Laws.model_is_spec(e, s, h, cuda, mps):
  match e:
    case M.EnvTrue{}:
      match s:
        case M.Auto{}:
          match h:
            case True{}:
              match cuda:
                case True{}:
                  match mps:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
                case False{}:
                  match mps:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
            case False{}:
              match cuda:
                case True{}:
                  match mps:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
                case False{}:
                  match mps:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
        case M.Cpu{}:
          match h:
            case True{}:
              match cuda:
                case True{}:
                  match mps:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
                case False{}:
                  match mps:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
            case False{}:
              match cuda:
                case True{}:
                  match mps:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
                case False{}:
                  match mps:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
        case M.Cuda{}:
          match h:
            case True{}:
              match cuda:
                case True{}:
                  match mps:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
                case False{}:
                  match mps:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
            case False{}:
              match cuda:
                case True{}:
                  match mps:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
                case False{}:
                  match mps:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
        case M.CudaBadIndex{}:
          match h:
            case True{}:
              match cuda:
                case True{}:
                  match mps:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
                case False{}:
                  match mps:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
            case False{}:
              match cuda:
                case True{}:
                  match mps:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
                case False{}:
                  match mps:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
        case M.Mps{}:
          match h:
            case True{}:
              match cuda:
                case True{}:
                  match mps:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
                case False{}:
                  match mps:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
            case False{}:
              match cuda:
                case True{}:
                  match mps:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
                case False{}:
                  match mps:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
        case M.BadSpec{}:
          match h:
            case True{}:
              match cuda:
                case True{}:
                  match mps:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
                case False{}:
                  match mps:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
            case False{}:
              match cuda:
                case True{}:
                  match mps:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
                case False{}:
                  match mps:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
    case M.EnvFalse{}:
      match s:
        case M.Auto{}:
          match h:
            case True{}:
              match cuda:
                case True{}:
                  match mps:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
                case False{}:
                  match mps:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
            case False{}:
              match cuda:
                case True{}:
                  match mps:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
                case False{}:
                  match mps:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
        case M.Cpu{}:
          match h:
            case True{}:
              match cuda:
                case True{}:
                  match mps:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
                case False{}:
                  match mps:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
            case False{}:
              match cuda:
                case True{}:
                  match mps:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
                case False{}:
                  match mps:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
        case M.Cuda{}:
          match h:
            case True{}:
              match cuda:
                case True{}:
                  match mps:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
                case False{}:
                  match mps:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
            case False{}:
              match cuda:
                case True{}:
                  match mps:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
                case False{}:
                  match mps:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
        case M.CudaBadIndex{}:
          match h:
            case True{}:
              match cuda:
                case True{}:
                  match mps:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
                case False{}:
                  match mps:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
            case False{}:
              match cuda:
                case True{}:
                  match mps:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
                case False{}:
                  match mps:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
        case M.Mps{}:
          match h:
            case True{}:
              match cuda:
                case True{}:
                  match mps:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
                case False{}:
                  match mps:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
            case False{}:
              match cuda:
                case True{}:
                  match mps:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
                case False{}:
                  match mps:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
        case M.BadSpec{}:
          match h:
            case True{}:
              match cuda:
                case True{}:
                  match mps:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
                case False{}:
                  match mps:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
            case False{}:
              match cuda:
                case True{}:
                  match mps:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
                case False{}:
                  match mps:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
    case M.EnvBad{}:
      match s:
        case M.Auto{}:
          match h:
            case True{}:
              match cuda:
                case True{}:
                  match mps:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
                case False{}:
                  match mps:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
            case False{}:
              match cuda:
                case True{}:
                  match mps:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
                case False{}:
                  match mps:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
        case M.Cpu{}:
          match h:
            case True{}:
              match cuda:
                case True{}:
                  match mps:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
                case False{}:
                  match mps:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
            case False{}:
              match cuda:
                case True{}:
                  match mps:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
                case False{}:
                  match mps:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
        case M.Cuda{}:
          match h:
            case True{}:
              match cuda:
                case True{}:
                  match mps:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
                case False{}:
                  match mps:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
            case False{}:
              match cuda:
                case True{}:
                  match mps:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
                case False{}:
                  match mps:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
        case M.CudaBadIndex{}:
          match h:
            case True{}:
              match cuda:
                case True{}:
                  match mps:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
                case False{}:
                  match mps:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
            case False{}:
              match cuda:
                case True{}:
                  match mps:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
                case False{}:
                  match mps:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
        case M.Mps{}:
          match h:
            case True{}:
              match cuda:
                case True{}:
                  match mps:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
                case False{}:
                  match mps:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
            case False{}:
              match cuda:
                case True{}:
                  match mps:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
                case False{}:
                  match mps:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
        case M.BadSpec{}:
          match h:
            case True{}:
              match cuda:
                case True{}:
                  match mps:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
                case False{}:
                  match mps:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
            case False{}:
              match cuda:
                case True{}:
                  match mps:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
                case False{}:
                  match mps:
                    case True{}:
                      {==}
                    case False{}:
                      {==}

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
