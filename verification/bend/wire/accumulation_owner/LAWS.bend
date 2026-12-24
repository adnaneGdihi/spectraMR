import Base
import ./model.bend as M

# Intent. Gradient accumulation has one owner per run. A step policy that owns accumulation
# (DeepSpeed's engine, flagged `owns_gradient_accumulation = True`) runs one undivided step and
# the executor neither accumulates nor divides the loss. Every other policy leaves the executor
# the owner: it accumulates the declared count (at least one; a negative count means one) and
# divides the loss exactly when that count exceeds one. A flag that is not a literal bool is
# refused, never read as truthy or falsy (owner ruling 2026-12-07). Owned by a human.
#
# Scope: proved of `StepExecutor._negotiate_capabilities` and its loss divide
# (infrastructure/training/accumulation_owner.py). The differential builds a real executor for
# every live `IStepPolicy` and for each flag shape no policy has. Not covered: whether the
# engine's own accumulation count matches the declared one.

# The independent statement of the executor's plan: the declared count, floored at one,
# divided exactly when it exceeds one.
def spec_executor(r: M.Requested) -> M.Plan:
  match r:
    case M.Negative{}:
      M.Plan{1n, False{}}
    case M.Count{n}:
      match n:
        case 0n:
          M.Plan{1n, False{}}
        case 1n+p:
          match p:
            case 0n:
              M.Plan{1n, False{}}
            case 1n+q:
              M.Plan{n, True{}}

# An engine-owned policy runs one undivided step, whatever count was declared.
law engine_owned_is_one_undivided:
  for r: M.Requested
  {M.plan(r, M.Literal{True{}}) == M.Plan{1n, False{}} : M.Plan}

# A policy that does not own accumulation leaves the executor to accumulate the declared count.
law executor_accumulates_the_declared_count:
  for r: M.Requested
  {M.plan(r, M.Literal{False{}}) == spec_executor(r) : M.Plan}

# A flag that is not a literal bool owns nothing: it is refused, not read as truthy.
law truthy_is_not_ownership:
  for r: M.Requested
  {M.plan(r, M.Other{}) == M.Refused{} : M.Plan}

# A policy with no flag keeps the executor as the owner.
law absent_flag_keeps_the_executor:
  for r: M.Requested
  {M.plan(r, M.Absent{}) == spec_executor(r) : M.Plan}

# The model is the decision, on every declared count and every flag shape.
law model_is_spec:
  for r: M.Requested
  for f: M.Flag
  {M.plan(r, f) == spec_plan(r, f) : M.Plan}

def spec_plan(r: M.Requested, f: M.Flag) -> M.Plan:
  match f:
    case M.Literal{b}:
      match b:
        case True{}:
          M.Plan{1n, False{}}
        case False{}:
          spec_executor(r)
    case M.Other{}:
      M.Refused{}
    case M.Absent{}:
      spec_executor(r)
