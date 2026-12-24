import Base

# infrastructure.training.accumulation_owner.executor_accumulation as a decision, read by
# StepExecutor._negotiate_capabilities and its loss divide. Python supplies the declared
# count (negative, or a count) and the step policy's owns_gradient_accumulation flag:
# the literal True or False, another value (refused with a TypeError), or no attribute.

type Requested is Data:
  Negative{}
  Count{n: Nat}

type Flag is Data:
  Literal{b: Bool}
  Other{}
  Absent{}

type Plan is Data:
  Plan{steps: Nat, divides: Bool}
  Refused{}

def at_least_one(r: Requested) -> Nat:
  match r:
    case Negative{}:
      1n
    case Count{n}:
      Nat.max(1n, n)

def from_steps(+s: Nat) -> Plan:
  Plan{s, Nat.is_gt(s, 1n)}

def pick(b: Bool, r: Requested) -> Nat:
  match b:
    case True{}:
      1n
    case False{}:
      at_least_one(r)

def plan(r: Requested, f: Flag) -> Plan:
  match f:
    case Literal{b}:
      from_steps(pick(b, r))
    case Other{}:
      Refused{}
    case Absent{}:
      from_steps(pick(False{}, r))
