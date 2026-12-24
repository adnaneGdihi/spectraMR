import Base
import ./LAWS.bend as Laws
import ./model.bend as M

def executor_plan(r: M.Requested) -> {M.from_steps(M.at_least_one(r)) == Laws.spec_executor(r) : M.Plan}:
  match r:
    case M.Negative{}:
      {==}
    case M.Count{n}:
      match n:
        case 0n:
          {==}
        case 1n+p:
          match p:
            case 0n:
              {==}
            case 1n+q:
              {==}

def Laws.engine_owned_is_one_undivided(r):
  {==}

def Laws.executor_accumulates_the_declared_count(r):
  executor_plan(r)

def Laws.truthy_is_not_ownership(r):
  {==}

def Laws.absent_flag_keeps_the_executor(r):
  executor_plan(r)

def Laws.model_is_spec(r, f):
  match f:
    case M.Literal{b}:
      match b:
        case True{}:
          {==}
        case False{}:
          executor_plan(r)
    case M.Other{}:
      {==}
    case M.Absent{}:
      executor_plan(r)
