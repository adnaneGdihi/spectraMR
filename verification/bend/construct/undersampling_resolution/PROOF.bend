import Base
import ./LAWS.bend as Laws
import ./model.bend as M

def default_spec(s: +Maybe<U32>, +l: +Maybe<U32>) -> {M.fallback(s, l) == Laws.spec_default(s, l) : M.Out}:
  match s:
    case None{}:
      match l:
        case None{}:
          {==}
        case Some{+d}:
          {==}
    case Some{+d}:
      {==}

def agree_spec(b: Bool, +x: U32) -> {M.when(b, M.Built{x}, M.Refused{}) == Laws.spec_agree(b, x) : M.Out}:
  match b:
    case True{}:
      {==}
    case False{}:
      {==}

def Laws.model_is_spec(a, o, s, l):
  match a:
    case None{}:
      match o:
        case None{}:
          default_spec(s, l)
        case Some{+y}:
          {==}
    case Some{+x}:
      match o:
        case None{}:
          {==}
        case Some{+y}:
          agree_spec(U32.is_eq(x, y), x)

def Laws.one_surface_wins(x, s, l):
  {==}

def Laws.agreeing_surfaces_build(x, y, s, l, h):
  %Equal.sym(Bool, U32.is_eq(x, y), True{}, h) : {M.when(_, M.Built{x}, M.Refused{}) == M.Built{x} : M.Out}
  {==}

def Laws.disagreeing_surfaces_refuse(x, y, s, l, h):
  %Equal.sym(Bool, U32.is_eq(x, y), False{}, h) : {M.when(_, M.Built{x}, M.Refused{}) == M.Refused{} : M.Out}
  {==}

def Laws.default_only_when_undeclared(s, l):
  default_spec(s, l)
