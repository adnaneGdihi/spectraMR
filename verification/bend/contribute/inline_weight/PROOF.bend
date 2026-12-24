import Base
import ./LAWS.bend as Laws
import ./model.bend as M

def Laws.disagreement_refuses(v, s, l, h):
  %Equal.sym(Bool, U32.is_eq(v, s), False{}, h) : {M.when(_, M.Applies{l}, M.Refused{}) == M.Refused{} : M.Applied}
  {==}

def Laws.agreement_applies_live(v, s, l, h):
  %Equal.sym(Bool, U32.is_eq(v, s), True{}, h) : {M.when(_, M.Applies{l}, M.Refused{}) == M.Applies{l} : M.Applied}
  {==}

def Laws.block_only_applies_block(s, l):
  {==}

def agree(b: Bool, +l: U32) -> {M.when(b, M.Applies{l}, M.Refused{}) == Laws.either(Bool.not(b), M.Refused{}, M.Applies{l}) : M.Applied}:
  match b:
    case True{}:
      {==}
    case False{}:
      {==}

def Laws.model_is_spec(d, s, l):
  match d:
    case M.Undeclared{}:
      {==}
    case M.Declared{+v}:
      agree(U32.is_eq(v, s), l)
