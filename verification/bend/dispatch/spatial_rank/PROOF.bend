import Base
import ./LAWS.bend as Laws
import ./model.bend as M

def elem_member(+x: U32, xs: +List<U32>) -> {M.elem(x, xs) == Laws.member(x, xs) : Bool}:
  match xs:
    case Nil{}:
      {==}
    case Con{+h, +t}:
      %elem_member(x, t) : {Bool.or(U32.is_eq(x, h), M.elem(x, t)) == Bool.or(U32.is_eq(x, h), _) : Bool}
      {==}

# A spec membership fact, as a fact about the model's elem.
def elem_is(+x: U32, xs: +List<U32>, b: Bool, h: {Laws.member(x, xs) == b : Bool}) -> {M.elem(x, xs) == b : Bool}:
  %Equal.sym(Bool, M.elem(x, xs), Laws.member(x, xs), elem_member(x, xs)) : {_ == b : Bool}
  h

def Laws.explicit_contradiction_refuses(d, n, h):
  %Equal.sym(Bool, U32.is_eq(d, n), False{}, h) : {M.when(_, M.Runs{n}, M.Refused{}) == M.Refused{} : M.Rank}
  {==}

def Laws.agreeing_rank_runs(d, n, h):
  %Equal.sym(Bool, U32.is_eq(d, n), True{}, h) : {M.when(_, M.Runs{n}, M.Refused{}) == M.Runs{n} : M.Rank}
  {==}

def Laws.implicit_default_defers_to_registry(d, n):
  {==}

def Laws.unannotated_takes_yaml(d, e):
  {==}

def Laws.multi_rank_member_runs(d, e, ns, h):
  %Equal.sym(Bool, M.elem(d, ns), True{}, elem_is(d, ns, True{}, h)) : {M.when(_, M.Runs{d}, M.Refused{}) == M.Runs{d} : M.Rank}
  {==}

def Laws.multi_rank_nonmember_refuses(d, e, ns, h):
  %Equal.sym(Bool, M.elem(d, ns), False{}, elem_is(d, ns, False{}, h)) : {M.when(_, M.Runs{d}, M.Refused{}) == M.Refused{} : M.Rank}
  {==}

def one_rank(b: Bool, +n: U32) -> {M.when(b, M.Runs{n}, M.Refused{}) == Laws.either(Bool.not(b), M.Refused{}, M.Runs{n}) : M.Rank}:
  match b:
    case True{}:
      {==}
    case False{}:
      {==}

def when_either(b: Bool, +p: M.Rank, +q: M.Rank) -> {M.when(b, p, q) == Laws.either(b, p, q) : M.Rank}:
  match b:
    case True{}:
      {==}
    case False{}:
      {==}

def many_rank(+d: U32, +ns: +List<U32>) -> {M.when(M.elem(d, ns), M.Runs{d}, M.Refused{}) == Laws.either(Laws.member(d, ns), M.Runs{d}, M.Refused{}) : M.Rank}:
  %Equal.sym(Bool, M.elem(d, ns), Laws.member(d, ns), elem_member(d, ns)) : {M.when(_, M.Runs{d}, M.Refused{}) == Laws.either(Laws.member(d, ns), M.Runs{d}, M.Refused{}) : M.Rank}
  when_either(Laws.member(d, ns), M.Runs{d}, M.Refused{})

def Laws.model_is_spec(d, e, nat):
  match e:
    case True{}:
      match nat:
        case M.Unannotated{}:
          {==}
        case M.One{+n}:
          one_rank(U32.is_eq(d, n), n)
        case M.Many{+ns}:
          many_rank(d, ns)
    case False{}:
      match nat:
        case M.Unannotated{}:
          {==}
        case M.One{+n}:
          {==}
        case M.Many{+ns}:
          many_rank(d, ns)
