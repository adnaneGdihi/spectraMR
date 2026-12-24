import Base
import ./LAWS.bend as Laws
import ./model.bend as M

def unknown_spec(b: Bool, +o: M.Out) -> {M.when(b, o, M.Unknown{}) == Laws.spec_checked(b, o) : M.Out}:
  match b:
    case True{}:
      {==}
    case False{}:
      {==}

def agree_spec(b: Bool, +o: M.Out) -> {M.when(b, o, M.Disagreed{}) == Laws.spec_agree(b, o) : M.Out}:
  match b:
    case True{}:
      {==}
    case False{}:
      {==}

def settled_spec(sup: Bool, c: +Maybe<U32>, +s: +Maybe<U32>, +d: U32, +k: U32) -> {M.settled(sup, c, s, d, k) == Laws.spec_settled(sup, c, s, d, k) : M.Out}:
  match sup:
    case True{}:
      {==}
    case False{}:
      match c:
        case Some{+n}:
          unknown_spec(U32.is_le(n, k), M.ByCaller{n})
        case None{}:
          match s:
            case None{}:
              unknown_spec(U32.is_le(d, k), M.Default{d})
            case Some{+y}:
              unknown_spec(U32.is_le(y, k), M.Declared{y})

def Laws.model_is_spec(sup, c, t, s, d, k):
  match t:
    case None{}:
      settled_spec(sup, c, s, d, k)
    case Some{+x}:
      match s:
        case None{}:
          %Equal.sym(M.Out, M.settled(sup, c, None{}, d, k), Laws.spec_settled(sup, c, None{}, d, k), settled_spec(sup, c, None{}, d, k)) : {M.when(U32.is_eq(x, d), _, M.Disagreed{}) == Laws.spec_agree(U32.is_eq(x, d), Laws.spec_settled(sup, c, None{}, d, k)) : M.Out}
          agree_spec(U32.is_eq(x, d), Laws.spec_settled(sup, c, None{}, d, k))
        case Some{+y}:
          %Equal.sym(M.Out, M.settled(sup, c, Some{y}, d, k), Laws.spec_settled(sup, c, Some{y}, d, k), settled_spec(sup, c, Some{y}, d, k)) : {M.when(U32.is_eq(x, y), _, M.Disagreed{}) == Laws.spec_agree(U32.is_eq(x, y), Laws.spec_settled(sup, c, Some{y}, d, k)) : M.Out}
          agree_spec(U32.is_eq(x, y), Laws.spec_settled(sup, c, Some{y}, d, k))

def Laws.scoring_declaration_is_applied(y, d, k, h):
  %Equal.sym(Bool, U32.is_le(y, k), True{}, h) : {M.when(_, M.Declared{y}, M.Unknown{}) == M.Declared{y} : M.Out}
  {==}

def Laws.agreeing_declarations_apply(x, y, d, k, h, hk):
  %Equal.sym(Bool, U32.is_eq(x, y), True{}, h) : {M.when(_, M.when(U32.is_le(y, k), M.Declared{y}, M.Unknown{}), M.Disagreed{}) == M.Declared{y} : M.Out}
  %Equal.sym(Bool, U32.is_le(y, k), True{}, hk) : {M.when(True{}, M.when(_, M.Declared{y}, M.Unknown{}), M.Disagreed{}) == M.Declared{y} : M.Out}
  {==}

def Laws.disagreeing_declarations_refuse(sup, c, x, y, d, k, h):
  %Equal.sym(Bool, U32.is_eq(x, y), False{}, h) : {M.when(_, M.settled(sup, c, Some{y}, d, k), M.Disagreed{}) == M.Disagreed{} : M.Out}
  {==}

def Laws.lone_training_declaration_must_name_the_default(sup, c, x, d, k, h):
  %Equal.sym(Bool, U32.is_eq(x, d), False{}, h) : {M.when(_, M.settled(sup, c, None{}, d, k), M.Disagreed{}) == M.Disagreed{} : M.Out}
  {==}

def Laws.default_only_when_undeclared(x, d, k, h, hk):
  %Equal.sym(Bool, U32.is_eq(x, d), True{}, h) : {[M.when(U32.is_le(d, k), M.Default{d}, M.Unknown{}), M.when(_, M.when(U32.is_le(d, k), M.Default{d}, M.Unknown{}), M.Disagreed{})] == [M.Default{d}, M.Default{d}] : List<M.Out>}
  %Equal.sym(Bool, U32.is_le(d, k), True{}, hk) : {[M.when(_, M.Default{d}, M.Unknown{}), M.when(True{}, M.when(_, M.Default{d}, M.Unknown{}), M.Disagreed{})] == [M.Default{d}, M.Default{d}] : List<M.Out>}
  {==}

def Laws.unknown_transform_refused(n, d, k, h):
  %Equal.sym(Bool, U32.is_le(n, k), False{}, h) : {[M.when(_, M.Declared{n}, M.Unknown{}), M.when(_, M.ByCaller{n}, M.Unknown{}), M.when(_, M.Default{n}, M.Unknown{})] == [M.Unknown{}, M.Unknown{}, M.Unknown{}] : List<M.Out>}
  {==}

def Laws.suppression_runs_no_transform(c, s, d, k):
  {==}

def Laws.caller_name_is_applied(n, s, d, k, h):
  %Equal.sym(Bool, U32.is_le(n, k), True{}, h) : {M.when(_, M.ByCaller{n}, M.Unknown{}) == M.ByCaller{n} : M.Out}
  {==}
