import Base
import ./LAWS.bend as Laws
import ./model.bend as M

def gated_eq(+d: Bool, +l: M.WSet) -> {M.gated(d, l) == Laws.spec_gated(d, l) : Bool}:
  match l:
    case M.DefaultSet{}:
      {==}
    case M.Written{+h}:
      {==}

def unless_eq(+h: Bool, +w: M.Val) -> {M.unless(h, w) == Laws.spec_hold(h, w) : M.Val}:
  match h:
    case True{}:
      {==}
    case False{}:
      {==}

def resolve_eq(+s: M.Sched, +e: M.Entry, +h: Bool, +only: Bool) -> {M.resolve(s, e, h, only) == Laws.spec_value(s, e, h, only) : M.Out}:
  match s:
    case M.Scheduled{+w}:
      {==}
    case M.Unscheduled{}:
      match e:
        case M.Declared{+en, +w}:
          match en:
            case True{}:
              %Equal.sym(M.Val, M.unless(h, w), Laws.spec_hold(h, w), unless_eq(h, w)) : {M.Applied{_} == M.Applied{Laws.spec_hold(h, w)} : M.Out}
              {==}
            case False{}:
              {==}
        case M.SchemaDefault{+w}:
          match only:
            case True{}:
              {==}
            case False{}:
              %Equal.sym(M.Val, M.unless(h, w), Laws.spec_hold(h, w), unless_eq(h, w)) : {M.Applied{_} == M.Applied{Laws.spec_hold(h, w)} : M.Out}
              {==}
        case M.Nowhere{}:
          match only:
            case True{}:
              {==}
            case False{}:
              {==}

def Laws.model_is_spec(c, wi, d, l, s, e):
  match c:
    case M.Get{+it}:
      match it:
        case M.NoIter{}:
          {==}
        case M.At{+n}:
          %Equal.sym(Bool, M.gated(d, l), Laws.spec_gated(d, l), gated_eq(d, l)) : {M.resolve(s, e, Bool.and(_, U32.is_lt(n, wi)), False{}) == Laws.spec_weight(M.Get{M.At{n}}, wi, d, l, s, e) : M.Out}
          resolve_eq(s, e, Bool.and(Laws.spec_gated(d, l), U32.is_lt(n, wi)), False{})
    case M.Live{+n}:
      %Equal.sym(Bool, M.gated(d, l), Laws.spec_gated(d, l), gated_eq(d, l)) : {M.resolve(s, e, Bool.and(_, U32.is_lt(n, wi)), True{}) == Laws.spec_weight(M.Live{n}, wi, d, l, s, e) : M.Out}
      resolve_eq(s, e, Bool.and(Laws.spec_gated(d, l), U32.is_lt(n, wi)), True{})

# A gated weight after the gate is read: the model holds it exactly as the spec does.
def ramp_tail(+x: Bool, +v: U32) -> {M.Applied{M.unless(x, M.Weighs{v})} == M.Applied{Laws.spec_hold(x, M.Weighs{v})} : M.Out}:
  match x:
    case True{}:
      {==}
    case False{}:
      {==}

def Laws.gate_holds_until_warmup_end(n, wi, d, l, v, hg):
  %Equal.sym(Bool, M.gated(d, l), Laws.spec_gated(d, l), gated_eq(d, l)) : {M.Applied{M.unless(Bool.and(_, U32.is_lt(n, wi)), M.Weighs{v})} == Laws.spec_ramp(n, wi, v) : M.Out}
  %Equal.sym(Bool, Laws.spec_gated(d, l), True{}, hg) : {M.Applied{M.unless(Bool.and(_, U32.is_lt(n, wi)), M.Weighs{v})} == Laws.spec_ramp(n, wi, v) : M.Out}
  ramp_tail(U32.is_lt(n, wi), v)

def Laws.live_reader_holds_until_warmup_end(n, wi, d, l, v, hg):
  %Equal.sym(Bool, M.gated(d, l), Laws.spec_gated(d, l), gated_eq(d, l)) : {M.Applied{M.unless(Bool.and(_, U32.is_lt(n, wi)), M.Weighs{v})} == Laws.spec_ramp(n, wi, v) : M.Out}
  %Equal.sym(Bool, Laws.spec_gated(d, l), True{}, hg) : {M.Applied{M.unless(Bool.and(_, U32.is_lt(n, wi)), M.Weighs{v})} == Laws.spec_ramp(n, wi, v) : M.Out}
  ramp_tail(U32.is_lt(n, wi), v)

def Laws.gate_lifts_at_warmup_end(v):
  {==}

def Laws.schema_default_is_held(n, wi, d, l, v, hg):
  %Equal.sym(Bool, M.gated(d, l), Laws.spec_gated(d, l), gated_eq(d, l)) : {M.Applied{M.unless(Bool.and(_, U32.is_lt(n, wi)), M.Weighs{v})} == Laws.spec_ramp(n, wi, v) : M.Out}
  %Equal.sym(Bool, Laws.spec_gated(d, l), True{}, hg) : {M.Applied{M.unless(Bool.and(_, U32.is_lt(n, wi)), M.Weighs{v})} == Laws.spec_ramp(n, wi, v) : M.Out}
  ramp_tail(U32.is_lt(n, wi), v)

def Laws.undeclared_warmup_gates_only_the_default_set(n, wi, s, e):
  resolve_eq(s, e, False{}, False{})

def Laws.written_list_replaces_the_default_set(n, wi, s, e):
  resolve_eq(s, e, False{}, False{})

def Laws.iteration_is_required(wi, d, l, s, e):
  {==}

def Laws.schedule_supersedes_the_gate(n, wi, d, l, w, e):
  {==}

def Laws.disabled_weighs_nothing(n, wi, d, l, w):
  {==}

def Laws.undeclared_name_is_refused(n, wi, d, l):
  {==}

def Laws.live_reader_refuses_undeclared_name(n, wi, d, l):
  {==}

def Laws.live_reader_refuses_a_schema_default(n, wi, d, l, w):
  {==}

def any_live_eq(ts: +List<M.Term>) -> {M.any_live(ts) == Laws.spec_some_live(ts) : Bool}:
  match ts:
    case Nil{}:
      {==}
    case Con{+h, +t}:
      match h:
        case M.Term{+lv, +g}:
          match lv:
            case True{}:
              {==}
            case False{}:
              any_live_eq(t)

def all_gated_eq(ts: +List<M.Term>) -> {M.live_all_gated(ts) == Bool.not(Laws.spec_some_live_ungated(ts)) : Bool}:
  match ts:
    case Nil{}:
      {==}
    case Con{+h, +t}:
      match h:
        case M.Term{+lv, +g}:
          match lv:
            case True{}:
              match g:
                case True{}:
                  all_gated_eq(t)
                case False{}:
                  {==}
            case False{}:
              all_gated_eq(t)

def refusal_eq(+a: Bool, +wi: U32, +ts: +List<M.Term>) -> {M.refusal(a, wi, ts) == M.when(Laws.spec_refuses(a, wi, ts)) : M.Verdict}:
  match a:
    case True{}:
      {==}
    case False{}:
      %any_live_eq(ts) : {M.when(Bool.and(U32.is_lt(0, wi), Bool.and(M.any_live(ts), M.live_all_gated(ts)))) == M.when(Bool.and(U32.is_lt(0, wi), Bool.and(_, Bool.not(Laws.spec_some_live_ungated(ts))))) : M.Verdict}
      %all_gated_eq(ts) : {M.when(Bool.and(U32.is_lt(0, wi), Bool.and(M.any_live(ts), M.live_all_gated(ts)))) == M.when(Bool.and(U32.is_lt(0, wi), Bool.and(M.any_live(ts), _))) : M.Verdict}
      {==}

def Laws.only_default_gated_terms_are_refused(a, wi, ts, hr):
  %Equal.sym(M.Verdict, M.refusal(a, wi, ts), M.when(Laws.spec_refuses(a, wi, ts)), refusal_eq(a, wi, ts)) : {_ == M.Refuse{} : M.Verdict}
  %Equal.sym(Bool, Laws.spec_refuses(a, wi, ts), True{}, hr) : {M.when(_) == M.Refuse{} : M.Verdict}
  {==}

def Laws.every_other_objective_is_admitted(a, wi, ts, hr):
  %Equal.sym(M.Verdict, M.refusal(a, wi, ts), M.when(Laws.spec_refuses(a, wi, ts)), refusal_eq(a, wi, ts)) : {_ == M.Admit{} : M.Verdict}
  %Equal.sym(Bool, Laws.spec_refuses(a, wi, ts), False{}, hr) : {M.when(_) == M.Admit{} : M.Verdict}
  {==}
