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

# One entry: the model's inline-first reading against the spec's list-first table.
def verdict_step(on: Bool, b: Bool, f: M.Fold, r: Bool) -> {M.when(on, M.when(b, M.Reaches{}, M.by_fold(f, r)), M.Off{}) == Laws.either(on, Laws.by_list(f, b, r), M.Off{}) : M.Verdict}:
  match on:
    case True{}:
      match b:
        case True{}:
          match f:
            case M.Folds{}:
              {==}
            case M.Drops{}:
              {==}
            case M.Unknown{}:
              {==}
        case False{}:
          match f:
            case M.Folds{}:
              match r:
                case True{}:
                  {==}
                case False{}:
                  {==}
            case M.Drops{}:
              {==}
            case M.Unknown{}:
              {==}
    case False{}:
      {==}

def Laws.model_is_spec(e, inl):
  match e:
    case M.Entry{+i, +c, +r, +f, +on}:
      %Equal.sym(Bool, M.elem(c, inl), Laws.member(c, inl), elem_member(c, inl)) : {M.when(on, M.when(_, M.Reaches{}, M.by_fold(f, r)), M.Off{}) == Laws.either(on, Laws.by_list(f, Laws.member(c, inl), r), M.Off{}) : M.Verdict}
      verdict_step(on, Laws.member(c, inl), f, r)

# One verdict joined onto the spec's reading of the rest.
def report_step(h: M.Verdict, ad: Bool, au: Bool, +legacy: Bool) -> {M.join(h, Laws.outcome_if(ad, M.Fails{}, Laws.outcome_if(au, Laws.outcome_if(legacy, M.Warns{}, M.Fails{}), M.Passes{})), legacy) == Laws.outcome_if(Bool.or(Laws.is_dropped(h), ad), M.Fails{}, Laws.outcome_if(Bool.or(Laws.is_unverified(h), au), Laws.outcome_if(legacy, M.Warns{}, M.Fails{}), M.Passes{})) : M.Outcome}:
  match h:
    case M.Reaches{}:
      {==}
    case M.Dropped{}:
      {==}
    case M.Unverified{}:
      match ad:
        case True{}:
          {==}
        case False{}:
          match au:
            case True{}:
              match legacy:
                case True{}:
                  {==}
                case False{}:
                  {==}
            case False{}:
              match legacy:
                case True{}:
                  {==}
                case False{}:
                  {==}
    case M.Off{}:
      {==}

def Laws.report_is_spec(vs, legacy):
  match vs:
    case Nil{}:
      {==}
    case Con{+h, +t}:
      %Equal.sym(M.Outcome, M.report(t, legacy), Laws.spec_report(t, legacy), Laws.report_is_spec(t, legacy)) : {M.join(h, _, legacy) == Laws.spec_report(h <> t, legacy) : M.Outcome}
      report_step(h, Laws.any_dropped(t), Laws.any_unverified(t), legacy)

def Laws.zero_weight_is_off(i, c, r, f, inl):
  {==}

def Laws.inline_reaches(i, c, r, f, inl, h):
  %Equal.sym(Bool, M.elem(c, inl), True{}, elem_is(c, inl, True{}, h)) : {M.when(_, M.Reaches{}, M.by_fold(f, r)) == M.Reaches{} : M.Verdict}
  {==}

# Both branches agree, so the flag does not matter.
def when_same(b: Bool, +v: M.Verdict) -> {M.when(b, v, v) == v : M.Verdict}:
  match b:
    case True{}:
      {==}
    case False{}:
      {==}

def Laws.folded_built_reaches(i, c, inl):
  when_same(M.elem(c, inl), M.Reaches{})

def Laws.folded_unbuildable_is_lost(i, c, inl, h):
  %Equal.sym(Bool, M.elem(c, inl), False{}, elem_is(c, inl, False{}, h)) : {M.when(_, M.Reaches{}, M.Dropped{}) == M.Dropped{} : M.Verdict}
  {==}

def Laws.dropped_list_loses(i, c, r, inl, h):
  %Equal.sym(Bool, M.elem(c, inl), False{}, elem_is(c, inl, False{}, h)) : {M.when(_, M.Reaches{}, M.Dropped{}) == M.Dropped{} : M.Verdict}
  {==}

def Laws.undeclared_is_unverified(i, c, r, inl, h):
  %Equal.sym(Bool, M.elem(c, inl), False{}, elem_is(c, inl, False{}, h)) : {M.when(_, M.Reaches{}, M.Unverified{}) == M.Unverified{} : M.Verdict}
  {==}

def Laws.lost_term_fails(t, legacy):
  {==}

def unverified_not_pass(o: M.Outcome, +legacy: Bool) -> {Laws.is_pass(M.unverified_on(o, legacy)) == False{} : Bool}:
  match o:
    case M.Passes{}:
      match legacy:
        case True{}:
          {==}
        case False{}:
          {==}
    case M.Warns{}:
      match legacy:
        case True{}:
          {==}
        case False{}:
          {==}
    case M.Fails{}:
      {==}

def Laws.unverified_is_never_a_pass(t, legacy):
  unverified_not_pass(M.report(t, legacy), legacy)

def unverified_off_fails(o: M.Outcome) -> {M.unverified_on(o, False{}) == M.Fails{} : M.Outcome}:
  match o:
    case M.Passes{}:
      {==}
    case M.Warns{}:
      {==}
    case M.Fails{}:
      {==}

def Laws.unverified_off_baseline_fails(t):
  unverified_off_fails(M.report(t, False{}))

def warn_twice(ad: Bool) -> {M.unverified_on(Laws.outcome_if(ad, M.Fails{}, M.Warns{}), True{}) == Laws.outcome_if(ad, M.Fails{}, M.Warns{}) : M.Outcome}:
  match ad:
    case True{}:
      {==}
    case False{}:
      {==}

# On the baseline an unverified term warns unless something earlier was lost.
def on_baseline(+t: +List<M.Verdict>) -> {M.unverified_on(M.report(t, True{}), True{}) == Laws.outcome_if(Laws.any_dropped(t), M.Fails{}, M.Warns{}) : M.Outcome}:
  match t:
    case Nil{}:
      {==}
    case Con{+h, +u}:
      match h:
        case M.Reaches{}:
          on_baseline(u)
        case M.Dropped{}:
          {==}
        case M.Unverified{}:
          %Equal.sym(M.Outcome, M.unverified_on(M.report(u, True{}), True{}), Laws.outcome_if(Laws.any_dropped(u), M.Fails{}, M.Warns{}), on_baseline(u)) : {M.unverified_on(_, True{}) == Laws.outcome_if(Laws.any_dropped(u), M.Fails{}, M.Warns{}) : M.Outcome}
          warn_twice(Laws.any_dropped(u))
        case M.Off{}:
          on_baseline(u)

def Laws.unverified_on_baseline_warns(t, h):
  %Equal.sym(M.Outcome, M.unverified_on(M.report(t, True{}), True{}), Laws.outcome_if(Laws.any_dropped(t), M.Fails{}, M.Warns{}), on_baseline(t)) : {_ == M.Warns{} : M.Outcome}
  %Equal.sym(Bool, Laws.any_dropped(t), False{}, h) : {Laws.outcome_if(_, M.Fails{}, M.Warns{}) == M.Warns{} : M.Outcome}
  {==}

def Laws.reached_changes_nothing(t, legacy):
  {==}

def Laws.off_changes_nothing(t, legacy):
  {==}
