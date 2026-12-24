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

def repeats_twice(cs: +List<U32>) -> {M.repeats(cs) == Laws.twice(cs) : Bool}:
  match cs:
    case Nil{}:
      {==}
    case Con{+h, +t}:
      %Equal.sym(Bool, M.repeats(t), Laws.twice(t), repeats_twice(t)) : {Bool.or(M.elem(h, t), _) == Laws.twice(h <> t) : Bool}
      %Equal.sym(Bool, M.elem(h, t), Laws.member(h, t), elem_member(h, t)) : {Bool.or(_, Laws.twice(t)) == Laws.twice(h <> t) : Bool}
      {==}

def all_reg_every(ns: +List<M.Name>) -> {M.all_reg(ns) == Laws.every_reg(ns) : Bool}:
  match ns:
    case Nil{}:
      {==}
    case Con{+h, +t}:
      match h:
        case M.Name{+i, +c, +r}:
          %all_reg_every(t) : {Bool.and(r, M.all_reg(t)) == Bool.and(r, _) : Bool}
          {==}

def ids_names(ns: +List<M.Name>) -> {M.ids(ns) == Laws.names(ns) : +List<U32>}:
  match ns:
    case Nil{}:
      {==}
    case Con{+h, +t}:
      match h:
        case M.Name{+i, +c, +r}:
          %ids_names(t) : {i <> M.ids(t) == i <> _ : +List<U32>}
          {==}

def canons_metric(ns: +List<M.Name>) -> {M.canons(ns) == Laws.metric_of(ns) : +List<U32>}:
  match ns:
    case Nil{}:
      {==}
    case Con{+h, +t}:
      match h:
        case M.Name{+i, +c, +r}:
          %canons_metric(t) : {c <> M.canons(t) == c <> _ : +List<U32>}
          {==}

def take_keep(b: Bool, +m: U32, +rest: +List<U32>) -> {M.take(b, m, rest) == Laws.keep(b, m, rest) : +List<U32>}:
  match b:
    case True{}:
      {==}
    case False{}:
      {==}

def flags_enabled(fs: +List<M.Flag>) -> {M.from_flags(fs) == Laws.enabled(fs) : +List<U32>}:
  match fs:
    case Nil{}:
      {==}
    case Con{+h, +t}:
      match h:
        case M.Flag{+m, +o, +r}:
          %flags_enabled(t) : {M.take(Bool.and(o, r), m, M.from_flags(t)) == Laws.keep(Bool.and(o, r), m, _) : +List<U32>}
          take_keep(Bool.and(o, r), m, M.from_flags(t))

def strict_judge(b: Bool, +ns: +List<M.Name>) -> {M.strict(b, ns) == Laws.judge(b, ns) : M.Pick}:
  match b:
    case True{}:
      %ids_names(ns) : {M.Chosen{M.ids(ns)} == M.Chosen{_} : M.Pick}
      {==}
    case False{}:
      {==}

def Laws.model_is_spec(ns, fs):
  match ns:
    case Nil{}:
      %flags_enabled(fs) : {M.Chosen{M.from_flags(fs)} == M.Chosen{_} : M.Pick}
      {==}
    case Con{+h, +t}:
      %Equal.sym(+List<U32>, M.canons(h <> t), Laws.metric_of(h <> t), canons_metric(h <> t)) : {M.strict(Bool.and(M.all_reg(h <> t), Bool.not(M.repeats(_))), h <> t) == Laws.spec_select(h <> t, fs) : M.Pick}
      %Equal.sym(Bool, M.repeats(Laws.metric_of(h <> t)), Laws.twice(Laws.metric_of(h <> t)), repeats_twice(Laws.metric_of(h <> t))) : {M.strict(Bool.and(M.all_reg(h <> t), Bool.not(_)), h <> t) == Laws.spec_select(h <> t, fs) : M.Pick}
      %Equal.sym(Bool, M.all_reg(h <> t), Laws.every_reg(h <> t), all_reg_every(h <> t)) : {M.strict(Bool.and(_, Bool.not(Laws.twice(Laws.metric_of(h <> t)))), h <> t) == Laws.spec_select(h <> t, fs) : M.Pick}
      strict_judge(Bool.and(Laws.every_reg(h <> t), Bool.not(Laws.twice(Laws.metric_of(h <> t)))), h <> t)

# Validation: the model's all-owned / keep-if-registered against the spec's
# any-unowned / keep-by-predicate.
def own_step(o: M.Owner, y: Bool) -> {Bool.and(M.owned(o), Bool.not(y)) == Bool.not(Bool.or(Laws.is_unowned(o), y)) : Bool}:
  match o:
    case M.Registered{}:
      {==}
    case M.Emitted{}:
      {==}
    case M.Unowned{}:
      {==}

def all_owned_any(vs: +List<M.VName>) -> {M.all_owned(vs) == Bool.not(Laws.any_unowned(vs)) : Bool}:
  match vs:
    case Nil{}:
      {==}
    case Con{+h, +t}:
      match h:
        case M.VName{+i, +c, +o}:
          %Equal.sym(Bool, M.all_owned(t), Bool.not(Laws.any_unowned(t)), all_owned_any(t)) : {Bool.and(M.owned(o), _) == Bool.not(Bool.or(Laws.is_unowned(o), Laws.any_unowned(t))) : Bool}
          own_step(o, Laws.any_unowned(t))

def keep_reg(o: M.Owner, +x: U32, +rest: +List<U32>) -> {M.keep_if_reg(o, x, rest) == Laws.keep(Laws.is_registry(o), x, rest) : +List<U32>}:
  match o:
    case M.Registered{}:
      {==}
    case M.Emitted{}:
      {==}
    case M.Unowned{}:
      {==}

def reg_ids_registry(vs: +List<M.VName>) -> {M.reg_ids(vs) == Laws.registry_ids(vs) : +List<U32>}:
  match vs:
    case Nil{}:
      {==}
    case Con{+h, +t}:
      match h:
        case M.VName{+i, +c, +o}:
          %Equal.sym(+List<U32>, M.reg_ids(t), Laws.registry_ids(t), reg_ids_registry(t)) : {M.keep_if_reg(o, i, _) == Laws.keep(Laws.is_registry(o), i, Laws.registry_ids(t)) : +List<U32>}
          keep_reg(o, i, Laws.registry_ids(t))

def reg_canons_registry(vs: +List<M.VName>) -> {M.reg_canons(vs) == Laws.registry_metrics(vs) : +List<U32>}:
  match vs:
    case Nil{}:
      {==}
    case Con{+h, +t}:
      match h:
        case M.VName{+i, +c, +o}:
          %Equal.sym(+List<U32>, M.reg_canons(t), Laws.registry_metrics(t), reg_canons_registry(t)) : {M.keep_if_reg(o, c, _) == Laws.keep(Laws.is_registry(o), c, Laws.registry_metrics(t)) : +List<U32>}
          keep_reg(o, c, Laws.registry_metrics(t))

def vstrict_vjudge(b: Bool, +vs: +List<M.VName>) -> {M.vstrict(b, vs) == Laws.vjudge(b, vs) : M.Pick}:
  match b:
    case True{}:
      %Equal.sym(+List<U32>, M.reg_ids(vs), Laws.registry_ids(vs), reg_ids_registry(vs)) : {M.Chosen{_} == M.Chosen{Laws.registry_ids(vs)} : M.Pick}
      {==}
    case False{}:
      {==}

def Laws.validation_is_spec(sc, ns, fs):
  match sc:
    case M.Inherit{}:
      Laws.model_is_spec(ns, fs)
    case M.Declared{+vs}:
      match vs:
        case Nil{}:
          {==}
        case Con{+h, +t}:
          %Equal.sym(+List<U32>, M.reg_canons(h <> t), Laws.registry_metrics(h <> t), reg_canons_registry(h <> t)) : {M.vstrict(Bool.and(M.all_owned(h <> t), Bool.not(M.repeats(_))), h <> t) == Laws.spec_vselect(M.Declared{h <> t}, ns, fs) : M.Pick}
          %Equal.sym(Bool, M.repeats(Laws.registry_metrics(h <> t)), Laws.twice(Laws.registry_metrics(h <> t)), repeats_twice(Laws.registry_metrics(h <> t))) : {M.vstrict(Bool.and(M.all_owned(h <> t), Bool.not(_)), h <> t) == Laws.spec_vselect(M.Declared{h <> t}, ns, fs) : M.Pick}
          %Equal.sym(Bool, M.all_owned(h <> t), Bool.not(Laws.any_unowned(h <> t)), all_owned_any(h <> t)) : {M.vstrict(Bool.and(_, Bool.not(Laws.twice(Laws.registry_metrics(h <> t)))), h <> t) == Laws.spec_vselect(M.Declared{h <> t}, ns, fs) : M.Pick}
          vstrict_vjudge(Bool.and(Bool.not(Laws.any_unowned(h <> t)), Bool.not(Laws.twice(Laws.registry_metrics(h <> t)))), h <> t)

def Laws.list_ignores_flags(h, t, fs):
  {==}

def Laws.dead_flag_selects_nothing(m, o, r, fs, hd):
  %Equal.sym(Bool, Bool.and(o, r), False{}, hd) : {M.Chosen{M.take(_, m, M.from_flags(fs))} == M.select([], fs) : M.Pick}
  {==}

# Laws proven against the model directly (no model_is_spec), so each rejects the
# bug it names on its own.
def allreg_is(+ns: +List<M.Name>, b: Bool, h: {Laws.every_reg(ns) == b : Bool}) -> {M.all_reg(ns) == b : Bool}:
  %Equal.sym(Bool, M.all_reg(ns), Laws.every_reg(ns), all_reg_every(ns)) : {_ == b : Bool}
  h

def repeats_is(+ns: +List<M.Name>, b: Bool, h: {Laws.twice(Laws.metric_of(ns)) == b : Bool}) -> {M.repeats(M.canons(ns)) == b : Bool}:
  %Equal.sym(+List<U32>, M.canons(ns), Laws.metric_of(ns), canons_metric(ns)) : {M.repeats(_) == b : Bool}
  %Equal.sym(Bool, M.repeats(Laws.metric_of(ns)), Laws.twice(Laws.metric_of(ns)), repeats_twice(Laws.metric_of(ns))) : {_ == b : Bool}
  h

def from_flags_is(+fs: +List<M.Flag>, h: {Laws.enabled(fs) == [] : +List<U32>}) -> {M.from_flags(fs) == [] : +List<U32>}:
  %Equal.sym(+List<U32>, M.from_flags(fs), Laws.enabled(fs), flags_enabled(fs)) : {_ == [] : +List<U32>}
  h

def and_false(a: Bool) -> {Bool.and(a, False{}) == False{} : Bool}:
  match a:
    case True{}:
      {==}
    case False{}:
      {==}

def Laws.registered_list_is_the_answer(h, t, fs, hr, hd):
  %Equal.sym(Bool, M.repeats(M.canons(h <> t)), False{}, repeats_is(h <> t, False{}, hd)) : {M.strict(Bool.and(M.all_reg(h <> t), Bool.not(_)), h <> t) == M.Chosen{Laws.names(h <> t)} : M.Pick}
  %Equal.sym(Bool, M.all_reg(h <> t), True{}, allreg_is(h <> t, True{}, hr)) : {M.strict(Bool.and(_, True{}), h <> t) == M.Chosen{Laws.names(h <> t)} : M.Pick}
  %ids_names(h <> t) : {M.Chosen{M.ids(h <> t)} == M.Chosen{_} : M.Pick}
  {==}

def Laws.unknown_listed_name_raises(h, t, fs, hr):
  %Equal.sym(Bool, M.all_reg(h <> t), False{}, allreg_is(h <> t, False{}, hr)) : {M.strict(Bool.and(_, Bool.not(M.repeats(M.canons(h <> t)))), h <> t) == M.Raise{} : M.Pick}
  {==}

def Laws.repeated_listed_metric_raises(h, t, fs, hd):
  %Equal.sym(Bool, M.repeats(M.canons(h <> t)), True{}, repeats_is(h <> t, True{}, hd)) : {M.strict(Bool.and(M.all_reg(h <> t), Bool.not(_)), h <> t) == M.Raise{} : M.Pick}
  %Equal.sym(Bool, Bool.and(M.all_reg(h <> t), False{}), False{}, and_false(M.all_reg(h <> t))) : {M.strict(_, h <> t) == M.Raise{} : M.Pick}
  {==}

def Laws.nothing_declared_measures_nothing(fs, he):
  %Equal.sym(+List<U32>, M.from_flags(fs), [], from_flags_is(fs, he)) : {M.Chosen{_} == M.Chosen{[]} : M.Pick}
  {==}

def Laws.undeclared_scoring_inherits(ns, fs):
  {==}

def Laws.empty_scoring_scores_nothing(ns, fs):
  {==}

def Laws.unowned_scoring_name_raises(i, c, t, ns, fs):
  {==}

def vstrict_emitted(b: Bool, +i: U32, +c: U32, +rest: +List<M.VName>) -> {M.vstrict(b, M.VName{i, c, M.Emitted{}} <> rest) == M.vstrict(b, rest) : M.Pick}:
  match b:
    case True{}:
      {==}
    case False{}:
      {==}

def Laws.emitted_name_is_left_to_the_strategy(i, c, t, ns, fs):
  match t:
    case Nil{}:
      {==}
    case Con{+h, +u}:
      vstrict_emitted(Bool.and(M.all_owned(h <> u), Bool.not(M.repeats(M.reg_canons(h <> u)))), i, c, h <> u)

def bool_cmp_refl(b: Bool) -> {Bool.cmp(b, b) == EQ{} : Cmp}:
  match b:
    case True{}:
      {==}
    case False{}:
      {==}

def word_cmp_refl(n: Nat, +w: Word(n)) -> {Word.cmp(n, w, w) == EQ{} : Cmp}:
  match n:
    case 0n:
      {==}
    case 1n+p:
      match w:
        case WCon{+b, +t}:
          %Equal.sym(Cmp, Word.cmp(p, t, t), EQ{}, word_cmp_refl(p, t)) : {Word.cmp.fin(b, b, _) == EQ{} : Cmp}
          bool_cmp_refl(b)

def u32_eq_refl(+x: U32) -> {U32.is_eq(x, x) == True{} : Bool}:
  match x:
    case U32{+w}:
      %Equal.sym(Cmp, Word.cmp(32n, w, w), EQ{}, word_cmp_refl(32n, w)) : {Cmp.is_eq(_) == True{} : Bool}
      {==}

def Laws.repeated_scoring_metric_raises(i, j, c, ns, fs):
  %Equal.sym(Bool, U32.is_eq(c, c), True{}, u32_eq_refl(c)) : {M.vstrict(Bool.not(Bool.or(Bool.or(_, False{}), Bool.or(False{}, False{}))), [M.VName{i, c, M.Registered{}}, M.VName{j, c, M.Registered{}}]) == M.Raise{} : M.Pick}
  {==}
