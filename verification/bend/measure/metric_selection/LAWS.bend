import Base
import ./model.bend as M

# Intent for which metrics a run measures, stated independently of model.bend. The
# metrics an arm declares are exactly the ones computed and reported (owner directive
# 2026-11-18): none invented, none silently dropped, none counted twice. An explicit
# `metrics.compute` list is the whole answer, never merged with the flags; a name in it
# that the registry does not know, or a metric it names twice under two spellings,
# refuses the run. Without a list, each enabled `compute_*` flag that names a
# registered metric selects it, and nothing else is selected: an arm that switches every
# flag off measures nothing. The one default is the schema's default-on flags, which
# both an undeclared `metrics` block and `ValidationMetricsConfig.from_dict(None)` read.
# Validation inherits that selection unless `validation.scoring.compute` is declared;
# a declared list scores its registry names, leaves the strategy's emitted names to the
# strategy, and refuses a name nothing owns or a registry metric named twice. Owned by
# a human.
#
# Scope: proved of `MetricsMixin._extract_metrics_from_config` (training metrics) and
# `validation_metric_set` (the validation set the run builds its computer from and the
# audit's metric census reads), given their inputs. #3901 folds `validation.scoring.
# compute` into `metrics.compute` one cohort at a time; until every cohort is drained
# both surfaces are live and both are covered here. The differential test checks that
# `from_dict(None)` and an undeclared block select the same default.

def every_reg(ns: +List<M.Name>) -> Bool:
  match ns:
    case Nil{}:
      True{}
    case Con{+h, t}:
      match h:
        case M.Name{_, _, +r}:
          Bool.and(r, every_reg(t))

def names(ns: +List<M.Name>) -> +List<U32>:
  match ns:
    case Nil{}:
      []
    case Con{+h, t}:
      match h:
        case M.Name{+i, _, _}:
          i <> names(t)

def metric_of(ns: +List<M.Name>) -> +List<U32>:
  match ns:
    case Nil{}:
      []
    case Con{+h, t}:
      match h:
        case M.Name{_, +c, _}:
          c <> metric_of(t)

def member(+x: U32, xs: +List<U32>) -> Bool:
  match xs:
    case Nil{}:
      False{}
    case Con{h, t}:
      Bool.or(U32.is_eq(x, h), member(x, t))

# Some metric appears twice: one of them reappears later in the list.
def twice(cs: +List<U32>) -> Bool:
  match cs:
    case Nil{}:
      False{}
    case Con{+h, +t}:
      Bool.or(member(h, t), twice(t))

def keep(b: Bool, +m: U32, rest: +List<U32>) -> +List<U32>:
  match b:
    case True{}:
      m <> rest
    case False{}:
      rest

def enabled(fs: +List<M.Flag>) -> +List<U32>:
  match fs:
    case Nil{}:
      []
    case Con{+h, t}:
      match h:
        case M.Flag{+m, +o, +r}:
          keep(Bool.and(o, r), m, enabled(t))

def judge(b: Bool, ns: +List<M.Name>) -> M.Pick:
  match b:
    case True{}:
      M.Chosen{names(ns)}
    case False{}:
      M.Raise{}

def spec_select(ns: +List<M.Name>, fs: +List<M.Flag>) -> M.Pick:
  match ns:
    case Nil{}:
      M.Chosen{enabled(fs)}
    case Con{+h, +t}:
      judge(Bool.and(every_reg(h <> t), Bool.not(twice(metric_of(h <> t)))), h <> t)

def is_registry(o: M.Owner) -> Bool:
  match o:
    case M.Registered{}:
      True{}
    case M.Emitted{}:
      False{}
    case M.Unowned{}:
      False{}

def is_unowned(o: M.Owner) -> Bool:
  match o:
    case M.Registered{}:
      False{}
    case M.Emitted{}:
      False{}
    case M.Unowned{}:
      True{}

def any_unowned(vs: +List<M.VName>) -> Bool:
  match vs:
    case Nil{}:
      False{}
    case Con{+h, t}:
      match h:
        case M.VName{_, _, +o}:
          Bool.or(is_unowned(o), any_unowned(t))

def registry_ids(vs: +List<M.VName>) -> +List<U32>:
  match vs:
    case Nil{}:
      []
    case Con{+h, t}:
      match h:
        case M.VName{+i, _, +o}:
          keep(is_registry(o), i, registry_ids(t))

def registry_metrics(vs: +List<M.VName>) -> +List<U32>:
  match vs:
    case Nil{}:
      []
    case Con{+h, t}:
      match h:
        case M.VName{_, +c, +o}:
          keep(is_registry(o), c, registry_metrics(t))

def vjudge(b: Bool, +vs: +List<M.VName>) -> M.Pick:
  match b:
    case True{}:
      M.Chosen{registry_ids(vs)}
    case False{}:
      M.Raise{}

def spec_vselect(sc: M.Scoring, +ns: +List<M.Name>, +fs: +List<M.Flag>) -> M.Pick:
  match sc:
    case M.Inherit{}:
      spec_select(ns, fs)
    case M.Declared{+vs}:
      vjudge(Bool.and(Bool.not(any_unowned(vs)), Bool.not(twice(registry_metrics(vs)))), vs)

# The training selection is exactly what the intent says, for every arm.
law model_is_spec:
  for +ns: +List<M.Name>
  for +fs: +List<M.Flag>
  {M.select(ns, fs) == spec_select(ns, fs) : M.Pick}

# The validation selection is exactly what the intent says, for every arm.
law validation_is_spec:
  for sc: M.Scoring
  for +ns: +List<M.Name>
  for +fs: +List<M.Flag>
  {M.vselect(sc, ns, fs) == spec_vselect(sc, ns, fs) : M.Pick}

# A non-empty compute list is never merged with, or overridden by, the flags.
law list_ignores_flags:
  for +h: M.Name
  for +t: +List<M.Name>
  for +fs: +List<M.Flag>
  {M.select(h <> t, fs) == M.select(h <> t, []) : M.Pick}

# A compute list of distinct registered metrics is measured as written.
law registered_list_is_the_answer:
  for +h: M.Name
  for +t: +List<M.Name>
  for +fs: +List<M.Flag>
  for hr: {every_reg(h <> t) == True{} : Bool}
  for hd: {twice(metric_of(h <> t)) == False{} : Bool}
  {M.select(h <> t, fs) == M.Chosen{names(h <> t)} : M.Pick}

# One unregistered name in the compute list refuses the run: never a silently
# missing column.
law unknown_listed_name_raises:
  for +h: M.Name
  for +t: +List<M.Name>
  for +fs: +List<M.Flag>
  for hr: {every_reg(h <> t) == False{} : Bool}
  {M.select(h <> t, fs) == M.Raise{} : M.Pick}

# A metric the compute list names twice, under any spelling, refuses the run.
law repeated_listed_metric_raises:
  for +h: M.Name
  for +t: +List<M.Name>
  for +fs: +List<M.Flag>
  for hd: {twice(metric_of(h <> t)) == True{} : Bool}
  {M.select(h <> t, fs) == M.Raise{} : M.Pick}

# A flag that is off, or names no registered metric, never selects anything:
# adding one leaves the selection unchanged.
law dead_flag_selects_nothing:
  for +m: U32
  for +o: Bool
  for +r: Bool
  for +fs: +List<M.Flag>
  for hd: {Bool.and(o, r) == False{} : Bool}
  {M.select([], M.Flag{m, o, r} <> fs) == M.select([], fs) : M.Pick}

# An arm whose flags select nothing measures nothing: no metric is invented.
law nothing_declared_measures_nothing:
  for +fs: +List<M.Flag>
  for he: {enabled(fs) == [] : +List<U32>}
  {M.select([], fs) == M.Chosen{[]} : M.Pick}

# Undeclared validation scoring measures what training selects.
law undeclared_scoring_inherits:
  for +ns: +List<M.Name>
  for +fs: +List<M.Flag>
  {M.vselect(M.Inherit{}, ns, fs) == M.select(ns, fs) : M.Pick}

# A declared empty scoring list scores no registry metric.
law empty_scoring_scores_nothing:
  for +ns: +List<M.Name>
  for +fs: +List<M.Flag>
  {M.vselect(M.Declared{[]}, ns, fs) == M.Chosen{[]} : M.Pick}

# A scoring name nothing owns refuses the run, whatever the strategy declares.
law unowned_scoring_name_raises:
  for +i: U32
  for +c: U32
  for +t: +List<M.VName>
  for +ns: +List<M.Name>
  for +fs: +List<M.Flag>
  {M.vselect(M.Declared{M.VName{i, c, M.Unowned{}} <> t}, ns, fs) == M.Raise{} : M.Pick}

# A name the strategy emits is the strategy's to write: the computer does not score it.
law emitted_name_is_left_to_the_strategy:
  for +i: U32
  for +c: U32
  for +t: +List<M.VName>
  for +ns: +List<M.Name>
  for +fs: +List<M.Flag>
  {M.vselect(M.Declared{M.VName{i, c, M.Emitted{}} <> t}, ns, fs) == M.vselect(M.Declared{t}, ns, fs) : M.Pick}

# A registry metric the scoring list names twice refuses the run.
law repeated_scoring_metric_raises:
  for +i: U32
  for +j: U32
  for +c: U32
  for +ns: +List<M.Name>
  for +fs: +List<M.Flag>
  {M.vselect(M.Declared{[M.VName{i, c, M.Registered{}}, M.VName{j, c, M.Registered{}}]}, ns, fs) == M.Raise{} : M.Pick}
