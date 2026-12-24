import Base

# Which metrics a run measures, as two decisions. Training (MetricsMixin.
# _extract_metrics_from_config): a non-empty `metrics.compute` list is the answer and
# raises on an unregistered name or a metric named twice; otherwise each enabled schema
# `compute_*` flag selects its metric when the registry knows it, and nothing more.
# Validation (validation_metric_set): an undeclared `validation.scoring.compute`
# inherits the training selection; a declared one scores its registry names and raises
# on a name nothing owns or a registry metric named twice. Python supplies, per name,
# its id, its canonical-metric id, and whether the registry (or the strategy) owns it.

type Flag is Data:
  Flag{metric: U32, on: Bool, reg: Bool}

type Name is Data:
  Name{id: U32, canon: U32, reg: Bool}

type Pick is Data:
  Chosen{names: +List<U32>}
  Raise{}

type Owner is Data:
  Registered{}
  Emitted{}
  Unowned{}

type VName is Data:
  VName{id: U32, canon: U32, owner: Owner}

type Scoring is Data:
  Inherit{}
  Declared{vs: +List<VName>}

def elem(+x: U32, xs: +List<U32>) -> Bool:
  match xs:
    case Nil{}:
      False{}
    case Con{+h, +t}:
      U32.is_eq(x, h) || elem(x, t)

def repeats(cs: +List<U32>) -> Bool:
  match cs:
    case Nil{}:
      False{}
    case Con{+h, +t}:
      elem(h, t) || repeats(t)

def all_reg(ns: +List<Name>) -> Bool:
  match ns:
    case Nil{}:
      True{}
    case Con{+h, +t}:
      match h:
        case Name{_, _, +r}:
          r && all_reg(t)

def ids(ns: +List<Name>) -> +List<U32>:
  match ns:
    case Nil{}:
      []
    case Con{+h, +t}:
      match h:
        case Name{+i, _, _}:
          i <> ids(t)

def canons(ns: +List<Name>) -> +List<U32>:
  match ns:
    case Nil{}:
      []
    case Con{+h, +t}:
      match h:
        case Name{_, +c, _}:
          c <> canons(t)

def take(b: Bool, +m: U32, rest: +List<U32>) -> +List<U32>:
  match b:
    case True{}:
      m <> rest
    case False{}:
      rest

def from_flags(fs: +List<Flag>) -> +List<U32>:
  match fs:
    case Nil{}:
      []
    case Con{+h, +t}:
      match h:
        case Flag{+m, +o, +r}:
          take(o && r, m, from_flags(t))

def strict(b: Bool, ns: +List<Name>) -> Pick:
  match b:
    case True{}:
      Chosen{ids(ns)}
    case False{}:
      Raise{}

def select(ns: +List<Name>, fs: +List<Flag>) -> Pick:
  match ns:
    case Nil{}:
      Chosen{from_flags(fs)}
    case Con{+h, +t}:
      strict(all_reg(h <> t) && Bool.not(repeats(canons(h <> t))), h <> t)

def owned(o: Owner) -> Bool:
  match o:
    case Registered{}:
      True{}
    case Emitted{}:
      True{}
    case Unowned{}:
      False{}

def all_owned(vs: +List<VName>) -> Bool:
  match vs:
    case Nil{}:
      True{}
    case Con{+h, +t}:
      match h:
        case VName{_, _, +o}:
          owned(o) && all_owned(t)

def keep_if_reg(o: Owner, +x: U32, rest: +List<U32>) -> +List<U32>:
  match o:
    case Registered{}:
      x <> rest
    case Emitted{}:
      rest
    case Unowned{}:
      rest

def reg_ids(vs: +List<VName>) -> +List<U32>:
  match vs:
    case Nil{}:
      []
    case Con{+h, +t}:
      match h:
        case VName{+i, _, +o}:
          keep_if_reg(o, i, reg_ids(t))

def reg_canons(vs: +List<VName>) -> +List<U32>:
  match vs:
    case Nil{}:
      []
    case Con{+h, +t}:
      match h:
        case VName{_, +c, +o}:
          keep_if_reg(o, c, reg_canons(t))

def vstrict(b: Bool, vs: +List<VName>) -> Pick:
  match b:
    case True{}:
      Chosen{reg_ids(vs)}
    case False{}:
      Raise{}

def vselect(sc: Scoring, +ns: +List<Name>, +fs: +List<Flag>) -> Pick:
  match sc:
    case Inherit{}:
      select(ns, fs)
    case Declared{+vs}:
      match vs:
        case Nil{}:
          Chosen{[]}
        case Con{+h, +t}:
          vstrict(all_owned(h <> t) && Bool.not(repeats(reg_canons(h <> t))), h <> t)
