import Base

# loss_folding.unreachable_losses as a per-entry decision, and the ownership witnesses'
# verdict over those decisions. Python supplies, per declared entry: its canonical-name
# id, whether the registry builds it, how the resolved strategy treats its list
# (list_folding: folded, dropped or undeclared), and whether its weight-table weight is
# nonzero. Per witness it supplies whether the strategy is on the legacy baseline.

type Fold is Data:
  Folds{}
  Drops{}
  Unknown{}

type Entry is Data:
  Entry{idx: U32, canon: U32, reg: Bool, fold: Fold, on: Bool}

type Verdict is Data:
  Reaches{}
  Dropped{}
  Unverified{}
  Off{}

type Outcome is Data:
  Passes{}
  Warns{}
  Fails{}

def elem(+x: U32, xs: +List<U32>) -> Bool:
  match xs:
    case Nil{}:
      False{}
    case Con{+h, +t}:
      U32.is_eq(x, h) || elem(x, t)

def by_fold(f: Fold, r: Bool) -> Verdict:
  match f:
    case Folds{}:
      match r:
        case True{}:
          Reaches{}
        case False{}:
          Dropped{}
    case Drops{}:
      Dropped{}
    case Unknown{}:
      Unverified{}

def when(b: Bool, +p: Verdict, +q: Verdict) -> Verdict:
  match b:
    case True{}:
      p
    case False{}:
      q

def verdict(e: Entry, +inl: +List<U32>) -> Verdict:
  match e:
    case Entry{_, +c, +r, +f, +on}:
      when(on, when(elem(c, inl), Reaches{}, by_fold(f, r)), Off{})

def otherwise(b: Bool, +p: Outcome, +q: Outcome) -> Outcome:
  match b:
    case True{}:
      p
    case False{}:
      q

# An unverified entry on a verdict that has not already failed.
def unverified_on(o: Outcome, +legacy: Bool) -> Outcome:
  match o:
    case Fails{}:
      Fails{}
    case Passes{}:
      otherwise(legacy, Warns{}, Fails{})
    case Warns{}:
      otherwise(legacy, Warns{}, Fails{})

def join(v: Verdict, o: Outcome, +legacy: Bool) -> Outcome:
  match v:
    case Reaches{}:
      o
    case Off{}:
      o
    case Dropped{}:
      Fails{}
    case Unverified{}:
      unverified_on(o, legacy)

# Mirrors loss_ownership_checks.ownership_outcome over the entries' verdicts.
def report(vs: +List<Verdict>, +legacy: Bool) -> Outcome:
  match vs:
    case Nil{}:
      Passes{}
    case Con{+h, +t}:
      join(h, report(t, legacy), legacy)
