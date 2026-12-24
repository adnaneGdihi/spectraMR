import Base

# One declared image-loss name, as the Python side resolves it: its position in
# the declaration, its canonical-name id (aliases collapse), and whether the
# loss registry can build it under its raw spelling.
type Entry is Data:
  Entry{idx: U32, canon: U32, reg: Bool}

def elem(+x: U32, xs: +List<U32>) -> Bool:
  match xs:
    case Nil{}:
      False{}
    case Con{h, t}:
      U32.is_eq(x, h) || elem(x, t)

def reaches(e: Entry, +inl: +List<U32>, +folds: Bool) -> Bool:
  match e:
    case Entry{_, +c, +r}:
      elem(c, inl) || (folds && r)

def keep(b: Bool, e: Entry, rest: +List<Entry>) -> +List<Entry>:
  match b:
    case True{}:
      rest
    case False{}:
      e <> rest

# Mirrors loss_folding.unreachable_image_losses: the declared names that reach
# the objective by neither route, in declaration order.
def unreachable(es: +List<Entry>, +inl: +List<U32>, +folds: Bool) -> +List<Entry>:
  match es:
    case Nil{}:
      []
    case Con{+h, t}:
      keep(reaches(h, inl, folds), h, unreachable(t, inl, folds))

# A weight as the fold sees it: none written, written as zero, or a nonzero value
# (an id Python assigns per distinct value).
type W is Data:
  Undeclared{}
  ZeroWeight{}
  Weight{v: U32}

# One builder module the fold is handed: its position, canonical-name id, the
# curriculum override, the declared weight-table entry for its canonical name, and
# whether the warm-up gate holds that name at this iteration.
type FEntry is Data:
  FEntry{idx: U32, canon: U32, sched: W, decl: W, held: Bool}

type Term is Data:
  Term{idx: U32, v: U32}

type Plan is Data:
  Refused{}
  Folds{ts: +List<Term>}

# Mirrors weights.resolve_loss_weight: the gate zeroes a declared weight, never
# declares one.
def hold(h: Bool, d: W) -> W:
  match h:
    case True{}:
      match d:
        case Undeclared{}:
          Undeclared{}
        case ZeroWeight{}:
          ZeroWeight{}
        case Weight{_}:
          ZeroWeight{}
    case False{}:
      d

def eff(s: W, d: W, h: Bool) -> W:
  match s:
    case Undeclared{}:
      hold(h, d)
    case ZeroWeight{}:
      ZeroWeight{}
    case Weight{+v}:
      Weight{v}

def add_term(i: U32, w: W, p: Plan) -> Plan:
  match w:
    case Undeclared{}:
      Refused{}
    case ZeroWeight{}:
      p
    case Weight{+v}:
      match p:
        case Refused{}:
          Refused{}
        case Folds{+ts}:
          Folds{Term{i, v} <> ts}

def pick(b: Bool, +p: Plan, +q: Plan) -> Plan:
  match b:
    case True{}:
      p
    case False{}:
      q

# Mirrors loss_folding.fold_weights: inline names are skipped, a second spelling of
# a folded canonical name refuses, and every other module contributes the weight
# resolve_loss_weight applies (refusing when none is declared, skipped when zero).
def fold(es: +List<FEntry>, +inl: +List<U32>, +seen: +List<U32>) -> Plan:
  match es:
    case Nil{}:
      Folds{[]}
    case Con{+h, +t}:
      match h:
        case FEntry{+i, +c, +s, +d, +h}:
          pick(elem(c, inl), fold(t, inl, seen), pick(elem(c, seen), Refused{}, add_term(i, eff(s, d, h), fold(t, inl, c <> seen))))
