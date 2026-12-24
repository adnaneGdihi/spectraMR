import Base

# A resolved weight: zero, or a nonzero value (an id Python assigns per distinct float).
type Val is Data:
  NoWeight{}
  Weighs{v: U32}

# What the weight table holds for the term's canonical name: a declaration (enabled,
# weight), only a `lambda_<name>` schema default, or nothing at all.
type Entry is Data:
  Declared{en: Bool, w: Val}
  SchemaDefault{w: Val}
  Nowhere{}

# The live `loss_schedule` curriculum override for the term, if any.
type Sched is Data:
  Unscheduled{}
  Scheduled{w: Val}

# The warm-up set: the default one (`warmup_losses` unwritten), or the list the arm
# wrote, with whether the term's canonical name is on it.
type WSet is Data:
  DefaultSet{}
  Written{has: Bool}

type Iter is Data:
  NoIter{}
  At{n: U32}

# The reader: `_get_loss_weight` with the iteration its caller passes (or none), or
# `_live_loss_weight` at the live loop iteration.
type Call is Data:
  Get{it: Iter}
  Live{n: U32}

type Out is Data:
  NeedsIteration{}
  Raise{}
  Applied{w: Val}

# Mirrors build_loss_weight_table's `warmup_gated`: membership in the written list,
# else in the default set.
def gated(+d: Bool, l: WSet) -> Bool:
  match l:
    case DefaultSet{}:
      d
    case Written{+h}:
      h

# Mirrors LossWeightTable.warmup_holds.
def holds(+g: Bool, +n: U32, +wi: U32) -> Bool:
  Bool.and(g, U32.is_lt(n, wi))

def unless(h: Bool, +w: Val) -> Val:
  match h:
    case True{}:
      NoWeight{}
    case False{}:
      w

# Mirrors resolve_loss_weight after the schedule, behind _live_loss_weight's
# _live_weight_is_declared guard: disabled weighs zero and the gate zeroes a declared
# or schema-default weight. The live reader takes no schema default: a name the arm
# does not write raises there (refuse_unwritten_live_loss). A name with no declaration
# and no schema field raises in both readers.
def from_table(e: Entry, +h: Bool, +only: Bool) -> Out:
  match e:
    case Declared{+en, +w}:
      match en:
        case True{}:
          Applied{unless(h, w)}
        case False{}:
          Applied{NoWeight{}}
    case SchemaDefault{+w}:
      match only:
        case True{}:
          Raise{}
        case False{}:
          Applied{unless(h, w)}
    case Nowhere{}:
      match only:
        case True{}:
          Raise{}
        case False{}:
          Raise{}

def resolve(s: Sched, +e: Entry, +h: Bool, +only: Bool) -> Out:
  match s:
    case Scheduled{+w}:
      Applied{w}
    case Unscheduled{}:
      from_table(e, h, only)

# Mirrors BaseTrainingStrategy._get_loss_weight / _live_loss_weight over
# resolve_loss_weight: the gate reads the iteration the reader is given.
def weight(c: Call, +wi: U32, +d: Bool, +l: WSet, +s: Sched, +e: Entry) -> Out:
  match c:
    case Get{+it}:
      match it:
        case NoIter{}:
          NeedsIteration{}
        case At{+n}:
          resolve(s, e, holds(gated(d, l), n, wi), False{})
    case Live{+n}:
      resolve(s, e, holds(gated(d, l), n, wi), True{})

# One term of an objective: live (enabled at a nonzero weight) and warm-up gated.
type Term is Data:
  Term{live: Bool, gated: Bool}

type Verdict is Data:
  Admit{}
  Refuse{}

def any_live(ts: +List<Term>) -> Bool:
  match ts:
    case Nil{}:
      False{}
    case Con{+h, +t}:
      match h:
        case Term{+lv, _}:
          Bool.or(lv, any_live(t))

def live_all_gated(ts: +List<Term>) -> Bool:
  match ts:
    case Nil{}:
      True{}
    case Con{+h, +t}:
      match h:
        case Term{+lv, +g}:
          match lv:
            case True{}:
              Bool.and(g, live_all_gated(t))
            case False{}:
              live_all_gated(t)

def when(b: Bool) -> Verdict:
  match b:
    case True{}:
      Refuse{}
    case False{}:
      Admit{}

# Mirrors _refuse_default_gated_stage_loss (pipeline_strategy.py) and
# _refuse_default_gated_reconstruction (unified_vae.py): an authored warm-up admits;
# otherwise refuse when the window is open, some term is live and every live term
# is gated.
def refusal(+authored: Bool, +wi: U32, +ts: +List<Term>) -> Verdict:
  match authored:
    case True{}:
      Admit{}
    case False{}:
      when(Bool.and(U32.is_lt(0, wi), Bool.and(any_live(ts), live_all_gated(ts))))
