import Base
import ./model.bend as M

# Intent: a loss term is held by warm-up only through the one warm-up owner, the loss
# weight table (owner approval 2026-11-21, plan Phase 3 "B4"; non-negotiables 3, 16, 17;
# constitution Article 6). A gated term weighs zero before the warm-up end and its
# resolved weight from then on; the gate reads the iteration the reader is given, and a
# strategy reader without one refuses rather than defaulting (bulk fix B0-4). Where the
# arm writes no warm-up list, only the default set is gated; a written list replaces it.
# A curriculum schedule supersedes the gate and a disabled term weighs zero. A name with
# no declaration and no schema `lambda_` field is refused by both readers, the live
# per-step one included (owner 2026-11-22), never weighed at a guess. One with only a
# schema default takes that default under the static reader, held by the same gate (the
# one default Article 6 admits: nothing is declared on any surface); for that reader a
# schema default counts as declared (owner 2026-11-22), and every loss weight and
# regulariser strength defaults to 0.0 (opt-in) or 1.0. The live reader takes no schema
# default: inline terms must be written (owner 2026-11-22), so a term the arm neither
# writes nor schedules is refused there, never weighed at a silent zero or a silent
# default; an explicit 0.0 declares it off, and a strategy whose inline term is optional
# checks and skips it explicitly. An objective whose live terms are all held by a
# warm-up the arm never wrote is refused before it trains.
# Owned by a human.
#
# Scope: proved of BaseTrainingStrategy._get_loss_weight, and of _live_loss_weight
# behind its guard _live_weight_is_declared (strategies/base.py), over
# resolve_loss_weight and LossWeightTable.warmup_holds, with the refusals
# refuse_undeclared_loss and refuse_unwritten_live_loss (models/losses/weights.py), and
# of the two refusals _refuse_default_gated_stage_loss (strategies/pipeline_strategy.py)
# and _refuse_default_gated_reconstruction (models/losses/computers/unified_vae.py). The
# differential supplies, from the live build_loss_weight_table and LEGACY_WARMUP_LOSSES,
# each term's table entry, default-set membership, written list and window; the schedule
# comes from loop_state; "authored" is `warmup_losses` or `warmup_iterations` in
# model_fields_set. Each refusal is fed its caller's own term list: every table entry
# for the pipeline, the live l1/l2 terms (non-empty, as its caller guarantees) for the
# VAE. A closed window with nothing authored cannot be written through the validated
# schema, so config doubles carry that route. Since the pass-2 cleanup, iteration is a
# required argument of resolve_loss_weight, LossWeightTable.weight and the computers'
# _get_loss_weight, and resolve_loop_iteration raises without a loop_state (3fe08507a5);
# an arm with no losses block builds the same table as an empty block (dc948468df);
# warm-up ramps that the central gate cannot express are declared on
# BaseTrainingStrategy.inline_warmup_ramps (63098be991). NOT covered: which strategies
# read through these readers at all (contribute/loss_reachability takes warmup_holds as
# an input fact); the shape of the declared inline ramps; the loss computers' public
# compute(..., iteration=0) default; the declared_only reads of the loss computers and
# the pipeline stages. Iterations and windows are U32.

def spec_gated(+d: Bool, l: M.WSet) -> Bool:
  match l:
    case M.DefaultSet{}:
      d
    case M.Written{+h}:
      h

# The window is open while the iteration is below the warm-up end.
def spec_open(+n: U32, +wi: U32) -> Bool:
  U32.is_lt(n, wi)

def spec_hold(h: Bool, +w: M.Val) -> M.Val:
  match h:
    case True{}:
      M.NoWeight{}
    case False{}:
      w

# The weight table's answer once no schedule applies.
def spec_entry(e: M.Entry, +h: Bool, +only: Bool) -> M.Out:
  match e:
    case M.Declared{+en, +w}:
      match en:
        case True{}:
          M.Applied{spec_hold(h, w)}
        case False{}:
          M.Applied{M.NoWeight{}}
    case M.SchemaDefault{+w}:
      match only:
        case True{}:
          M.Raise{}
        case False{}:
          M.Applied{spec_hold(h, w)}
    case M.Nowhere{}:
      match only:
        case True{}:
          M.Raise{}
        case False{}:
          M.Raise{}

def spec_value(s: M.Sched, +e: M.Entry, +h: Bool, +only: Bool) -> M.Out:
  match s:
    case M.Scheduled{+w}:
      M.Applied{w}
    case M.Unscheduled{}:
      spec_entry(e, h, only)

def spec_weight(c: M.Call, +wi: U32, +d: Bool, +l: M.WSet, +s: M.Sched, +e: M.Entry) -> M.Out:
  match c:
    case M.Get{+it}:
      match it:
        case M.NoIter{}:
          M.NeedsIteration{}
        case M.At{+n}:
          spec_value(s, e, Bool.and(spec_gated(d, l), spec_open(n, wi)), False{})
    case M.Live{+n}:
      spec_value(s, e, Bool.and(spec_gated(d, l), spec_open(n, wi)), True{})

# A declared, enabled weight across the window: zero while open, the weight after.
def spec_ramp(+n: U32, +wi: U32, +v: U32) -> M.Out:
  M.Applied{spec_hold(spec_open(n, wi), M.Weighs{v})}

def spec_some_live(ts: +List<M.Term>) -> Bool:
  match ts:
    case Nil{}:
      False{}
    case Con{+h, +t}:
      match h:
        case M.Term{+lv, _}:
          match lv:
            case True{}:
              True{}
            case False{}:
              spec_some_live(t)

def spec_some_live_ungated(ts: +List<M.Term>) -> Bool:
  match ts:
    case Nil{}:
      False{}
    case Con{+h, +t}:
      match h:
        case M.Term{+lv, +g}:
          match lv:
            case True{}:
              Bool.or(Bool.not(g), spec_some_live_ungated(t))
            case False{}:
              spec_some_live_ungated(t)

# Refuse exactly when nothing is authored, the window is open, some term is live and
# no live term escapes the gate.
def spec_refuses(+a: Bool, +wi: U32, +ts: +List<M.Term>) -> Bool:
  Bool.and(Bool.not(a), Bool.and(U32.is_lt(0, wi), Bool.and(spec_some_live(ts), Bool.not(spec_some_live_ungated(ts)))))

# The weight every reader returns is the one the intent describes.
law model_is_spec:
  for +c: M.Call
  for +wi: U32
  for +d: Bool
  for +l: M.WSet
  for +s: M.Sched
  for +e: M.Entry
  {M.weight(c, wi, d, l, s, e) == spec_weight(c, wi, d, l, s, e) : M.Out}

# (a) A gated, declared term weighs zero before the warm-up end and its weight after.
law gate_holds_until_warmup_end:
  for +n: U32
  for +wi: U32
  for +d: Bool
  for +l: M.WSet
  for +v: U32
  for hg: {spec_gated(d, l) == True{} : Bool}
  {M.weight(M.Get{M.At{n}}, wi, d, l, M.Unscheduled{}, M.Declared{True{}, M.Weighs{v}}) == spec_ramp(n, wi, v) : M.Out}

# (a) The live reader obeys the same window at the live iteration.
law live_reader_holds_until_warmup_end:
  for +n: U32
  for +wi: U32
  for +d: Bool
  for +l: M.WSet
  for +v: U32
  for hg: {spec_gated(d, l) == True{} : Bool}
  {M.weight(M.Live{n}, wi, d, l, M.Unscheduled{}, M.Declared{True{}, M.Weighs{v}}) == spec_ramp(n, wi, v) : M.Out}

# (a) The gate lifts at the warm-up end itself, not one step later.
law gate_lifts_at_warmup_end:
  for +v: U32
  {M.weight(M.Get{M.At{1000}}, 1000, True{}, M.DefaultSet{}, M.Unscheduled{}, M.Declared{True{}, M.Weighs{v}}) == M.Applied{M.Weighs{v}} : M.Out}

# A schema-default weight is held by the same gate.
law schema_default_is_held:
  for +n: U32
  for +wi: U32
  for +d: Bool
  for +l: M.WSet
  for +v: U32
  for hg: {spec_gated(d, l) == True{} : Bool}
  {M.weight(M.Get{M.At{n}}, wi, d, l, M.Unscheduled{}, M.SchemaDefault{M.Weighs{v}}) == spec_ramp(n, wi, v) : M.Out}

# (b) With no written list, a term outside the default set is never held.
law undeclared_warmup_gates_only_the_default_set:
  for +n: U32
  for +wi: U32
  for +s: M.Sched
  for +e: M.Entry
  {M.weight(M.Get{M.At{n}}, wi, False{}, M.DefaultSet{}, s, e) == spec_value(s, e, False{}, False{}) : M.Out}

# (b) A written list replaces the default set: a default-set term off it is never held.
law written_list_replaces_the_default_set:
  for +n: U32
  for +wi: U32
  for +s: M.Sched
  for +e: M.Entry
  {M.weight(M.Get{M.At{n}}, wi, True{}, M.Written{False{}}, s, e) == spec_value(s, e, False{}, False{}) : M.Out}

# (d) A strategy reader given no iteration refuses; it never assumes one.
law iteration_is_required:
  for +wi: U32
  for +d: Bool
  for +l: M.WSet
  for +s: M.Sched
  for +e: M.Entry
  {M.weight(M.Get{M.NoIter{}}, wi, d, l, s, e) == M.NeedsIteration{} : M.Out}

# A scheduled curriculum weight supersedes the gate and the table.
law schedule_supersedes_the_gate:
  for +n: U32
  for +wi: U32
  for +d: Bool
  for +l: M.WSet
  for +w: M.Val
  for +e: M.Entry
  {M.weight(M.Get{M.At{n}}, wi, d, l, M.Scheduled{w}, e) == M.Applied{w} : M.Out}

# A disabled term weighs zero at every iteration.
law disabled_weighs_nothing:
  for +n: U32
  for +wi: U32
  for +d: Bool
  for +l: M.WSet
  for +w: M.Val
  {M.weight(M.Get{M.At{n}}, wi, d, l, M.Unscheduled{}, M.Declared{False{}, w}) == M.Applied{M.NoWeight{}} : M.Out}

# A name with no declaration and no schema field is refused, never weighed at a guess.
law undeclared_name_is_refused:
  for +n: U32
  for +wi: U32
  for +d: Bool
  for +l: M.WSet
  {M.weight(M.Get{M.At{n}}, wi, d, l, M.Unscheduled{}, M.Nowhere{}) == M.Raise{} : M.Out}

# The live per-step reader refuses an undeclared name, like the static reader
# (owner 2026-11-22).
law live_reader_refuses_undeclared_name:
  for +n: U32
  for +wi: U32
  for +d: Bool
  for +l: M.WSet
  {M.weight(M.Live{n}, wi, d, l, M.Unscheduled{}, M.Nowhere{}) == M.Raise{} : M.Out}

# The live per-step reader refuses a term the arm leaves at its schema default:
# inline terms must be written (owner 2026-11-22).
law live_reader_refuses_a_schema_default:
  for +n: U32
  for +wi: U32
  for +d: Bool
  for +l: M.WSet
  for +w: M.Val
  {M.weight(M.Live{n}, wi, d, l, M.Unscheduled{}, M.SchemaDefault{w}) == M.Raise{} : M.Out}

# (c) An objective whose live terms are all held by an unwritten warm-up is refused.
law only_default_gated_terms_are_refused:
  for +a: Bool
  for +wi: U32
  for +ts: +List<M.Term>
  for hr: {spec_refuses(a, wi, ts) == True{} : Bool}
  {M.refusal(a, wi, ts) == M.Refuse{} : M.Verdict}

# (c) Every other objective is admitted.
law every_other_objective_is_admitted:
  for +a: Bool
  for +wi: U32
  for +ts: +List<M.Term>
  for hr: {spec_refuses(a, wi, ts) == False{} : Bool}
  {M.refusal(a, wi, ts) == M.Admit{} : M.Verdict}
