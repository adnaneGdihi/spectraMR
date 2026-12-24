import Base
import ./model.bend as M

# Intent, stated independently of model.bend. Every declared loss weight resolves to one
# value or the run refuses: a weight is declared on a domain-list entry (the lambda spelling
# is retired and read only while the corpus drains, owner ruling 2026-12-10), and two
# declarations of one canonical name that disagree raise rather than pick one
# (non-negotiable 3; .claude/rules/migrations/loss-domain-lists.md: the weight table
# "raises only when the two surfaces name one loss at different weights"). A term
# declared off, by `enabled: false` or an `enable_<x>: false` flag, is judged no further:
# it weighs nothing and builds nothing, and it is not dropped (Article 8.2, settled
# 2026-11-18). The warm-up default set fires only when `warmup_losses` is written nowhere,
# and a written list, even an empty one, replaces it (Article 6). The two pre-DC fidelity
# terms never score one k-space bin twice (owner directive 2026-11-18: no declared term is
# counted twice), never score a bin that was not acquired and never score a whole plane
# when the mask is unknown (non-negotiable 3), a term declared off weighs nothing
# (Article 8.2), and the declared null-band term keeps its gradient on the fully sampled
# t = 0 rung, where it is the only one (non-negotiable 16: a declared term must fire).
# Owned by a human.
#
# Scope: proved of the per-canonical-name decision of `build_loss_weight_table` and of
# the warm-up gate set in models/losses/weights.py, and of `pre_dc_weights` per bin in
# models/losses/pre_dc_partition.py, given their inputs. The differential test supplies
# from live code each name's declarations (agreement class of the weight, whether the
# declaration is on), the `enable_<x>` flag, the written or absent `warmup_losses` and the
# per-bin mask, support and rung facts. Not covered: canonicalisation of names
# (`canonical_loss_name`, see dispatch/name_resolution), the float value of a weight (only
# its agreement class reaches Bend), the RAW readers that bypass the table (the `DENY`
# list of the loss-list migration), `aligned_mask`'s broadcast and clamp, and what the
# null band does when the mask is unknown beyond staying inside the acquired support.

def member(+x: U32, xs: +List<U32>) -> Bool:
  match xs:
    case Nil{}:
      False{}
    case Con{+h, +t}:
      Bool.or(U32.is_eq(x, h), member(x, t))

# Every declaration's weight is v.
def all_eq(+v: U32, ds: +List<M.Decl>) -> Bool:
  match ds:
    case Nil{}:
      True{}
    case Con{+h, +t}:
      match h:
        case M.Decl{+w, +o}:
          Bool.and(U32.is_eq(v, w), all_eq(v, t))

# Some declaration is written off.
def any_off(ds: +List<M.Decl>) -> Bool:
  match ds:
    case Nil{}:
      False{}
    case Con{+h, +t}:
      match h:
        case M.Decl{+w, +o}:
          Bool.or(Bool.not(o), any_off(t))

# The declarations of one name agree on its weight.
def consistent(ds: +List<M.Decl>) -> Bool:
  match ds:
    case Nil{}:
      True{}
    case Con{+h, +t}:
      match h:
        case M.Decl{+v, +o}:
          all_eq(v, t)

def choose(b: Bool, +p: M.Spec, +q: M.Spec) -> M.Spec:
  match b:
    case True{}:
      p
    case False{}:
      q

# A term declared off: weight zero, not enabled, not built.
def off() -> M.Spec:
  M.Entry{0, False{}, False{}}

# One name: refused when its declarations disagree; off when the flag or any declaration
# says so; otherwise enabled at its one weight and built unless that weight is zero. With
# no declaration it is absent, unless a flag declares it off.
def spec_resolve(ds: +List<M.Decl>, +f: Bool) -> M.Spec:
  match ds:
    case Nil{}:
      choose(f, off(), M.Absent{})
    case Con{+h, +t}:
      match h:
        case M.Decl{+v, +o}:
          choose(all_eq(v, t), choose(Bool.or(f, Bool.or(Bool.not(o), any_off(t))), off(), M.Entry{v, True{}, Bool.not(U32.is_eq(v, 0))}), M.Conflict{})

def is_conflict(s: M.Spec) -> Bool:
  match s:
    case M.Absent{}:
      False{}
    case M.Conflict{}:
      True{}
    case M.Entry{+w, +e, +b}:
      False{}

# Contributes nothing: refused, absent, or an entry of weight zero that is neither enabled
# nor built.
def inert(s: M.Spec) -> Bool:
  match s:
    case M.Absent{}:
      True{}
    case M.Conflict{}:
      True{}
    case M.Entry{+w, +e, +b}:
      Bool.and(U32.is_eq(w, 0), Bool.and(Bool.not(e), Bool.not(b)))

# The resolver is the intent, for every declaration list and flag.
law model_is_spec:
  for +ds: +List<M.Decl>
  for +f: Bool
  {M.resolve(ds, f) == spec_resolve(ds, f) : M.Spec}

# Two declarations of one name at different weights refuse; agreeing ones never do (NN3).
law disagreement_refuses:
  for +ds: +List<M.Decl>
  for +f: Bool
  {is_conflict(M.resolve(ds, f)) == Bool.not(consistent(ds)) : Bool}

# A declaration written `enabled: false` leaves its name inert (Article 8.2).
law disabled_entry_is_inert:
  for +ds: +List<M.Decl>
  for +f: Bool
  {Bool.or(Bool.not(any_off(ds)), inert(M.resolve(ds, f))) == True{} : Bool}

# An `enable_<x>: false` flag leaves its name inert, whatever is declared (Article 8.2).
law disabled_flag_is_inert:
  for +ds: +List<M.Decl>
  {inert(M.resolve(ds, True{})) == True{} : Bool}

# With `warmup_losses` written nowhere, the gate holds exactly the default set (Article 6).
law default_warmup_iff_absent:
  for +d: +List<U32>
  for +n: U32
  {M.gate(M.Default{}, d, n) == member(n, d) : Bool}

# A written `warmup_losses`, even empty, is the whole set: no default leaks in (Article 6).
law written_warmup_replaces_default:
  for +l: +List<U32>
  for +d: +List<U32>
  for +n: U32
  {M.gate(M.Given{l}, d, n) == member(n, l) : Bool}

# No bin is weighted by both pre-DC terms (no declared term counted twice, 2026-11-18).
law pre_dc_disjoint:
  for +no: Bool
  for +kn: Bool
  for +em: Bool
  for +ro: Bool
  for +m: Bool
  for +a: Bool
  {Bool.and(M.rung_w(ro, kn, m, a), M.null_w(no, kn, em, ro, m, a)) == False{} : Bool}

# A bin that was not acquired carries no pre-DC weight, known mask or not (NN3).
law pre_dc_within_acquired:
  for +no: Bool
  for +kn: Bool
  for +em: Bool
  for +ro: Bool
  for +m: Bool
  {Bool.or(M.rung_w(ro, kn, m, False{}), M.null_w(no, kn, em, ro, m, False{})) == False{} : Bool}

# A null-band term declared off weighs no bin, whether the rung term is on or off (Article 8.2).
law pre_dc_off_weighs_nothing:
  for +kn: Bool
  for +em: Bool
  for +m: Bool
  for +a: Bool
  {Bool.or(M.null_w(False{}, kn, em, True{}, m, a), M.null_w(False{}, kn, em, False{}, m, a)) == False{} : Bool}

# On the fully sampled rung with the rung term off, the declared null-band term still
# weighs every acquired bin: it is that rung's only gradient (NN16).
law pre_dc_t0_keeps_the_support:
  for +m: Bool
  {M.null_w(True{}, True{}, True{}, False{}, m, True{}) == True{} : Bool}
