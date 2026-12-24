import Base

# The M4Raw input/target composition, as five decisions:
# - refusals: target_composition_refusals (config/schemas/target_composition_rules.py),
#   one Bool per refusal reason in the order the Python appends them;
# - pair: ordered_pair_from_code (data/m4raw/pair_draw.py), the code u in
#   [0, n(n-1)) of draw_ordered_pair mapped to the ordered pair (k, j);
# - served: which repetition M4RawRepetitionDataset._load_item serves as input, target,
#   target_alt and heldout_a/b under target_mode rep_pair (m4raw_dataset.py);
# - served_same: the one repetition M4RawRepetitionDataset serves as both input and target
#   under target_mode same_repetition with input_repetition random (the draw is Python's:
#   draw_repetition in m4raw_pair_draw.py);
# - on_unreadable: what a split does with an unreadable group (the instantiator's
#   substitute_unreadable_groups and __getitem__).
# Python supplies the declared values, classified by name into the types below.

type TM is Data:
  ComplexMean{}
  PhaseAlignedMean{}
  RepPair{}
  R2R{}
  NullspaceR2R{}
  SameRepetition{}

# data.val_target_mode: undeclared, one of the training modes, or all_other_reps.
type VM is Data:
  VNone{}
  VMode{m: TM}
  AllOtherReps{}

# data.coils.processing_mode: none, flatten, or one that combines or compresses coils.
type Coil is Data:
  CNone{}
  CFlatten{}
  CCombine{}

def is_rep_pair(t: TM) -> Bool:
  match t:
    case RepPair{}:
      True{}
    case ComplexMean{}:
      False{}
    case PhaseAlignedMean{}:
      False{}
    case R2R{}:
      False{}
    case NullspaceR2R{}:
      False{}
    case SameRepetition{}:
      False{}

def is_pam(t: TM) -> Bool:
  match t:
    case PhaseAlignedMean{}:
      True{}
    case ComplexMean{}:
      False{}
    case RepPair{}:
      False{}
    case R2R{}:
      False{}
    case NullspaceR2R{}:
      False{}
    case SameRepetition{}:
      False{}

# RANDOM_INPUT_TARGET_MODES.
def random_mode(t: TM) -> Bool:
  match t:
    case PhaseAlignedMean{}:
      True{}
    case RepPair{}:
      True{}
    case SameRepetition{}:
      True{}
    case ComplexMean{}:
      False{}
    case R2R{}:
      False{}
    case NullspaceR2R{}:
      False{}

# The target modes ("rep_pair", "same_repetition") under which n2n_pairing serves a
# repetition stack, so a drawn input repetition goes unread.
def reads_stack(t: TM) -> Bool:
  match t:
    case RepPair{}:
      True{}
    case SameRepetition{}:
      True{}
    case ComplexMean{}:
      False{}
    case PhaseAlignedMean{}:
      False{}
    case R2R{}:
      False{}
    case NullspaceR2R{}:
      False{}

def val_is_rep_pair(v: VM) -> Bool:
  match v:
    case VNone{}:
      False{}
    case VMode{m}:
      is_rep_pair(m)
    case AllOtherReps{}:
      False{}

def is_aor(v: VM) -> Bool:
  match v:
    case AllOtherReps{}:
      True{}
    case VNone{}:
      False{}
    case VMode{m}:
      False{}

def combines(c: Coil) -> Bool:
  match c:
    case CNone{}:
      False{}
    case CFlatten{}:
      False{}
    case CCombine{}:
      True{}

# rnd: input_repetition random. loo: nex_target_exclude_input. n2n: n2n_pairing declared.
# reps: use_repetitions. single: single_contrast. maps: coil maps. m4: dataset_type m4raw.
def refusals(+t: TM, +v: VM, +rnd: Bool, +loo: Bool, +n2n: Bool, +reps: Bool, +single: Bool, +maps: Bool, +m4: Bool, +c: Coil) -> List<Bool>:
  [Bool.and(is_rep_pair(t), Bool.not(loo)), Bool.and(val_is_rep_pair(v), Bool.not(loo)), Bool.and(rnd, Bool.not(m4)), Bool.and(rnd, Bool.not(random_mode(t))), Bool.and(rnd, Bool.and(is_pam(t), loo)), Bool.and(rnd, Bool.and(reads_stack(t), n2n)), Bool.and(rnd, Bool.not(reps)), Bool.and(rnd, Bool.not(single)), Bool.and(rnd, maps), Bool.and(is_aor(v), Bool.not(loo)), Bool.and(is_aor(v), n2n), Bool.and(is_aor(v), Bool.not(reps)), Bool.and(is_aor(v), Bool.not(single)), Bool.and(is_aor(v), Bool.not(m4)), Bool.and(is_aor(v), combines(c))]

def any(xs: List<Bool>) -> Bool:
  match xs:
    case Nil{}:
      False{}
    case Con{h, t}:
      Bool.or(h, any(t))

def refused(+t: TM, +v: VM, +rnd: Bool, +loo: Bool, +n2n: Bool, +reps: Bool, +single: Bool, +maps: Bool, +m4: Bool, +c: Coil) -> Bool:
  any(refusals(t, v, rnd, loo, n2n, reps, single, maps, m4, c))

# --- the pair code ---------------------------------------------------------------

type Drawing is Data:
  Ordered{k: Nat, j: Nat}
  NoPair{}

def when_pair(b: Bool, +p: Drawing, +q: Drawing) -> Drawing:
  match b:
    case True{}:
      p
    case False{}:
      q

def bump(b: Bool) -> Nat:
  match b:
    case True{}:
      1n
    case False{}:
      0n

def from_divmod(qr: Nat & Nat) -> Drawing:
  match qr:
    case (+k, +r):
      Ordered{k, Nat.add(r, bump(Nat.is_ge(r, k)))}

def pair(+n: Nat, +u: Nat) -> Drawing:
  when_pair(Nat.is_lt(n, 2n), NoPair{}, when_pair(Nat.is_lt(u, Nat.mul(n, Nat.sub(n, 1n))), from_divmod(Nat.divmod(u, Nat.sub(n, 1n))), NoPair{}))

# --- the repetitions a rep_pair sample serves --------------------------------------

# Which other repetition is the target: the first one (input_repetition first), or the
# drawn j (input_repetition random).
type Sel is Data:
  First{}
  Drawn{j: Nat}

# A published reference: repetition i (in the input's frame), or zero-filled.
type Ref is Data:
  Rep{i: Nat}
  Zeroed{}
  Unpublished{}

type Served is Data:
  Served{input: Nat, target: Ref, alt: Ref, heldout_a: Ref, heldout_b: Ref}
  Skipped{}

def keep(b: Bool, +i: Nat, +rest: +List<Nat>) -> +List<Nat>:
  match b:
    case True{}:
      rest
    case False{}:
      Con{i, rest}

def others_from(fuel: Nat, +i: Nat, +k: Nat) -> +List<Nat>:
  match fuel:
    case 0n:
      []
    case 1n+f:
      keep(Nat.is_eq(i, k), i, others_from(f, 1n+i, k))

# [i for i in range(n) if i != k]
def others(+n: Nat, +k: Nat) -> +List<Nat>:
  others_from(n, 0n, k)

def nth(xs: +List<Nat>, i: Nat) -> Ref:
  match xs:
    case Nil{}:
      Unpublished{}
    case Con{h, t}:
      match i:
        case 0n:
          Rep{h}
        case 1n+p:
          nth(t, p)

def last(xs: +List<Nat>) -> Ref:
  match xs:
    case Nil{}:
      Unpublished{}
    case Con{h, t}:
      match t:
        case Nil{}:
          Rep{h}
        case Con{h2, t2}:
          last(Con{h2, t2})

def position(s: Sel, +k: Nat) -> Nat:
  match s:
    case First{}:
      0n
    case Drawn{+j}:
      Nat.sub(j, bump(Nat.is_gt(j, k)))

def when_ref(b: Bool, +p: Ref, +q: Ref) -> Ref:
  match b:
    case True{}:
      p
    case False{}:
      q

def when_served(b: Bool, +p: Served, +q: Served) -> Served:
  match b:
    case True{}:
      p
    case False{}:
      q

# n: repetitions loaded. alt: emit_target_alt. held: emit_heldout_repetitions.
def served(+n: Nat, +k: Nat, s: Sel, +alt: Bool, +held: Bool) -> Served:
  when_served(Nat.is_lt(n, 2n), Skipped{}, Served{k, nth(others(n, k), position(s, k)), when_ref(alt, when_ref(Nat.is_ge(n, 3n), nth(others(n, k), 1n), Zeroed{}), Unpublished{}), when_ref(held, last(others(n, k)), Unpublished{}), when_ref(held, when_ref(Nat.is_ge(n, 3n), nth(others(n, k), 0n), Zeroed{}), Unpublished{})})

# target_mode same_repetition with input_repetition random: the drawn repetition r is the
# input and, as acquired, the target; no reference is published (target_alt and the
# held-out keys need rep_pair).
def served_same(+n: Nat, +r: Nat) -> Served:
  Served{r, Rep{r}, Unpublished{}, Unpublished{}, Unpublished{}}

# --- an unreadable group -------------------------------------------------------------

type Split is Data:
  Train{}
  Validation{}

type Outcome is Data:
  Substituted{}
  Raised{}

# The instantiator's substitute_unreadable_groups per split.
def substitutes(s: Split) -> Bool:
  match s:
    case Train{}:
      True{}
    case Validation{}:
      False{}

# __getitem__ on a group that cannot be read.
def on_unreadable(sub: Bool) -> Outcome:
  match sub:
    case True{}:
      Substituted{}
    case False{}:
      Raised{}
