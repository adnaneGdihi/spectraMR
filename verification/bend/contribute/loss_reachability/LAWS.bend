import Base
import ./model.bend as M

# Intent, stated independently of model.bend. What an arm's YAML declares is what
# runs: every declared image loss reaches the optimised objective with its declared
# weight, none is silently dropped, none is added and none is counted twice (owner
# directive 2026-11-18; weights.py: "an undeclared loss silently materialised at 1.0"
# is the defect the weight table exists to end). A declared image loss is lost
# unless its canonical name is computed inline, or the strategy folds the builder's
# modules and the registry can build the name. A folded module contributes its
# curriculum weight when one is scheduled and its weight-table entry otherwise; a
# zero weight skips it, a module with no weight at all, or a second spelling of a
# folded canonical name, refuses the fold. While the warm-up gate holds a name, its
# declared weight is zero, as it is inside the loss computers; a scheduled weight
# still supersedes it. Owned by a human.
#
# Scope: proved of `unreachable_image_losses` (the audit witness) and `fold_weights`
# (the plan `fold_builder_image_losses` and `fold_source_role_losses` execute), both in
# loss_folding.py, given their inputs. The differential test feeds both from real
# strategy classes (`declared_inline_losses`, `declared_folds_image_losses`) and the live
# loss registry, and checks the applied weight equals `build_loss_weight_table`'s value
# at drawn iterations on both sides of the warm-up window. The gate itself is an input
# (`LossWeightTable.warmup_holds`), as registration is. Not covered: which lists'
# modules reach `env.losses` (the builder writes all four lists there; see
# contribute/loss_lists).

def member(+x: U32, xs: +List<U32>) -> Bool:
  match xs:
    case Nil{}:
      False{}
    case Con{h, t}:
      Bool.or(U32.is_eq(x, h), member(x, t))

# A declared name is lost when it is not computed inline and is not both folded and
# buildable.
def spec_lost(e: M.Entry, +inl: +List<U32>, +folds: Bool) -> Bool:
  match e:
    case M.Entry{_, +c, +r}:
      Bool.and(Bool.not(member(c, inl)), Bool.not(Bool.and(folds, r)))

def keep_if(b: Bool, e: M.Entry, rest: +List<M.Entry>) -> +List<M.Entry>:
  match b:
    case True{}:
      e <> rest
    case False{}:
      rest

def spec_dropped(es: +List<M.Entry>, +inl: +List<U32>, +folds: Bool) -> +List<M.Entry>:
  match es:
    case Nil{}:
      []
    case Con{+h, t}:
      keep_if(spec_lost(h, inl, folds), h, spec_dropped(t, inl, folds))

def len(es: +List<M.Entry>) -> Nat:
  match es:
    case Nil{}:
      0n
    case Con{_, t}:
      1n+len(t)

def one_if(b: Bool) -> Nat:
  match b:
    case True{}:
      1n
    case False{}:
      0n

def reach_count(es: +List<M.Entry>, +inl: +List<U32>, +folds: Bool) -> Nat:
  match es:
    case Nil{}:
      0n
    case Con{+h, t}:
      Nat.add(one_if(Bool.not(spec_lost(h, inl, folds))), reach_count(t, inl, folds))

# A declared weight the warm-up gate holds weighs zero; the gate never declares one.
def spec_held(d: M.W, h: Bool) -> M.W:
  match d:
    case M.Undeclared{}:
      M.Undeclared{}
    case M.ZeroWeight{}:
      M.ZeroWeight{}
    case M.Weight{+v}:
      match h:
        case True{}:
          M.ZeroWeight{}
        case False{}:
          M.Weight{v}

# The weight a folded module carries: the curriculum override when one is scheduled,
# its declared weight-table entry, held by the warm-up gate, otherwise.
def spec_weight(s: M.W, d: M.W, h: Bool) -> M.W:
  match s:
    case M.Undeclared{}:
      spec_held(d, h)
    case M.ZeroWeight{}:
      M.ZeroWeight{}
    case M.Weight{+v}:
      M.Weight{v}

def has_weight(w: M.W) -> Bool:
  match w:
    case M.Undeclared{}:
      False{}
    case M.ZeroWeight{}:
      True{}
    case M.Weight{_}:
      True{}

# The fold may run: every module not computed inline carries a weight, and no two of
# them share a canonical name (`seen` holds the ones already folded).
def admissible(es: +List<M.FEntry>, +inl: +List<U32>, +seen: +List<U32>) -> Bool:
  match es:
    case Nil{}:
      True{}
    case Con{+h, +t}:
      match h:
        case M.FEntry{_, +c, +s, +d, +h}:
          Bool.or(Bool.and(member(c, inl), admissible(t, inl, seen)), Bool.and(Bool.not(member(c, inl)), Bool.and(Bool.not(member(c, seen)), Bool.and(has_weight(spec_weight(s, d, h)), admissible(t, inl, c <> seen)))))

# A module computed inline counts as weightless here: the inline term is the
# strategy's own, not the fold's.
def unless_inline(b: Bool, w: M.W) -> M.W:
  match b:
    case True{}:
      M.ZeroWeight{}
    case False{}:
      w

def term_if(i: U32, w: M.W, rest: +List<M.Term>) -> +List<M.Term>:
  match w:
    case M.Undeclared{}:
      rest
    case M.ZeroWeight{}:
      rest
    case M.Weight{+v}:
      M.Term{i, v} <> rest

# The terms an admissible fold adds: each module not computed inline whose weight is
# nonzero, with that weight, in declaration order.
def contributions(es: +List<M.FEntry>, +inl: +List<U32>) -> +List<M.Term>:
  match es:
    case Nil{}:
      []
    case Con{+h, +t}:
      match h:
        case M.FEntry{+i, +c, +s, +d, +h}:
          term_if(i, unless_inline(member(c, inl), spec_weight(s, d, h)), contributions(t, inl))

def run_if(b: Bool, ts: +List<M.Term>) -> M.Plan:
  match b:
    case True{}:
      M.Folds{ts}
    case False{}:
      M.Refused{}

def spec_fold(+es: +List<M.FEntry>, +inl: +List<U32>, +seen: +List<U32>) -> M.Plan:
  run_if(admissible(es, inl, seen), contributions(es, inl))

# The witness reports exactly the declared names the intent calls lost.
law model_is_spec:
  for +es: +List<M.Entry>
  for +inl: +List<U32>
  for +folds: Bool
  {M.unreachable(es, inl, folds) == spec_dropped(es, inl, folds) : +List<M.Entry>}

# The fold runs exactly the plan the intent describes, for every module list.
law fold_is_spec:
  for +es: +List<M.FEntry>
  for +inl: +List<U32>
  for +seen: +List<U32>
  {M.fold(es, inl, seen) == spec_fold(es, inl, seen) : M.Plan}

# A strategy that computes nothing inline and folds nothing drops every
# declared image loss: the facade the rule exists to name.
law facade_drops_all:
  for +es: +List<M.Entry>
  {M.unreachable(es, [], False{}) == es : +List<M.Entry>}

# Nothing reported as dropped reaches the objective.
law dropped_never_reaches:
  for +es: +List<M.Entry>
  for +inl: +List<U32>
  for +folds: Bool
  {reach_count(M.unreachable(es, inl, folds), inl, folds) == 0n : Nat}

# Every declared name is either dropped or reaches; none is lost or duplicated.
law partition:
  for +es: +List<M.Entry>
  for +inl: +List<U32>
  for +folds: Bool
  {Nat.add(len(M.unreachable(es, inl, folds)), reach_count(es, inl, folds)) == len(es) : Nat}

# Folding does not rescue a name the registry cannot build.
law fold_needs_registration:
  {M.unreachable([M.Entry{0, 5, False{}}], [], True{}) == [M.Entry{0, 5, False{}}] : +List<M.Entry>}

# A loss whose canonical name is computed inline reaches the objective.
law inline_route_reaches:
  for +i: U32
  for +c: U32
  for +r: Bool
  for +inl: +List<U32>
  for +folds: Bool
  for hm: {member(c, inl) == True{} : Bool}
  {M.unreachable([M.Entry{i, c, r}], inl, folds) == [] : +List<M.Entry>}

# A registered loss reaches the objective when the strategy folds the builder's modules.
law fold_route_reaches:
  for +i: U32
  for +c: U32
  for +inl: +List<U32>
  {M.unreachable([M.Entry{i, c, True{}}], inl, True{}) == [] : +List<M.Entry>}

# Outside the warm-up gate, a folded module contributes exactly its declared weight.
law declared_weight_is_applied:
  for +i: U32
  for +c: U32
  for +v: U32
  for +inl: +List<U32>
  for hm: {member(c, inl) == False{} : Bool}
  {M.fold([M.FEntry{i, c, M.Undeclared{}, M.Weight{v}, False{}}], inl, []) == M.Folds{[M.Term{i, v}]} : M.Plan}

# While the warm-up gate holds a module's name, its declared weight contributes nothing.
law warmup_holds_declared:
  for +i: U32
  for +c: U32
  for +v: U32
  for +inl: +List<U32>
  for hm: {member(c, inl) == False{} : Bool}
  {M.fold([M.FEntry{i, c, M.Undeclared{}, M.Weight{v}, True{}}], inl, []) == M.Folds{[]} : M.Plan}

# A scheduled curriculum weight supersedes the declared one, and the warm-up gate.
law schedule_supersedes_declared:
  for +i: U32
  for +c: U32
  for +u: U32
  for +d: M.W
  for +h: Bool
  for +inl: +List<U32>
  for hm: {member(c, inl) == False{} : Bool}
  {M.fold([M.FEntry{i, c, M.Weight{u}, d, h}], inl, []) == M.Folds{[M.Term{i, u}]} : M.Plan}

# A module whose weight is zero is skipped, never applied and never refused.
law zero_weight_is_skipped:
  for +i: U32
  for +c: U32
  for +s: M.W
  for +d: M.W
  for +h: Bool
  for +inl: +List<U32>
  for hm: {member(c, inl) == False{} : Bool}
  for hz: {spec_weight(s, d, h) == M.ZeroWeight{} : M.W}
  {M.fold([M.FEntry{i, c, s, d, h}], inl, []) == M.Folds{[]} : M.Plan}

# A module the arm declares no weight for is never added at a default, nor hidden by
# the warm-up gate: the fold refuses.
law undeclared_is_never_added:
  for +i: U32
  for +c: U32
  for +h: Bool
  for +inl: +List<U32>
  for hm: {member(c, inl) == False{} : Bool}
  {M.fold([M.FEntry{i, c, M.Undeclared{}, M.Undeclared{}, h}], inl, []) == M.Refused{} : M.Plan}

# Two spellings of one canonical name are never both folded: the fold refuses.
law alias_twins_are_never_counted_twice:
  for +i: U32
  for +j: U32
  for +c: U32
  for +s: M.W
  for +d: M.W
  for +h: Bool
  for +s2: M.W
  for +d2: M.W
  for +h2: Bool
  for +inl: +List<U32>
  for hm: {member(c, inl) == False{} : Bool}
  {M.fold([M.FEntry{i, c, s, d, h}, M.FEntry{j, c, s2, d2, h2}], inl, []) == M.Refused{} : M.Plan}

# A module the strategy computes inline adds nothing to the fold.
law inline_module_adds_nothing:
  for +i: U32
  for +c: U32
  for +s: M.W
  for +d: M.W
  for +h: Bool
  for +t: +List<M.FEntry>
  for +inl: +List<U32>
  for +seen: +List<U32>
  for hm: {member(c, inl) == True{} : Bool}
  {M.fold(M.FEntry{i, c, s, d, h} <> t, inl, seen) == M.fold(t, inl, seen) : M.Plan}
