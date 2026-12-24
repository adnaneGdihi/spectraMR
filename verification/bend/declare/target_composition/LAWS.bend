import Base
import ./model.bend as M

# Intent for which M4Raw input/target compositions are legal, stated independently of
# model.bend: a composition is refused exactly when it asks for something the loader cannot
# deliver, and every refusal states why (non-negotiables 3 and 8: nothing is silently
# ignored). Owned by a human.

def spec_rep_pair(t: M.TM) -> Bool:
  match t:
    case M.RepPair{}:
      True{}
    case M.ComplexMean{}:
      False{}
    case M.PhaseAlignedMean{}:
      False{}
    case M.R2R{}:
      False{}
    case M.NullspaceR2R{}:
      False{}
    case M.SameRepetition{}:
      False{}

def spec_pam(t: M.TM) -> Bool:
  match t:
    case M.PhaseAlignedMean{}:
      True{}
    case M.ComplexMean{}:
      False{}
    case M.RepPair{}:
      False{}
    case M.R2R{}:
      False{}
    case M.NullspaceR2R{}:
      False{}
    case M.SameRepetition{}:
      False{}

def spec_same(t: M.TM) -> Bool:
  match t:
    case M.SameRepetition{}:
      True{}
    case M.ComplexMean{}:
      False{}
    case M.PhaseAlignedMean{}:
      False{}
    case M.RepPair{}:
      False{}
    case M.R2R{}:
      False{}
    case M.NullspaceR2R{}:
      False{}

def spec_aor(v: M.VM) -> Bool:
  match v:
    case M.AllOtherReps{}:
      True{}
    case M.VNone{}:
      False{}
    case M.VMode{m}:
      False{}

def spec_val_rp(v: M.VM) -> Bool:
  match v:
    case M.VNone{}:
      False{}
    case M.VMode{+m}:
      spec_rep_pair(m)
    case M.AllOtherReps{}:
      False{}

def spec_combines(c: M.Coil) -> Bool:
  match c:
    case M.CNone{}:
      False{}
    case M.CFlatten{}:
      False{}
    case M.CCombine{}:
      True{}

def spec_iff(+a: Bool, +b: Bool) -> Bool:
  match a:
    case True{}:
      b
    case False{}:
      Bool.not(b)

# The older rule, which the loader's first version enforced; it decides everything outside
# the gate.
def spec_dev(+t: M.TM, +v: M.VM, +rnd: Bool, +loo: Bool, +reps: Bool, +single: Bool, +maps: Bool, +m4: Bool) -> Bool:
  Bool.or(Bool.and(Bool.or(spec_rep_pair(t), spec_val_rp(v)), Bool.not(loo)), Bool.and(rnd, Bool.or(Bool.not(m4), Bool.or(Bool.not(spec_pam(t)), Bool.or(Bool.not(reps), Bool.or(Bool.not(single), Bool.or(loo, maps)))))))

# The values the dev rule does not decide: the validation mode all_other_reps, and a random
# input under rep_pair or same_repetition.
def spec_gate(+v: M.VM, +rnd: Bool, +t: M.TM) -> Bool:
  Bool.or(spec_aor(v), Bool.and(rnd, Bool.or(spec_rep_pair(t), spec_same(t))))

# The target modes under which input_repetition: random is read.
def spec_random_mode(+t: M.TM) -> Bool:
  Bool.or(spec_pam(t), Bool.or(spec_rep_pair(t), spec_same(t)))

# The target modes that serve a repetition stack when n2n_pairing is declared.
def spec_stack(+t: M.TM) -> Bool:
  Bool.or(spec_rep_pair(t), spec_same(t))

# What an otherwise well-formed random same_repetition composition is still refused for: a
# validation mode that needs leave-one-out without it (rep_pair, all_other_reps), and
# all_other_reps with coils that are combined or compressed.
def spec_val_refusal(+v: M.VM, +loo: Bool, +c: M.Coil) -> Bool:
  Bool.or(Bool.and(spec_val_rp(v), Bool.not(loo)), Bool.and(spec_aor(v), Bool.or(Bool.not(loo), spec_combines(c))))

def spec_iff_or_gate(+v: M.VM, +rnd: Bool, +t: M.TM, +r: Bool, +dev: Bool) -> Bool:
  Bool.or(spec_gate(v, rnd, t), spec_iff(r, dev))

def spec_refusals(+t: M.TM, +v: M.VM, +rnd: Bool, +loo: Bool, +n2n: Bool, +reps: Bool, +single: Bool, +maps: Bool, +m4: Bool, +c: M.Coil) -> List<Bool>:
  [Bool.and(spec_rep_pair(t), Bool.not(loo)), Bool.and(spec_val_rp(v), Bool.not(loo)), Bool.and(rnd, Bool.not(m4)), Bool.and(rnd, Bool.not(spec_random_mode(t))), Bool.and(rnd, Bool.and(spec_pam(t), loo)), Bool.and(rnd, Bool.and(spec_stack(t), n2n)), Bool.and(rnd, Bool.not(reps)), Bool.and(rnd, Bool.not(single)), Bool.and(rnd, maps), Bool.and(spec_aor(v), Bool.not(loo)), Bool.and(spec_aor(v), n2n), Bool.and(spec_aor(v), Bool.not(reps)), Bool.and(spec_aor(v), Bool.not(single)), Bool.and(spec_aor(v), Bool.not(m4)), Bool.and(spec_aor(v), spec_combines(c))]

def spec_target(+s: M.Served) -> M.Ref:
  match s:
    case M.Served{+i, +tg, +al, +ha, +hb}:
      tg
    case M.Skipped{}:
      M.Unpublished{}

def spec_alt(+s: M.Served) -> M.Ref:
  match s:
    case M.Served{+i, +tg, +al, +ha, +hb}:
      al
    case M.Skipped{}:
      M.Unpublished{}

def spec_heldout(+s: M.Served) -> List<M.Ref>:
  match s:
    case M.Served{+i, +tg, +al, +ha, +hb}:
      [ha, hb]
    case M.Skipped{}:
      []

def spec_other(+k: Nat, +r: M.Ref) -> Bool:
  match r:
    case M.Rep{+i}:
      Bool.not(Nat.is_eq(i, k))
    case M.Zeroed{}:
      True{}
    case M.Unpublished{}:
      True{}

law outside_the_gate_dev_decides:
  for +m4: Bool
  for +rnd: Bool
  for +v: M.VM
  for +t: M.TM
  for +loo: Bool
  for +reps: Bool
  for +single: Bool
  for +maps: Bool
  for +n2n: Bool
  for +c: M.Coil
  {spec_iff_or_gate(v, rnd, t, M.refused(t, v, rnd, loo, n2n, reps, single, maps, m4, c), spec_dev(t, v, rnd, loo, reps, single, maps, m4)) == True{} : Bool}

law rep_pair_training_without_leave_one_out_refused:
  for +v: M.VM
  for +rnd: Bool
  for +n2n: Bool
  for +reps: Bool
  for +single: Bool
  for +maps: Bool
  for +m4: Bool
  for +c: M.Coil
  {M.refused(M.RepPair{}, v, rnd, False{}, n2n, reps, single, maps, m4, c) == True{} : Bool}

law rep_pair_validation_without_leave_one_out_refused:
  for +t: M.TM
  for +rnd: Bool
  for +n2n: Bool
  for +reps: Bool
  for +single: Bool
  for +maps: Bool
  for +m4: Bool
  for +c: M.Coil
  {M.refused(t, M.VMode{M.RepPair{}}, rnd, False{}, n2n, reps, single, maps, m4, c) == True{} : Bool}

law random_pair_with_n2n_refused:
  for +m4: Bool
  for +loo: Bool
  for +v: M.VM
  for +reps: Bool
  for +single: Bool
  for +maps: Bool
  for +c: M.Coil
  {M.refused(M.RepPair{}, v, True{}, loo, True{}, reps, single, maps, m4, c) == True{} : Bool}

law random_input_outside_its_modes_refused:
  for +m4: Bool
  for +t: M.TM
  for +v: M.VM
  for +loo: Bool
  for +n2n: Bool
  for +reps: Bool
  for +single: Bool
  for +maps: Bool
  for +c: M.Coil
  {Bool.or(spec_random_mode(t), M.refused(t, v, True{}, loo, n2n, reps, single, maps, m4, c)) == True{} : Bool}

law all_other_reps_without_leave_one_out_refused:
  for +m4: Bool
  for +rnd: Bool
  for +t: M.TM
  for +reps: Bool
  for +single: Bool
  for +maps: Bool
  for +n2n: Bool
  for +c: M.Coil
  {M.refused(t, M.AllOtherReps{}, rnd, False{}, n2n, reps, single, maps, m4, c) == True{} : Bool}

law all_other_reps_with_n2n_refused:
  for +m4: Bool
  for +rnd: Bool
  for +t: M.TM
  for +loo: Bool
  for +reps: Bool
  for +single: Bool
  for +maps: Bool
  for +c: M.Coil
  {M.refused(t, M.AllOtherReps{}, rnd, loo, True{}, reps, single, maps, m4, c) == True{} : Bool}

law all_other_reps_without_repetitions_refused:
  for +m4: Bool
  for +rnd: Bool
  for +t: M.TM
  for +loo: Bool
  for +n2n: Bool
  for +single: Bool
  for +maps: Bool
  for +c: M.Coil
  {M.refused(t, M.AllOtherReps{}, rnd, loo, n2n, False{}, single, maps, m4, c) == True{} : Bool}

law all_other_reps_cross_contrast_refused:
  for +m4: Bool
  for +rnd: Bool
  for +t: M.TM
  for +loo: Bool
  for +n2n: Bool
  for +reps: Bool
  for +maps: Bool
  for +c: M.Coil
  {M.refused(t, M.AllOtherReps{}, rnd, loo, n2n, reps, False{}, maps, m4, c) == True{} : Bool}

law all_other_reps_outside_m4raw_refused:
  for +rnd: Bool
  for +t: M.TM
  for +loo: Bool
  for +n2n: Bool
  for +reps: Bool
  for +single: Bool
  for +maps: Bool
  for +c: M.Coil
  {M.refused(t, M.AllOtherReps{}, rnd, loo, n2n, reps, single, maps, False{}, c) == True{} : Bool}

law all_other_reps_coil_combine_refused:
  for +m4: Bool
  for +rnd: Bool
  for +t: M.TM
  for +loo: Bool
  for +n2n: Bool
  for +reps: Bool
  for +single: Bool
  for +maps: Bool
  {M.refused(t, M.AllOtherReps{}, rnd, loo, n2n, reps, single, maps, m4, M.CCombine{}) == True{} : Bool}

law random_pair_admitted_when_well_formed:
  for +c: M.Coil
  {M.refused(M.RepPair{}, M.VNone{}, True{}, True{}, False{}, True{}, True{}, False{}, True{}, c) == False{} : Bool}

law random_same_repetition_with_n2n_refused:
  for +m4: Bool
  for +v: M.VM
  for +loo: Bool
  for +reps: Bool
  for +single: Bool
  for +maps: Bool
  for +c: M.Coil
  {M.refused(M.SameRepetition{}, v, True{}, loo, True{}, reps, single, maps, m4, c) == True{} : Bool}

law random_same_repetition_without_repetitions_refused:
  for +m4: Bool
  for +n2n: Bool
  for +v: M.VM
  for +loo: Bool
  for +single: Bool
  for +maps: Bool
  for +c: M.Coil
  {M.refused(M.SameRepetition{}, v, True{}, loo, n2n, False{}, single, maps, m4, c) == True{} : Bool}

law random_same_repetition_cross_contrast_refused:
  for +m4: Bool
  for +n2n: Bool
  for +v: M.VM
  for +reps: Bool
  for +loo: Bool
  for +maps: Bool
  for +c: M.Coil
  {M.refused(M.SameRepetition{}, v, True{}, loo, n2n, reps, False{}, maps, m4, c) == True{} : Bool}

law random_same_repetition_with_coil_maps_refused:
  for +m4: Bool
  for +n2n: Bool
  for +v: M.VM
  for +loo: Bool
  for +reps: Bool
  for +single: Bool
  for +c: M.Coil
  {M.refused(M.SameRepetition{}, v, True{}, loo, n2n, reps, single, True{}, m4, c) == True{} : Bool}

law random_same_repetition_outside_m4raw_refused:
  for +v: M.VM
  for +loo: Bool
  for +n2n: Bool
  for +reps: Bool
  for +single: Bool
  for +maps: Bool
  for +c: M.Coil
  {M.refused(M.SameRepetition{}, v, True{}, loo, n2n, reps, single, maps, False{}, c) == True{} : Bool}

law random_same_repetition_admitted_when_well_formed:
  for +v: M.VM
  for +loo: Bool
  for +c: M.Coil
  {M.refused(M.SameRepetition{}, v, True{}, loo, False{}, True{}, True{}, False{}, True{}, c) == spec_val_refusal(v, loo, c) : Bool}

law all_other_reps_admitted_unless_coils_combine:
  for +c: M.Coil
  for +t: M.TM
  for +maps: Bool
  {M.refused(t, M.AllOtherReps{}, False{}, True{}, False{}, True{}, True{}, maps, True{}, c) == spec_combines(c) : Bool}

law model_is_spec:
  for +t: M.TM
  for +v: M.VM
  for +rnd: Bool
  for +loo: Bool
  for +n2n: Bool
  for +reps: Bool
  for +single: Bool
  for +maps: Bool
  for +m4: Bool
  for +c: M.Coil
  {M.refusals(t, v, rnd, loo, n2n, reps, single, maps, m4, c) == spec_refusals(t, v, rnd, loo, n2n, reps, single, maps, m4, c) : List<Bool>}


law pair_code_is_a_bijection_of_two:
  {[M.pair(2n, 0n), M.pair(2n, 1n)] == [M.Ordered{0n, 1n}, M.Ordered{1n, 0n}] : List<M.Drawing>}

law pair_code_is_a_bijection_of_three:
  {[M.pair(3n, 0n), M.pair(3n, 1n), M.pair(3n, 2n), M.pair(3n, 3n), M.pair(3n, 4n), M.pair(3n, 5n)] == [M.Ordered{0n, 1n}, M.Ordered{0n, 2n}, M.Ordered{1n, 0n}, M.Ordered{1n, 2n}, M.Ordered{2n, 0n}, M.Ordered{2n, 1n}] : List<M.Drawing>}

law pair_code_out_of_range_refused:
  for +u: Nat
  {M.pair(2n, Nat.add(2n, u)) == M.NoPair{} : M.Drawing}

law drawn_target_is_served:
  for +alt: Bool
  for +held: Bool
  {[spec_target(M.served(3n, 1n, M.Drawn{0n}, alt, held)), spec_target(M.served(3n, 1n, M.Drawn{2n}, alt, held))] == [M.Rep{0n}, M.Rep{2n}] : List<M.Ref>}

law target_never_contains_the_input:
  for +alt: Bool
  for +held: Bool
  {[spec_other(1n, spec_target(M.served(3n, 1n, M.First{}, alt, held))), spec_other(1n, spec_target(M.served(3n, 1n, M.Drawn{0n}, alt, held))), spec_other(1n, spec_target(M.served(3n, 1n, M.Drawn{2n}, alt, held)))] == [True{}, True{}, True{}] : List<Bool>}

law validation_targets_are_every_other_repetition:
  for +held: Bool
  {[spec_target(M.served(3n, 0n, M.First{}, True{}, held)), spec_alt(M.served(3n, 0n, M.First{}, True{}, held))] == [M.Rep{1n}, M.Rep{2n}] : List<M.Ref>}

law heldout_does_not_depend_on_the_target:
  for +s: M.Sel
  for +alt: Bool
  {spec_heldout(M.served(3n, 0n, s, alt, True{})) == [M.Rep{2n}, M.Rep{1n}] : List<M.Ref>}

law single_repetition_group_skipped:
  for +k: Nat
  for +s: M.Sel
  for +alt: Bool
  for +held: Bool
  {M.served(1n, k, s, alt, held) == M.Skipped{} : M.Served}

law validation_never_substitutes_a_group:
  {M.on_unreadable(M.substitutes(M.Validation{})) == M.Raised{} : M.Outcome}

law same_repetition_serves_the_drawn_repetition_as_input_and_target:
  for +n: Nat
  for +r: Nat
  {M.served_same(n, r) == M.Served{r, M.Rep{r}, M.Unpublished{}, M.Unpublished{}, M.Unpublished{}} : M.Served}
