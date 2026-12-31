import Base
import ./model.bend as M

# Intent. "All solvers need to be reachable and if included they need to respect their
# conditions" (owner, 2026-12-24). A library solver runs at a declared seat if and only if
# every condition of the pair holds; otherwise the arm is refused and told the first
# condition it breaks (non-negotiable 3). A trainable network is trained through a solver
# only where the backward pass is exact; where it is not, the seat is refused, unless it runs
# after the stages and the arm declares its result report-only. Every class of solver that
# reads and gives something a seat uses has a seat. Owned by a human.
#
# Scope: proved of seat_plan (infrastructure/physics/solver_positions.py), the one owner of
# physics.solvers.<position>, over its whole finite fact space. The differential
# (tests/verification/bend/test_bend_solver_position.py) enumerates that space against this
# model, one unknown domain name each way included, and runs every solver of the installed
# spectramr_io through solver_facts: each must have a seat in positions_of, each seat a
# solver, and each seat must get what the row says the solver returns. NOT covered: that a
# row is true of the solver's code; that an image is linear in its reference (a float fact,
# read from `linear`, `x_ref` and `training`); the accuracy of the backward pass, truncated
# solves included; the gradient of a learnable mu, which seat_plan is not told about; how the
# arm's six flags are computed; and that the builder and the audit call seat_plan at all.

# When a seat runs: before the network, inside every stage on the network's current image, or
# on the final image after all stages.
type Runs is Data:
  Before{}
  InStage{}
  AfterStages{}

def runs(p: M.Pos) -> Runs:
  match p:
    case M.KspaceFill{}:
      Before{}
    case M.CoilMaps{}:
      Before{}
    case M.InitialRecon{}:
      Before{}
    case M.InputFit{}:
      Before{}
    case M.DataConsistency{}:
      InStage{}
    case M.ImageStep{}:
      AfterStages{}
    case M.OutputFit{}:
      AfterStages{}

def is_before(w: Runs) -> Bool:
  match w:
    case Before{}:
      True{}
    case InStage{}:
      False{}
    case AfterStages{}:
      False{}

def is_in_stage(w: Runs) -> Bool:
  match w:
    case Before{}:
      False{}
    case InStage{}:
      True{}
    case AfterStages{}:
      False{}

def is_after_stages(w: Runs) -> Bool:
  match w:
    case Before{}:
      False{}
    case InStage{}:
      False{}
    case AfterStages{}:
      True{}

# What a solver of each output class can be used for.
def yields_kspace(g: M.Out) -> Bool:
  match g:
    case M.GivesKspace{}:
      True{}
    case M.GivesImage{}:
      False{}
    case M.GivesMaps{}:
      False{}
    case M.GivesImageAndMaps{}:
      False{}
    case M.GivesParameters{}:
      False{}
    case M.GivesOther{}:
      False{}

def yields_image(g: M.Out) -> Bool:
  match g:
    case M.GivesKspace{}:
      False{}
    case M.GivesImage{}:
      True{}
    case M.GivesMaps{}:
      False{}
    case M.GivesImageAndMaps{}:
      True{}
    case M.GivesParameters{}:
      False{}
    case M.GivesOther{}:
      False{}

def yields_only_an_image(g: M.Out) -> Bool:
  match g:
    case M.GivesKspace{}:
      False{}
    case M.GivesImage{}:
      True{}
    case M.GivesMaps{}:
      False{}
    case M.GivesImageAndMaps{}:
      False{}
    case M.GivesParameters{}:
      False{}
    case M.GivesOther{}:
      False{}

def yields_maps(g: M.Out) -> Bool:
  match g:
    case M.GivesKspace{}:
      False{}
    case M.GivesImage{}:
      False{}
    case M.GivesMaps{}:
      True{}
    case M.GivesImageAndMaps{}:
      True{}
    case M.GivesParameters{}:
      False{}
    case M.GivesOther{}:
      False{}

def yields_parameters(g: M.Out) -> Bool:
  match g:
    case M.GivesKspace{}:
      False{}
    case M.GivesImage{}:
      False{}
    case M.GivesMaps{}:
      False{}
    case M.GivesImageAndMaps{}:
      False{}
    case M.GivesParameters{}:
      True{}
    case M.GivesOther{}:
      False{}

def pick(r: M.In, k: Bool, i: Bool, c: Bool) -> Bool:
  match r:
    case M.ReadsKspace{}:
      k
    case M.ReadsImage{}:
      i
    case M.ReadsCoilImages{}:
      c
    case M.ReadsOther{}:
      False{}

# Measured k-space is handed to the seats before the network and to data consistency. A fit
# before the network may also start from images; what follows the network reads its image.
def fits(p: M.Pos, +r: M.In, +g: M.Out) -> Bool:
  match p:
    case M.KspaceFill{}:
      pick(r, yields_kspace(g), False{}, False{})
    case M.CoilMaps{}:
      pick(r, yields_maps(g), False{}, False{})
    case M.InitialRecon{}:
      pick(r, yields_image(g), False{}, False{})
    case M.InputFit{}:
      pick(r, yields_parameters(g), yields_parameters(g), yields_parameters(g))
    case M.DataConsistency{}:
      pick(r, yields_only_an_image(g), False{}, False{})
    case M.ImageStep{}:
      pick(r, False{}, yields_only_an_image(g), False{})
    case M.OutputFit{}:
      pick(r, False{}, yields_parameters(g), False{})

# The gradient a trainable network needs and does not get. Only a solver linear in its
# reference has an exact one, and only data consistency hands the network's image over as the
# reference; after the stages it is the data, so the seat must be declared report-only.
def gradient_missing(w: Runs, trainable: Bool, lin: Bool, report: Bool) -> Bool:
  match w:
    case Before{}:
      False{}
    case InStage{}:
      Bool.and(trainable, Bool.not(lin))
    case AfterStages{}:
      Bool.and(trainable, Bool.not(report))

type Check is Data:
  Check{reason: M.Why, broken: Bool}

# Every condition, in the order a refusal names them.
def conditions(+p: M.Pos, +r: M.In, +g: M.Out, ref: Bool, slot: Bool, inputs: Bool, phase: Bool, sampling: Bool, trainable: Bool, lin: Bool, report: Bool) -> List<Check>:
  [ Check{M.WrongDomain{}, Bool.not(fits(p, r, g))},
    Check{M.NoReference{}, Bool.and(is_in_stage(runs(p)), Bool.not(ref))},
    Check{M.NoSlot{}, Bool.and(is_in_stage(runs(p)), Bool.not(slot))},
    Check{M.MissingInput{}, Bool.not(inputs)},
    Check{M.WrongPhase{}, Bool.not(phase)},
    Check{M.WrongSampling{}, Bool.not(sampling)},
    Check{M.NoGradient{}, gradient_missing(runs(p), trainable, lin, report)} ]

def why_or(b: Bool, w: M.Why, rest: M.Why) -> M.Why:
  match b:
    case True{}:
      w
    case False{}:
      rest

def first_broken(cs: List<Check>) -> M.Why:
  match cs:
    case Nil{}:
      M.NoRefusalField{}
    case Con{h, t}:
      match h:
        case Check{w, b}:
          why_or(b, w, first_broken(t))

def all_hold(cs: List<Check>) -> Bool:
  match cs:
    case Nil{}:
      True{}
    case Con{h, t}:
      match h:
        case Check{w, b}:
          Bool.and(Bool.not(b), all_hold(t))

# What the seat does with the gradient once every condition holds.
def way(w: Runs, trainable: Bool) -> M.Grad:
  match w:
    case Before{}:
      M.NotNeeded{}
    case InStage{}:
      match trainable:
        case True{}:
          M.Exact{}
        case False{}:
          M.NotNeeded{}
    case AfterStages{}:
      match trainable:
        case True{}:
          M.Detached{}
        case False{}:
          M.NotNeeded{}

def spec_plan(ok: Bool, g: M.Grad, w: M.Why) -> M.Plan:
  match ok:
    case True{}:
      M.Plan{g, M.NoRefusalField{}}
    case False{}:
      M.Plan{M.NoGradientField{}, w}

# Readings of a plan.
def gradient_of(q: M.Plan) -> M.Grad:
  match q:
    case M.Plan{g, w}:
      g

def refusal_of(q: M.Plan) -> M.Why:
  match q:
    case M.Plan{g, w}:
      w

def some_gradient(g: M.Grad) -> Bool:
  match g:
    case M.NoGradientField{}:
      False{}
    case M.NotNeeded{}:
      True{}
    case M.Exact{}:
      True{}
    case M.Detached{}:
      True{}

def some_refusal(w: M.Why) -> Bool:
  match w:
    case M.NoRefusalField{}:
      False{}
    case M.WrongDomain{}:
      True{}
    case M.NoReference{}:
      True{}
    case M.NoSlot{}:
      True{}
    case M.MissingInput{}:
      True{}
    case M.WrongPhase{}:
      True{}
    case M.WrongSampling{}:
      True{}
    case M.NoGradient{}:
      True{}

def is_no_gradient(w: M.Why) -> Bool:
  match w:
    case M.NoRefusalField{}:
      False{}
    case M.WrongDomain{}:
      False{}
    case M.NoReference{}:
      False{}
    case M.NoSlot{}:
      False{}
    case M.MissingInput{}:
      False{}
    case M.WrongPhase{}:
      False{}
    case M.WrongSampling{}:
      False{}
    case M.NoGradient{}:
      True{}

def is_not_needed(g: M.Grad) -> Bool:
  match g:
    case M.NoGradientField{}:
      False{}
    case M.NotNeeded{}:
      True{}
    case M.Exact{}:
      False{}
    case M.Detached{}:
      False{}

def is_exact(g: M.Grad) -> Bool:
  match g:
    case M.NoGradientField{}:
      False{}
    case M.NotNeeded{}:
      False{}
    case M.Exact{}:
      True{}
    case M.Detached{}:
      False{}

def is_detached(g: M.Grad) -> Bool:
  match g:
    case M.NoGradientField{}:
      False{}
    case M.NotNeeded{}:
      False{}
    case M.Exact{}:
      False{}
    case M.Detached{}:
      True{}

# A seat is built only when it carries a gradient and no refusal.
def is_built(+q: M.Plan) -> Bool:
  Bool.and(some_gradient(gradient_of(q)), Bool.not(some_refusal(refusal_of(q))))

# The plan speaks of a gradient: it uses one, cuts one, or is refused for want of one.
def asks_for_a_gradient(+q: M.Plan) -> Bool:
  Bool.or(is_exact(gradient_of(q)),
    Bool.or(is_detached(gradient_of(q)), is_no_gradient(refusal_of(q))))

# ---- when a seat is built ----

# Every condition holds, or the seat is not built; and when all hold it is.
law built_iff_every_condition_holds:
  for p: M.Pos
  for r: M.In
  for g: M.Out
  for ref: Bool
  for slot: Bool
  for inputs: Bool
  for phase: Bool
  for sampling: Bool
  for trainable: Bool
  for lin: Bool
  for report: Bool
  {is_built(M.seat_plan(p, r, g, ref, slot, inputs, phase, sampling, trainable, lin, report)) == all_hold(conditions(p, r, g, ref, slot, inputs, phase, sampling, trainable, lin, report)) : Bool}

# The reported reason is the first broken condition of the list above, and none when none is.
law the_reason_is_the_first_broken_condition:
  for p: M.Pos
  for r: M.In
  for g: M.Out
  for ref: Bool
  for slot: Bool
  for inputs: Bool
  for phase: Bool
  for sampling: Bool
  for trainable: Bool
  for lin: Bool
  for report: Bool
  {refusal_of(M.seat_plan(p, r, g, ref, slot, inputs, phase, sampling, trainable, lin, report)) == first_broken(conditions(p, r, g, ref, slot, inputs, phase, sampling, trainable, lin, report)) : M.Why}

# A plan carries a gradient or a refusal, never both and never neither.
law a_plan_is_built_or_refused_never_both:
  for p: M.Pos
  for r: M.In
  for g: M.Out
  for ref: Bool
  for slot: Bool
  for inputs: Bool
  for phase: Bool
  for sampling: Bool
  for trainable: Bool
  for lin: Bool
  for report: Bool
  {Bool.xor(some_gradient(gradient_of(M.seat_plan(p, r, g, ref, slot, inputs, phase, sampling, trainable, lin, report))), some_refusal(refusal_of(M.seat_plan(p, r, g, ref, slot, inputs, phase, sampling, trainable, lin, report)))) == True{} : Bool}

# ---- each condition alone refuses, whatever the others are ----

# A solver whose input or output the seat cannot use; an unknown domain name fits nowhere.
law a_domain_the_seat_cannot_use_refuses:
  for p: M.Pos
  for r: M.In
  for g: M.Out
  for ref: Bool
  for slot: Bool
  for inputs: Bool
  for phase: Bool
  for sampling: Bool
  for trainable: Bool
  for lin: Bool
  for report: Bool
  {Bool.and(Bool.not(fits(p, r, g)), is_built(M.seat_plan(p, r, g, ref, slot, inputs, phase, sampling, trainable, lin, report))) == False{} : Bool}

# Data consistency pulls towards the network's image, so the solver must take a reference.
law data_consistency_without_a_reference_refuses:
  for r: M.In
  for g: M.Out
  for slot: Bool
  for inputs: Bool
  for phase: Bool
  for sampling: Bool
  for trainable: Bool
  for lin: Bool
  for report: Bool
  {is_built(M.seat_plan(M.DataConsistency{}, r, g, False{}, slot, inputs, phase, sampling, trainable, lin, report)) == False{} : Bool}

# A model that runs no data-consistency step per stage has nowhere to put the solver.
law data_consistency_without_a_slot_refuses:
  for r: M.In
  for g: M.Out
  for ref: Bool
  for inputs: Bool
  for phase: Bool
  for sampling: Bool
  for trainable: Bool
  for lin: Bool
  for report: Bool
  {is_built(M.seat_plan(M.DataConsistency{}, r, g, ref, False{}, inputs, phase, sampling, trainable, lin, report)) == False{} : Bool}

law an_undelivered_input_refuses:
  for p: M.Pos
  for r: M.In
  for g: M.Out
  for ref: Bool
  for slot: Bool
  for phase: Bool
  for sampling: Bool
  for trainable: Bool
  for lin: Bool
  for report: Bool
  {is_built(M.seat_plan(p, r, g, ref, slot, False{}, phase, sampling, trainable, lin, report)) == False{} : Bool}

law data_without_the_phase_refuse:
  for p: M.Pos
  for r: M.In
  for g: M.Out
  for ref: Bool
  for slot: Bool
  for inputs: Bool
  for sampling: Bool
  for trainable: Bool
  for lin: Bool
  for report: Bool
  {is_built(M.seat_plan(p, r, g, ref, slot, inputs, False{}, sampling, trainable, lin, report)) == False{} : Bool}

law a_sampling_the_solver_rejects_refuses:
  for p: M.Pos
  for r: M.In
  for g: M.Out
  for ref: Bool
  for slot: Bool
  for inputs: Bool
  for phase: Bool
  for trainable: Bool
  for lin: Bool
  for report: Bool
  {is_built(M.seat_plan(p, r, g, ref, slot, inputs, phase, False{}, trainable, lin, report)) == False{} : Bool}

# ---- the gradient ----

# A solver whose image is not linear in the reference is never trained through.
law a_solver_not_linear_in_its_reference_is_never_trained_through:
  for p: M.Pos
  for r: M.In
  for g: M.Out
  for ref: Bool
  for slot: Bool
  for inputs: Bool
  for phase: Bool
  for sampling: Bool
  for trainable: Bool
  for report: Bool
  {is_exact(gradient_of(M.seat_plan(p, r, g, ref, slot, inputs, phase, sampling, trainable, False{}, report))) == False{} : Bool}

# Nor is it put between a trainable network and its loss: data consistency with it refuses,
# declared report-only or not.
law data_consistency_without_an_exact_gradient_refuses:
  for r: M.In
  for g: M.Out
  for ref: Bool
  for slot: Bool
  for inputs: Bool
  for phase: Bool
  for sampling: Bool
  for report: Bool
  {is_built(M.seat_plan(M.DataConsistency{}, r, g, ref, slot, inputs, phase, sampling, True{}, False{}, report)) == False{} : Bool}

# After the stages a trainable network gets no gradient through the solver, so the seat is
# refused unless the arm declares its result report-only.
law after_the_stages_an_undeclared_missing_gradient_refuses:
  for p: M.Pos
  for r: M.In
  for g: M.Out
  for ref: Bool
  for slot: Bool
  for inputs: Bool
  for phase: Bool
  for sampling: Bool
  for lin: Bool
  {Bool.and(is_after_stages(runs(p)), is_built(M.seat_plan(p, r, g, ref, slot, inputs, phase, sampling, True{}, lin, False{}))) == False{} : Bool}

# A seat on a trainable network's output never says that no gradient is needed: a cut
# gradient is declared, never silent.
law a_gradient_is_never_dropped_in_silence:
  for p: M.Pos
  for r: M.In
  for g: M.Out
  for ref: Bool
  for slot: Bool
  for inputs: Bool
  for phase: Bool
  for sampling: Bool
  for lin: Bool
  for report: Bool
  {Bool.and(Bool.not(is_before(runs(p))), is_not_needed(gradient_of(M.seat_plan(p, r, g, ref, slot, inputs, phase, sampling, True{}, lin, report)))) == False{} : Bool}

# A result is detached only where the arm declares it report-only.
law detached_only_when_declared:
  for p: M.Pos
  for r: M.In
  for g: M.Out
  for ref: Bool
  for slot: Bool
  for inputs: Bool
  for phase: Bool
  for sampling: Bool
  for trainable: Bool
  for lin: Bool
  {is_detached(gradient_of(M.seat_plan(p, r, g, ref, slot, inputs, phase, sampling, trainable, lin, False{}))) == False{} : Bool}

law data_consistency_is_never_detached:
  for r: M.In
  for g: M.Out
  for ref: Bool
  for slot: Bool
  for inputs: Bool
  for phase: Bool
  for sampling: Bool
  for trainable: Bool
  for lin: Bool
  for report: Bool
  {is_detached(gradient_of(M.seat_plan(M.DataConsistency{}, r, g, ref, slot, inputs, phase, sampling, trainable, lin, report))) == False{} : Bool}

# Liveness: an exact gradient is used whenever a trainable network needs it, and declaring
# the seat report-only does not take it away.
law an_exact_gradient_is_used:
  for report: Bool
  {M.seat_plan(M.DataConsistency{}, M.ReadsKspace{}, M.GivesImage{}, True{}, True{}, True{}, True{}, True{}, True{}, True{}, report) == M.Plan{M.Exact{}, M.NoRefusalField{}} : M.Plan}

# Declaring report-only changes a plan in one way: a refusal for want of a gradient is
# lifted. Every other refusal, and every built seat, stays as it was.
def unless_no_gradient(lifts: Bool, lifted: M.Plan, kept: M.Plan) -> M.Plan:
  match lifts:
    case True{}:
      lifted
    case False{}:
      kept

law report_only_lifts_nothing_but_the_missing_gradient:
  for p: M.Pos
  for r: M.In
  for g: M.Out
  for ref: Bool
  for slot: Bool
  for inputs: Bool
  for phase: Bool
  for sampling: Bool
  for trainable: Bool
  for lin: Bool
  {M.seat_plan(p, r, g, ref, slot, inputs, phase, sampling, trainable, lin, True{}) == unless_no_gradient(is_no_gradient(refusal_of(M.seat_plan(p, r, g, ref, slot, inputs, phase, sampling, trainable, lin, False{}))), M.seat_plan(p, r, g, ref, slot, inputs, phase, sampling, trainable, lin, True{}), M.seat_plan(p, r, g, ref, slot, inputs, phase, sampling, trainable, lin, False{})) : M.Plan}

# A seat before the network has nothing trainable upstream, so it asks for no gradient.
law a_seat_before_the_network_never_asks_for_a_gradient:
  for p: M.Pos
  for r: M.In
  for g: M.Out
  for ref: Bool
  for slot: Bool
  for inputs: Bool
  for phase: Bool
  for sampling: Bool
  for trainable: Bool
  for lin: Bool
  for report: Bool
  {Bool.and(is_before(runs(p)), asks_for_a_gradient(M.seat_plan(p, r, g, ref, slot, inputs, phase, sampling, trainable, lin, report))) == False{} : Bool}

# Nor does any seat behind a network that does not train.
law a_frozen_network_never_asks_for_a_gradient:
  for p: M.Pos
  for r: M.In
  for g: M.Out
  for ref: Bool
  for slot: Bool
  for inputs: Bool
  for phase: Bool
  for sampling: Bool
  for lin: Bool
  for report: Bool
  {asks_for_a_gradient(M.seat_plan(p, r, g, ref, slot, inputs, phase, sampling, False{}, lin, report)) == False{} : Bool}

# ---- reachability ----

# The solver classes that have a seat, by what they read and give. The differential fails
# when an installed solver belongs to a class outside this table.
def served(r: M.In, +g: M.Out) -> Bool:
  match r:
    case M.ReadsKspace{}:
      Bool.or(yields_kspace(g), Bool.or(yields_image(g), Bool.or(yields_maps(g), yields_parameters(g))))
    case M.ReadsImage{}:
      Bool.or(yields_only_an_image(g), yields_parameters(g))
    case M.ReadsCoilImages{}:
      yields_parameters(g)
    case M.ReadsOther{}:
      False{}

# The seat is built in an arm that supplies everything and declares the result report-only.
def seated(+p: M.Pos, +r: M.In, +g: M.Out, ref: Bool, trainable: Bool, lin: Bool) -> Bool:
  is_built(M.seat_plan(p, r, g, ref, True{}, True{}, True{}, True{}, trainable, lin, True{}))

def somewhere(+r: M.In, +g: M.Out, +ref: Bool, +trainable: Bool, +lin: Bool) -> Bool:
  Bool.or(seated(M.KspaceFill{}, r, g, ref, trainable, lin),
    Bool.or(seated(M.CoilMaps{}, r, g, ref, trainable, lin),
      Bool.or(seated(M.InitialRecon{}, r, g, ref, trainable, lin),
        Bool.or(seated(M.InputFit{}, r, g, ref, trainable, lin),
          Bool.or(seated(M.ImageStep{}, r, g, ref, trainable, lin),
            Bool.or(seated(M.OutputFit{}, r, g, ref, trainable, lin),
              seated(M.DataConsistency{}, r, g, ref, trainable, lin)))))))

# Every served class has a seat, with or without a reference, a linear image or a trainable
# network; a class outside the table has none.
law every_served_class_has_a_seat:
  for r: M.In
  for g: M.Out
  for ref: Bool
  for trainable: Bool
  for lin: Bool
  {somewhere(r, g, ref, trainable, lin) == served(r, g) : Bool}

# ---- the whole decision ----

law model_is_spec:
  for p: M.Pos
  for r: M.In
  for g: M.Out
  for ref: Bool
  for slot: Bool
  for inputs: Bool
  for phase: Bool
  for sampling: Bool
  for trainable: Bool
  for lin: Bool
  for report: Bool
  {M.seat_plan(p, r, g, ref, slot, inputs, phase, sampling, trainable, lin, report) == spec_plan(all_hold(conditions(p, r, g, ref, slot, inputs, phase, sampling, trainable, lin, report)), way(runs(p), trainable), first_broken(conditions(p, r, g, ref, slot, inputs, phase, sampling, trainable, lin, report))) : M.Plan}
