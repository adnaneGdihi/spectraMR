import Base

# infrastructure/physics/solver_positions.seat_plan as a decision, condition by condition in
# the order Python checks them. Python supplies the classified solver row (solver_facts) and
# the arm's six flags. A Plan keeps SeatPlan's two optional fields apart, so that a plan with
# both or with neither can be written down and ruled out.

type Pos is Data:
  KspaceFill{}
  CoilMaps{}
  InitialRecon{}
  InputFit{}
  DataConsistency{}
  ImageStep{}
  OutputFit{}

type In is Data:
  ReadsKspace{}
  ReadsImage{}
  ReadsCoilImages{}
  ReadsOther{}

type Out is Data:
  GivesKspace{}
  GivesImage{}
  GivesMaps{}
  GivesImageAndMaps{}
  GivesParameters{}
  GivesOther{}

type Grad is Data:
  NoGradientField{}
  NotNeeded{}
  Exact{}
  Detached{}

type Why is Data:
  NoRefusalField{}
  WrongDomain{}
  NoReference{}
  NoSlot{}
  MissingInput{}
  WrongPhase{}
  WrongSampling{}
  NoGradient{}

type Plan is Data:
  Plan{gradient: Grad, refusal: Why}

def built(g: Grad) -> Plan:
  Plan{g, NoRefusalField{}}

def refuse(w: Why) -> Plan:
  Plan{NoGradientField{}, w}

def when(b: Bool, +x: Plan, +y: Plan) -> Plan:
  match b:
    case True{}:
      x
    case False{}:
      y

def is_kspace(r: In) -> Bool:
  match r:
    case ReadsKspace{}:
      True{}
    case ReadsImage{}:
      False{}
    case ReadsCoilImages{}:
      False{}
    case ReadsOther{}:
      False{}

def is_image(r: In) -> Bool:
  match r:
    case ReadsKspace{}:
      False{}
    case ReadsImage{}:
      True{}
    case ReadsCoilImages{}:
      False{}
    case ReadsOther{}:
      False{}

def is_known(r: In) -> Bool:
  match r:
    case ReadsKspace{}:
      True{}
    case ReadsImage{}:
      True{}
    case ReadsCoilImages{}:
      True{}
    case ReadsOther{}:
      False{}

# _READS
def reads(p: Pos, +r: In) -> Bool:
  match p:
    case KspaceFill{}:
      is_kspace(r)
    case CoilMaps{}:
      is_kspace(r)
    case InitialRecon{}:
      is_kspace(r)
    case InputFit{}:
      is_known(r)
    case DataConsistency{}:
      is_kspace(r)
    case ImageStep{}:
      is_image(r)
    case OutputFit{}:
      is_image(r)

def out_in(g: Out, k: Bool, i: Bool, m: Bool, im: Bool, q: Bool) -> Bool:
  match g:
    case GivesKspace{}:
      k
    case GivesImage{}:
      i
    case GivesMaps{}:
      m
    case GivesImageAndMaps{}:
      im
    case GivesParameters{}:
      q
    case GivesOther{}:
      False{}

# _GIVES; out_in's flags: kspace, image, coil_maps, image_and_coils, parameters
def gives(p: Pos, +g: Out) -> Bool:
  match p:
    case KspaceFill{}:
      out_in(g, True{}, False{}, False{}, False{}, False{})
    case CoilMaps{}:
      out_in(g, False{}, False{}, True{}, True{}, False{})
    case InitialRecon{}:
      out_in(g, False{}, True{}, False{}, True{}, False{})
    case InputFit{}:
      out_in(g, False{}, False{}, False{}, False{}, True{})
    case DataConsistency{}:
      out_in(g, False{}, True{}, False{}, False{}, False{})
    case ImageStep{}:
      out_in(g, False{}, True{}, False{}, False{}, False{})
    case OutputFit{}:
      out_in(g, False{}, False{}, False{}, False{}, True{})

# AFTER_NETWORK
def after(p: Pos) -> Bool:
  match p:
    case KspaceFill{}:
      False{}
    case CoilMaps{}:
      False{}
    case InitialRecon{}:
      False{}
    case InputFit{}:
      False{}
    case DataConsistency{}:
      True{}
    case ImageStep{}:
      True{}
    case OutputFit{}:
      True{}

def is_dc(p: Pos) -> Bool:
  match p:
    case KspaceFill{}:
      False{}
    case CoilMaps{}:
      False{}
    case InitialRecon{}:
      False{}
    case InputFit{}:
      False{}
    case DataConsistency{}:
      True{}
    case ImageStep{}:
      False{}
    case OutputFit{}:
      False{}

def by_gradient(+p: Pos, trainable: Bool, +lin: Bool, +report: Bool) -> Plan:
  when(Bool.or(Bool.not(after(p)), Bool.not(trainable)), built(NotNeeded{}),
    when(is_dc(p),
      when(lin, built(Exact{}), refuse(NoGradient{})),
      when(report, built(Detached{}), refuse(NoGradient{}))))

def by_inputs(inputs: Bool, phase: Bool, sampling: Bool, +rest: Plan) -> Plan:
  when(Bool.not(inputs), refuse(MissingInput{}),
    when(Bool.not(phase), refuse(WrongPhase{}),
      when(Bool.not(sampling), refuse(WrongSampling{}), rest)))

def seat_plan(+p: Pos, +r: In, +g: Out, ref: Bool, slot: Bool, inputs: Bool, phase: Bool, sampling: Bool, trainable: Bool, +lin: Bool, +report: Bool) -> Plan:
  when(Bool.not(Bool.and(reads(p, r), gives(p, g))), refuse(WrongDomain{}),
    when(Bool.and(is_dc(p), Bool.not(ref)), refuse(NoReference{}),
      when(Bool.and(is_dc(p), Bool.not(slot)), refuse(NoSlot{}),
        by_inputs(inputs, phase, sampling, by_gradient(p, trainable, lin, report)))))
