import Base

# The model-input preparation of one step as a decision. The training side is the gate in
# BaseTrainingStrategy.train_step (base.py), `_prepare_model_input(x) if
# prepares_model_input else x`; the validation side is validation_prepared_input
# (mixins/metrics_mixin.py); both prepare through KspaceMixin._prepare_model_input
# (mixins/kspace.py). Python supplies the class's prepares_model_input declaration and
# the classified facts of the case: whether the input is a mapping or a complex,
# real-stacked (4-D, even channel count) or other real tensor, whether model.input_type
# reads "kspace", model.model_domain as image, kspace, undeclared or another string, and
# whether the declared pre_model chain ends in k-space (declared_chain_domain).

type Phase is Data:
  Train{}
  Val{}

type Form is Data:
  Complex{}
  Stacked{}
  Plain{}

type Shape is Data:
  Mapping{}
  Tensor{k: Form}

type Dom is Data:
  Image{}
  Kspace{}

type MDom is Data:
  Undeclared{}
  Says{d: Dom}
  Other{}

type Prep is Data:
  AsLoaded{}
  Picked{}
  Kept{}
  ToKspace{}
  ToImage{}
  Refused{}

# An image model: k-space input is inverse-transformed, an image is fed as is.
def to_image_model(k: Bool) -> Prep:
  match k:
    case True{}:
      ToImage{}
    case False{}:
      Kept{}

# A k-space model: an image is forward-transformed, k-space is fed as is.
def to_kspace_model(k: Bool) -> Prep:
  match k:
    case True{}:
      Kept{}
    case False{}:
      ToKspace{}

# An undeclared model domain reads "image"; any other string is refused.
def convert(k: Bool, +m: MDom) -> Prep:
  match m:
    case Undeclared{}:
      to_image_model(k)
    case Says{+d}:
      match d:
        case Image{}:
          to_image_model(k)
        case Kspace{}:
          to_kspace_model(k)
    case Other{}:
      Refused{}

# A declared image->k-space pre_model bridge owns the FFT: an image defers to it, and an
# input already in k-space refuses.
def tensor(br: Bool, k: Bool, +m: MDom) -> Prep:
  match br:
    case True{}:
      match k:
        case True{}:
          Refused{}
        case False{}:
          Kept{}
    case False{}:
      convert(k, m)

# A complex tensor is k-space; a real-stacked one is k-space iff input_type says so.
def prepare(+s: Shape, it: Bool, +m: MDom, br: Bool) -> Prep:
  match s:
    case Mapping{}:
      Picked{}
    case Tensor{+k}:
      match k:
        case Complex{}:
          tensor(br, True{}, m)
        case Stacked{}:
          tensor(br, it, m)
        case Plain{}:
          tensor(br, False{}, m)

# The class declaration decides whether the preparation runs at all.
def gate(d: Bool, +s: Shape, it: Bool, +m: MDom, br: Bool) -> Prep:
  match d:
    case True{}:
      prepare(s, it, m, br)
    case False{}:
      AsLoaded{}

def decide(d: Bool, +p: Phase, +s: Shape, it: Bool, +m: MDom, br: Bool) -> Prep:
  match p:
    case Train{}:
      gate(d, s, it, m, br)
    case Val{}:
      gate(d, s, it, m, br)
