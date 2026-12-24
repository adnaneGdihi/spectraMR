import Base

# infrastructure/training/utils/domain_inference.resolve_output_domain as a decision: the
# domain the generator emits and the cascade tier that decided it. Python supplies the
# classified facts: model.target_domain as written (a domain, absent, or another string),
# what registered_output_domain reads off the @register_model capability (one domain,
# absent, or a value that names no single domain), membership of the two legacy model
# tables, physics.kspace.enable_kspace_recon, loader_serves_kspace (its own owner) and
# whether the coil mode IFFTs inside the dataset. losses.policy.output_domain is passed
# in and never read.

type Dom is Data:
  Image{}
  Kspace{}

type Decl is Data:
  Undeclared{}
  Says{d: Dom}
  Unknown{}

type Reg is Data:
  Absent{}
  Registers{d: Dom}
  Ambiguous{}

type Loss is Data:
  NoLoss{}
  LossSays{d: Dom}
  LossOther{}

type Tier is Data:
  Declared{}
  Registered{}
  Listed{}
  PhysicsRecon{}
  LoaderServes{}
  Default{}

type Out is Data:
  Decided{d: Dom, t: Tier}
  Refused{}

# Tiers 6 and 7: the loader serves k-space, else an image coil mode, else the default.
def loader(serves: Bool, coil_img: Bool) -> Out:
  match serves:
    case True{}:
      Decided{Kspace{}, LoaderServes{}}
    case False{}:
      match coil_img:
        case True{}:
          Decided{Image{}, LoaderServes{}}
        case False{}:
          Decided{Image{}, Default{}}

# Tiers 4 to 7: the legacy tables (k-space first), the physics flag, then the loader.
def fallback(lk: Bool, li: Bool, recon: Bool, serves: Bool, coil_img: Bool) -> Out:
  match lk:
    case True{}:
      Decided{Kspace{}, Listed{}}
    case False{}:
      match li:
        case True{}:
          Decided{Image{}, Listed{}}
        case False{}:
          match recon:
            case True{}:
              Decided{Kspace{}, PhysicsRecon{}}
            case False{}:
              loader(serves, coil_img)

# Tier 2: a registration naming one domain decides; any other registration abstains.
def registered(+r: Reg, lk: Bool, li: Bool, recon: Bool, serves: Bool, coil_img: Bool) -> Out:
  match r:
    case Absent{}:
      fallback(lk, li, recon, serves, coil_img)
    case Registers{+d}:
      Decided{d, Registered{}}
    case Ambiguous{}:
      fallback(lk, li, recon, serves, coil_img)

def decide(+t: Decl, +r: Reg, lk: Bool, li: Bool, recon: Bool, serves: Bool, coil_img: Bool, +l: Loss) -> Out:
  match t:
    case Undeclared{}:
      registered(r, lk, li, recon, serves, coil_img)
    case Says{+d}:
      Decided{d, Declared{}}
    case Unknown{}:
      Refused{}
