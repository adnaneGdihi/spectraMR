import Base

# models/blocks/attention_plan.attention_plan as a decision: which attention a k-space
# backbone builds, at which site, and whether the Fourier bridge builds its attention.
# Python supplies, per declared name, what the live registry and the real vocabulary say
# of it: whether it is the name none or bridge_only (Role), whether AttentionType (the real
# unet block's vocabulary) holds it, the positions it is registered at (down, up,
# bottleneck) and builds_block. The backbone is complex_unet, unet or any other name; the
# width is the bridge's out_channels classed by the test: Outside (None, no Fourier
# bridge), Wide (>= 4, two or more complex coils) or Thin; unet under force_pure_kspace
# builds PureKSpaceUNet, which has no Fourier bridge whatever the width. A Site is On when a module of
# the declared name sits there and Off for nn.Identity, so none is Off on every seam.

type Role is Data:
  IsNone{}
  BridgeOnly{}
  Plain{}

type Name is Data:
  Name{k: Role, real: Bool, down: Bool, up: Bool, bott: Bool, builds: Bool}

type Decl is Data:
  Absent{}
  Says{n: Name}
  Unregistered{}

type Backbone is Data:
  ComplexUnet{}
  Unet{}
  OtherBackbone{}

type Seam is Data:
  NoSeam{}
  RealSeam{}
  ComplexSeam{}

type Width is Data:
  Outside{}
  Wide{}
  Thin{}

type Src is Data:
  Default{}
  Declared{}

type Site is Data:
  Off{}
  On{}

type Bridge is Data:
  NoFourierBridge{}
  NamesNone{}
  Built{}
  Narrow{}

type Why is Data:
  Unknown{}
  NoAttentionSeam{}
  NotRealVocabulary{}
  HalfRegistered{}
  BridgeNeedsCoils{}
  BridgeAbsent{}

type Sites is Data:
  At{block: Site, bott: Site}
  Cannot{w: Why}

type Out is Data:
  Plan{s: Src, block: Site, bott: Site, br: Bridge}
  Refused{w: Why}

# ATTENTION_SEAM: complex_unet and unet are listed; every other backbone has no seam.
def seam(+b: Backbone, pure: Bool, cc: Bool) -> Seam:
  match b:
    case ComplexUnet{}:
      ComplexSeam{}
    case Unet{}:
      match pure:
        case True{}:
          NoSeam{}
        case False{}:
          match cc:
            case True{}:
              ComplexSeam{}
            case False{}:
              RealSeam{}
    case OtherBackbone{}:
      NoSeam{}

# fourier_bridge_built: every backbone but unet under force_pure_kspace (PureKSpaceUNet).
def reach(+b: Backbone, pure: Bool, +wd: Width) -> Width:
  match b:
    case ComplexUnet{}:
      wd
    case Unet{}:
      match pure:
        case True{}:
          Outside{}
        case False{}:
          wd
    case OtherBackbone{}:
      wd

def built(b: Bool) -> Site:
  match b:
    case True{}:
      On{}
    case False{}:
      Off{}

def module(+k: Role, builds: Bool) -> Site:
  match k:
    case IsNone{}:
      Off{}
    case BridgeOnly{}:
      built(builds)
    case Plain{}:
      built(builds)

# _sites on the complex seam: down and up -> the blocks; only the bottleneck -> there.
def complex_sites(+k: Role, down: Bool, up: Bool, bott: Bool, builds: Bool) -> Sites:
  match down:
    case True{}:
      match up:
        case True{}:
          At{module(k, builds), Off{}}
        case False{}:
          Cannot{HalfRegistered{}}
    case False{}:
      match up:
        case True{}:
          Cannot{HalfRegistered{}}
        case False{}:
          match bott:
            case True{}:
              At{Off{}, module(k, True{})}
            case False{}:
              Cannot{HalfRegistered{}}

def sites(+s: Seam, +k: Role, real: Bool, down: Bool, up: Bool, bott: Bool, builds: Bool) -> Sites:
  match s:
    case NoSeam{}:
      match k:
        case IsNone{}:
          At{Off{}, Off{}}
        case BridgeOnly{}:
          At{Off{}, Off{}}
        case Plain{}:
          Cannot{NoAttentionSeam{}}
    case RealSeam{}:
      match real:
        case True{}:
          At{module(k, True{}), Off{}}
        case False{}:
          Cannot{NotRealVocabulary{}}
    case ComplexSeam{}:
      complex_sites(k, down, up, bott, builds)

# The bridge attention: no Fourier bridge, then none, then the width; bridge_only refuses
# where the bridge is absent or narrow, every other name records why.
def bridge(+wd: Width, +k: Role, +s: Src, +bl: Site, +bo: Site) -> Out:
  match wd:
    case Outside{}:
      match k:
        case IsNone{}:
          Plan{s, bl, bo, NoFourierBridge{}}
        case BridgeOnly{}:
          Refused{BridgeAbsent{}}
        case Plain{}:
          Plan{s, bl, bo, NoFourierBridge{}}
    case Wide{}:
      match k:
        case IsNone{}:
          Plan{s, bl, bo, NamesNone{}}
        case BridgeOnly{}:
          Plan{s, bl, bo, Built{}}
        case Plain{}:
          Plan{s, bl, bo, Built{}}
    case Thin{}:
      match k:
        case IsNone{}:
          Plan{s, bl, bo, NamesNone{}}
        case BridgeOnly{}:
          Refused{BridgeNeedsCoils{}}
        case Plain{}:
          Plan{s, bl, bo, Narrow{}}

def finish(+s: Src, +k: Role, +wd: Width, +st: Sites) -> Out:
  match st:
    case Cannot{+y}:
      Refused{y}
    case At{+bl, +bo}:
      bridge(wd, k, s, bl, bo)

def planned(+s: Src, +n: Name, +sm: Seam, +wd: Width) -> Out:
  match n:
    case Name{+k, +real, +down, +up, +bott, +builds}:
      finish(s, k, wd, sites(sm, k, real, down, up, bott, builds))

# The registration of none: down and up, no module, in the real vocabulary.
def none_name() -> Name:
  Name{IsNone{}, True{}, True{}, True{}, False{}, False{}}

def decide(+d: Decl, +b: Backbone, +pure: Bool, +cc: Bool, +wd: Width) -> Out:
  match d:
    case Absent{}:
      planned(Default{}, none_name(), seam(b, pure, cc), reach(b, pure, wd))
    case Says{+n}:
      planned(Declared{}, n, seam(b, pure, cc), reach(b, pure, wd))
    case Unregistered{}:
      Refused{Unknown{}}
