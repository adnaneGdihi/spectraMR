import Base

# The load-time guards of the k-space cold-diffusion generator, one decision each: what
# the checkpoint's marker says (absent, one value, several), what the arm declares for that
# fact in legacy_checkpoint_markers, and the verdict Load or Refuse(why). Every build
# stamps every marker, so an absent marker is never read as agreement: it loads only under
# a declaration of that fact, which is compared with the build as a marker would be, and a
# marker the state dict does carry always wins over the declaration. Python supplies the
# markers it found in a state dict, the declaration and the build's values; it compares the
# numbers and strings, the model decides over the relations. Nothing here is a float or a tensor.

# A marker the state dict may carry, set against the build's value for it: no marker, one
# equal to the build's, or one that differs.
type Rel is Data:
  NoMark{}
  AtBuild{}
  OffBuild{}

# What legacy_checkpoint_markers says about this guard's fact, against the build's value:
# nothing at all, a declaration of some other fact only, this fact equal to the build's, or
# this fact different from it.
type Dcl is Data:
  NoDecl{}
  OtherDecl{}
  DeclEq{}
  DeclNe{}

type Why is Data:
  KArch{}
  KPredates{}
  KResidual{}
  KBoth{}
  KUnits{}
  KScale{}
  KScaleMany{}
  KLegacyRecord{}
  KNoEvidence{}
  KOtherLadder{}
  KRule{}
  KUnmarkedArch{}
  KUnmarkedResidual{}
  KUnmarkedUnits{}
  KUnmarkedScale{}
  KUnmarkedRule{}

type V is Data:
  Load{}
  Refuse{k: Why}

# How many markers of one family the state dict carries, and whether the one equals the build.
type Stt is Data:
  NoMarker{}
  OneEq{}
  OneNe{}
  Many{}

def load_if(b: Bool, +k: Why) -> V:
  match b:
    case True{}:
      Load{}
    case False{}:
      Refuse{k}

def flip(b: Bool) -> Bool:
  match b:
    case True{}:
      False{}
    case False{}:
      True{}

def same(a: Bool, +b: Bool) -> Bool:
  match a:
    case True{}:
      b
    case False{}:
      flip(b)

# _refuse_other_arch_version: no marker refuses unless arch_version is declared; a declared
# value is compared with the build's version as a marker would be.
def arch(+m: Rel, +d: Dcl) -> V:
  match m:
    case NoMark{}:
      match d:
        case NoDecl{}:
          Refuse{KUnmarkedArch{}}
        case OtherDecl{}:
          Refuse{KUnmarkedArch{}}
        case DeclEq{}:
          Load{}
        case DeclNe{}:
          Refuse{KArch{}}
    case AtBuild{}:
      Load{}
    case OffBuild{}:
      Refuse{KArch{}}

# _refuse_other_output_residual: both markers refuse first; a build that owns the marker
# (kspace_former) refuses a state dict that carries neither, declared or not; otherwise no
# marker refuses unless output_residual is declared.
def residual_vs(saved_input: Bool, built_input: Bool) -> V:
  load_if(same(saved_input, built_input), KResidual{})

def residual_unmarked(marked: Bool, +d: Dcl) -> V:
  match marked:
    case True{}:
      Refuse{KPredates{}}
    case False{}:
      match d:
        case NoDecl{}:
          Refuse{KUnmarkedResidual{}}
        case OtherDecl{}:
          Refuse{KUnmarkedResidual{}}
        case DeclEq{}:
          Load{}
        case DeclNe{}:
          Refuse{KResidual{}}

def residual_no_input(has_none: Bool, marked: Bool, built_input: Bool, +d: Dcl) -> V:
  match has_none:
    case True{}:
      residual_vs(False{}, built_input)
    case False{}:
      residual_unmarked(marked, d)

def residual(has_input: Bool, has_none: Bool, marked: Bool, built_input: Bool, +d: Dcl) -> V:
  match has_input:
    case True{}:
      match has_none:
        case True{}:
          Refuse{KBoth{}}
        case False{}:
          residual_vs(True{}, built_input)
    case False{}:
      residual_no_input(has_none, marked, built_input, d)

# _refuse_other_network_units: no marker refuses unless network_kspace_units is declared;
# several never match any build, whatever is declared. A dotted key is no marker.
def units(+s: Stt, +d: Dcl) -> V:
  match s:
    case NoMarker{}:
      match d:
        case NoDecl{}:
          Refuse{KUnmarkedUnits{}}
        case OtherDecl{}:
          Refuse{KUnmarkedUnits{}}
        case DeclEq{}:
          Load{}
        case DeclNe{}:
          Refuse{KUnits{}}
    case OneEq{}:
      Load{}
    case OneNe{}:
      Refuse{KUnits{}}
    case Many{}:
      Refuse{KUnits{}}

# _refuse_mismatched_timestep_scale: no marker refuses unless timestep_embedding_scale is
# declared; several raise, before any declaration is read. A dotted key is no marker.
def scale(+s: Stt, +d: Dcl) -> V:
  match s:
    case NoMarker{}:
      match d:
        case NoDecl{}:
          Refuse{KUnmarkedScale{}}
        case OtherDecl{}:
          Refuse{KUnmarkedScale{}}
        case DeclEq{}:
          Load{}
        case DeclNe{}:
          Refuse{KScale{}}
    case OneEq{}:
      Load{}
    case OneNe{}:
      Refuse{KScale{}}
    case Many{}:
      Refuse{KScaleMany{}}

# _refuse_other_horizon. The ladder a checkpoint names is its stamp, else the run record
# written with it, else the arm's legacy_checkpoint_timesteps; a declaration the record
# contradicts (`lr` says the two numbers are equal) refuses first. A mismatch loads only
# under cross_horizon_weights: allow, and never on a resume.
def transfer(allow: Bool, resume: Bool, +k: Why) -> V:
  match allow:
    case False{}:
      Refuse{k}
    case True{}:
      match resume:
        case True{}:
          Refuse{k}
        case False{}:
          Load{}

def named(+s: Rel, allow: Bool, resume: Bool) -> V:
  match s:
    case NoMark{}:
      transfer(allow, resume, KNoEvidence{})
    case AtBuild{}:
      Load{}
    case OffBuild{}:
      transfer(allow, resume, KOtherLadder{})

# The record names the ladder when there is one, else the declaration.
def pick(+r: Rel, +l: Rel) -> Rel:
  match r:
    case NoMark{}:
      l
    case AtBuild{}:
      AtBuild{}
    case OffBuild{}:
      OffBuild{}

def declared(+m: Rel) -> Bool:
  match m:
    case NoMark{}:
      False{}
    case AtBuild{}:
      True{}
    case OffBuild{}:
      True{}

def contested(a: Bool, +b: Bool, lr: Bool) -> Bool:
  match a:
    case False{}:
      False{}
    case True{}:
      match b:
        case False{}:
          False{}
        case True{}:
          flip(lr)

def unstamped(c: Bool, +src: Rel, allow: Bool, resume: Bool) -> V:
  match c:
    case True{}:
      Refuse{KLegacyRecord{}}
    case False{}:
      named(src, allow, resume)

def horizon(+f: Rel, +l: Rel, +r: Rel, lr: Bool, resume: Bool, allow: Bool) -> V:
  match f:
    case NoMark{}:
      unstamped(contested(declared(l), declared(r), lr), pick(r, l), allow, resume)
    case AtBuild{}:
      named(AtBuild{}, allow, resume)
    case OffBuild{}:
      named(OffBuild{}, allow, resume)

# _refuse_other_rule: every build stamps its rule, the column rule included, so no stamp
# refuses unless geometry_rule is declared; a declared rule is compared with the build's.
def rule(+m: Rel, +d: Dcl) -> V:
  match m:
    case NoMark{}:
      match d:
        case NoDecl{}:
          Refuse{KUnmarkedRule{}}
        case OtherDecl{}:
          Refuse{KUnmarkedRule{}}
        case DeclEq{}:
          Load{}
        case DeclNe{}:
          Refuse{KRule{}}
    case AtBuild{}:
      Load{}
    case OffBuild{}:
      Refuse{KRule{}}
