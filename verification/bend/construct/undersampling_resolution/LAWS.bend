import Base
import ./model.bend as M

# Intent: a sampling fact is stated once, and the mask the run builds is the one the arm
# declares. When the acceleration block and model_kwargs both declare a sampling fact,
# they must agree or the build refuses; one declaring surface is built as declared; a
# default fires only when no surface declares the fact, the block's own value before the
# literal (non-negotiables 3 and 17; the owner's precedent that density_power
# (b9d8e8bb22) and phase_encode_axis (6275da923b, #2160) refuse a second, disagreeing
# declaration instead of letting one surface win, extended to every sampling key on
# 2026-11-20 in a9c41577f3). Owned by a human.
#
# Scope: proved of resolve_sampling_field (models/diffusion/kspace_process.py), the rule
# resolve_undersampling_kwargs applies to every SAMPLING_FIELDS entry and to the
# phase-encode axis. The differential test reads the surfaces through production
# (SamplingSurfaces.read: model_fields_set on a schema object, key presence on a
# mapping) and binds the model to resolve_undersampling_kwargs end to end for the
# discrete facts mask_type (acceleration_type), schedule_type, mask_direction,
# enforce_nested and phase_encode_axis, on a finite space per fact and on live arms.
# NOT covered: the float-valued facts (max/base_acceleration, center_fraction,
# min_center_fraction, nested_tolerance) and seed, whose values the test does not
# enumerate; the density_power default, which today has two owners (the resolver's
# literal 1.6 for the k-space paths, the schema's 2.0 read by
# ScoreFieldTomographyStrategy), an open owner decision this law set does not pick;
# schedule_kwargs and schedule_power; how "declared" is read (SamplingSurfaces.read);
# the accelerator's own default for an omitted mask_direction (physics/line_axis owns
# it); and whether a sampling name is registered (dispatch/name_resolution owns it).

def spec_literal(l: +Maybe<U32>) -> M.Out:
  match l:
    case None{}:
      M.Omitted{}
    case Some{+d}:
      M.Built{d}

# With nothing declared: the block's own value, else the literal, else the key is omitted.
def spec_default(s: +Maybe<U32>, +l: +Maybe<U32>) -> M.Out:
  match s:
    case None{}:
      spec_literal(l)
    case Some{+d}:
      M.Built{d}

def spec_agree(b: Bool, +x: U32) -> M.Out:
  match b:
    case True{}:
      M.Built{x}
    case False{}:
      M.Refused{}

# The whole policy: two declarations agree or refuse, one is built, none takes the default.
def spec_field(a: +Maybe<U32>, o: +Maybe<U32>, +s: +Maybe<U32>, +l: +Maybe<U32>) -> M.Out:
  match a:
    case None{}:
      match o:
        case None{}:
          spec_default(s, l)
        case Some{+y}:
          M.Built{y}
    case Some{+x}:
      match o:
        case None{}:
          M.Built{x}
        case Some{+y}:
          spec_agree(U32.is_eq(x, y), x)

# The model is the policy, on every input.
law model_is_spec:
  for +a: +Maybe<U32>
  for +o: +Maybe<U32>
  for +s: +Maybe<U32>
  for +l: +Maybe<U32>
  {M.resolve_field(a, o, s, l) == spec_field(a, o, s, l) : M.Out}

# One declaring surface, either one, is built as declared: neither the block's own value
# nor the literal replaces it.
law one_surface_wins:
  for +x: U32
  for +s: +Maybe<U32>
  for +l: +Maybe<U32>
  {[M.resolve_field(Some{x}, None{}, s, l), M.resolve_field(None{}, Some{x}, s, l)] == [M.Built{x}, M.Built{x}] : List<M.Out>}

# Two surfaces that declare the same value build it.
law agreeing_surfaces_build:
  for +x: U32
  for +y: U32
  for +s: +Maybe<U32>
  for +l: +Maybe<U32>
  for h: {U32.is_eq(x, y) == True{} : Bool}
  {M.resolve_field(Some{x}, Some{y}, s, l) == M.Built{x} : M.Out}

# Two surfaces that declare different values refuse: neither wins.
law disagreeing_surfaces_refuse:
  for +x: U32
  for +y: U32
  for +s: +Maybe<U32>
  for +l: +Maybe<U32>
  for h: {U32.is_eq(x, y) == False{} : Bool}
  {M.resolve_field(Some{x}, Some{y}, s, l) == M.Refused{} : M.Out}

# A default fires only when no surface declares the fact: the block's own value first,
# then the literal, and an absent literal omits the key.
law default_only_when_undeclared:
  for +s: +Maybe<U32>
  for +l: +Maybe<U32>
  {M.resolve_field(None{}, None{}, s, l) == spec_default(s, l) : M.Out}
