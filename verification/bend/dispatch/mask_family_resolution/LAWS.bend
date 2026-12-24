import Base
import ./model.bend as M

# Intent. A sampling name an arm declares builds one family, the same one on every path
# that reads it, and a name no path knows is refused (non-negotiable 3; Article 6). The
# accelerator path builds the registry class of the canonical name, or of an alias's one
# target; the static, timestep-free path renders the name's own MaskType or its canonical
# family's static twin; and a name both paths admit must render as the static twin of
# the family the accelerator path built, or it names two families (issue #954). Nothing
# falls back to a default family. Owned by a human.
#
# Scope: proved of KSpaceMaskGenerator._get_accelerator (SamplingPatternRegistry.resolve
# then create_kspace_accelerator) and KSpaceMaskGenerator.generate_mask's pattern
# translation (training/utils/kspace_masks.py), over ids for names, classes and masks.
# The differential supplies, per name, the class the public factory builds for it and
# for its alias target, SamplingPatternRegistry.ALIASES, MaskType membership and
# ACCELERATOR_TO_MASK_TYPE, all read from live code, for every name list_accepted()
# returns, every MaskType value and unknown names. Name to canonical name is
# dispatch/name_resolution's (the strip-and-lower fold included); one class per name
# (golden_angle/radial, equispaced/uniform_cartesian) is the one-name checker's and its
# ratchet's, and nothing here blesses those pairs. Not covered: whether each
# ACCELERATOR_TO_MASK_TYPE entry is the right static pattern for its family (it is a
# fact here; linear renders as uniform_cartesian because the table says so),
# undersampling.sampling_pattern (tio_physics LOADER_SAMPLING_PATTERNS), the rep-mask
# cartesian_1d, kt_sampling, a direct create_kspace_accelerator call with an alias
# (it refuses: the factory takes canonical keys only), and the schema, which does not
# validate acceleration_type (#967).

def spec_or(a: +Maybe<U32>, +b: +Maybe<U32>) -> +Maybe<U32>:
  match a:
    case Some{+x}:
      Some{x}
    case None{}:
      b

def spec_gate(g: +Maybe<U32>, +v: +Maybe<U32>) -> +Maybe<U32>:
  match g:
    case None{}:
      None{}
    case Some{+k}:
      v

def spec_route(g: +Maybe<U32>, +x: +Maybe<U32>, +y: +Maybe<U32>) -> +Maybe<U32>:
  match g:
    case Some{+k}:
      x
    case None{}:
      y

def spec_twin(b: Bool, +x: U32, +m: +Maybe<U32>) -> +Maybe<U32>:
  match b:
    case True{}:
      Some{x}
    case False{}:
      m

def spec_target(al: +Maybe<U32>, nt: Bool, +at: +Maybe<U32>) -> +Maybe<U32>:
  match al:
    case None{}:
      None{}
    case Some{+t}:
      spec_twin(nt, t, at)

# The class the accelerator path builds: the name's own registry entry, else its alias
# target's, else nothing.
def spec_accel(+rn: +Maybe<U32>, +al: +Maybe<U32>, +rt: +Maybe<U32>) -> +Maybe<U32>:
  spec_or(rn, spec_gate(al, rt))

# The mask the static path renders: the name's own MaskType, else the static twin of
# its canonical name; a registry key never consults the alias table.
def spec_static(+n: U32, nn: Bool, +rn: +Maybe<U32>, +al: +Maybe<U32>, +an: +Maybe<U32>, +at: +Maybe<U32>) -> +Maybe<U32>:
  match nn:
    case True{}:
      Some{n}
    case False{}:
      spec_route(rn, an, spec_gate(al, at))

# The static twin of the canonical name the accelerator path chose.
def spec_render(+n: U32, nn: Bool, +rn: +Maybe<U32>, +al: +Maybe<U32>, nt: Bool, +an: +Maybe<U32>, +at: +Maybe<U32>) -> +Maybe<U32>:
  spec_route(rn, spec_twin(nn, n, an), spec_target(al, nt, at))

def spec_same(r: +Maybe<U32>, +m: U32) -> Bool:
  match r:
    case None{}:
      False{}
    case Some{+x}:
      U32.is_eq(x, m)

def spec_judge(b: Bool, +c: U32, +m: U32) -> M.Out:
  match b:
    case True{}:
      M.Both{c, m}
    case False{}:
      M.Split{c, m}

def spec_combine(a: +Maybe<U32>, s: +Maybe<U32>, +r: +Maybe<U32>) -> M.Out:
  match a s:
    case None{} None{}:
      M.Refused{}
    case None{} Some{+m}:
      M.StaticOnly{m}
    case Some{+c} None{}:
      M.AccelOnly{c}
    case Some{+c} Some{+m}:
      spec_judge(spec_same(r, m), c, m)

def spec_family(+n: U32, +nn: Bool, +nt: Bool, +rn: +Maybe<U32>, +al: +Maybe<U32>, +rt: +Maybe<U32>, +an: +Maybe<U32>, +at: +Maybe<U32>) -> M.Out:
  spec_combine(spec_accel(rn, al, rt), spec_static(n, nn, rn, al, an, at), spec_render(n, nn, rn, al, nt, an, at))

# The model decides exactly what the intent says, for every name and every table.
law model_is_spec:
  for +n: U32
  for +nn: Bool
  for +nt: Bool
  for +rn: +Maybe<U32>
  for +al: +Maybe<U32>
  for +rt: +Maybe<U32>
  for +an: +Maybe<U32>
  for +at: +Maybe<U32>
  {M.family(n, nn, nt, rn, al, rt, an, at) == spec_family(n, nn, nt, rn, al, rt, an, at) : M.Out}

# A registry key builds its own class, whatever the alias table says.
law registered_name_builds_its_class:
  for +c: U32
  for +al: +Maybe<U32>
  for +rt: +Maybe<U32>
  {M.accel(Some{c}, al, rt) == Some{c} : +Maybe<U32>}

# An alias builds the class of its one target, or nothing when the target is unbuilt.
law alias_builds_its_targets_class:
  for +t: U32
  for +rt: +Maybe<U32>
  {M.accel(None{}, Some{t}, rt) == rt : +Maybe<U32>}

# A name that is neither a key nor an alias builds nothing: no default family.
law unknown_name_builds_nothing:
  for +rt: +Maybe<U32>
  {M.accel(None{}, None{}, rt) == None{} : +Maybe<U32>}

# A MaskType value renders as itself on the static path.
law mask_name_renders_itself:
  for +n: U32
  for +rn: +Maybe<U32>
  for +al: +Maybe<U32>
  for +an: +Maybe<U32>
  for +at: +Maybe<U32>
  {M.static(n, True{}, rn, al, an, at) == Some{n} : +Maybe<U32>}

# A registry key that is no MaskType renders as its own static twin, or is refused.
law registered_name_renders_its_twin:
  for +n: U32
  for +c: U32
  for +al: +Maybe<U32>
  for +an: +Maybe<U32>
  for +at: +Maybe<U32>
  {M.static(n, False{}, Some{c}, al, an, at) == an : +Maybe<U32>}

# An alias that is no MaskType renders as its target's static twin, or is refused.
law alias_renders_its_targets_twin:
  for +n: U32
  for +t: U32
  for +an: +Maybe<U32>
  for +at: +Maybe<U32>
  {M.static(n, False{}, None{}, Some{t}, an, at) == at : +Maybe<U32>}

# A name the static path does not know is refused, never rendered as uniform sampling.
law unknown_name_renders_nothing:
  for +n: U32
  for +an: +Maybe<U32>
  for +at: +Maybe<U32>
  {M.static(n, False{}, None{}, None{}, an, at) == None{} : +Maybe<U32>}

# A registry key is judged against its own static path.
law canonical_twin_is_its_own_render:
  for +n: U32
  for nn: Bool
  for +c: U32
  for +al: +Maybe<U32>
  for nt: Bool
  for +an: +Maybe<U32>
  for +at: +Maybe<U32>
  {M.render(n, nn, Some{c}, al, nt, an, at) == spec_twin(nn, n, an) : +Maybe<U32>}

# An alias is judged against its target's static path, not its own spelling.
law alias_twin_is_its_targets_render:
  for +n: U32
  for nn: Bool
  for +t: U32
  for nt: Bool
  for +an: +Maybe<U32>
  for +at: +Maybe<U32>
  {M.render(n, nn, None{}, Some{t}, nt, an, at) == spec_twin(nt, t, at) : +Maybe<U32>}

# Refused on both paths is a refusal.
law refused_on_both_paths:
  for +r: +Maybe<U32>
  {M.both(None{}, None{}, r) == M.Refused{} : M.Out}

# Built by the accelerator path only: an accelerator-only family.
law accelerator_only:
  for +c: U32
  for +r: +Maybe<U32>
  {M.both(Some{c}, None{}, r) == M.AccelOnly{c} : M.Out}

# Rendered by the static path only: a static-only pattern.
law static_only:
  for +m: U32
  for +r: +Maybe<U32>
  {M.both(None{}, Some{m}, r) == M.StaticOnly{m} : M.Out}

# Both paths admit the name and it renders as its family's twin: one family.
law one_name_one_family:
  for +c: U32
  for +m: U32
  for +r: +Maybe<U32>
  for h: {spec_same(r, m) == True{} : Bool}
  {M.both(Some{c}, Some{m}, r) == M.Both{c, m} : M.Out}

# Both paths admit the name but it renders as another family's mask: reported, never
# read as one family.
law two_families_are_split:
  for +c: U32
  for +m: U32
  for +r: +Maybe<U32>
  for h: {spec_same(r, m) == False{} : Bool}
  {M.both(Some{c}, Some{m}, r) == M.Split{c, m} : M.Out}
