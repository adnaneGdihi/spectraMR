import Base
import ./model.bend as M

# Intent, stated independently of model.bend. The physics keys of the bounded reverse loops
# (reverse_decay_envelope, reverse_projection, reverse_dc_trust, reverse_support_radius,
# reverse_dc, reverse_observed_input, reverse_noise_order) do what the arm declares, or the
# build refuses. A value outside a key's vocabulary refuses (non-negotiable 3). A key set
# where the chosen reverse_sampling_mode or dc_method never reads it, or where it changes
# nothing, refuses rather than being silently ignored (non-negotiable 8, pitfall 15: never
# advertise an unread knob). A value a mode requires is never filled in by a default
# (Article 6). A loop that pins its measured lines never reads dc_method, so it admits only
# hard DC (non-negotiable 8). dc_method none is admitted only where the loop declares itself
# unconstrained, since every other loop needs a DC operator (non-negotiable 3).
# reverse_dc_trust: fitted_decay feeds the Wiener signal power of dc_method noise_adaptive
# from a line envelope, so it is admitted only with both (non-negotiables 3 and 8). Owned
# by a human.
#
# Scope: proved of `resolve_reverse_physics` (models/diffusion/reverse_physics.py) given
# its inputs classified: the reverse mode by loop family (HOOKED_REVERSE_MODES,
# UNCONSTRAINABLE_REVERSE_MODES, SUPPORT_ORDERED_REVERSE_MODE, HARD_PINNED_REVERSE_MODE in
# reverse_physics_constants.py), dc_method as hard / none / noise_adaptive / other, the
# envelope as off / line / radial (DECAY_ENVELOPE_SHAPES) / bad, every other key as
# default / engaged / bad. The differential test (test_bend_reverse_physics.py) draws the
# modes, DC methods and key values from those live tables and compares the refusal code.
# Not covered: the classification itself (which mode is in which family, which envelope
# fits lines), the integer range of reverse_support_radius beyond default/engaged/bad,
# reverse_clip_ratio (#2428), and anything the loops compute with the resolved keys.

def refuse(b: Bool, +r: M.Out, +rest: M.Out) -> M.Out:
  match b:
    case True{}:
      r
    case False{}:
      rest

def and2(a: Bool, +b: Bool) -> Bool:
  match a:
    case False{}:
      False{}
    case True{}:
      b

def or2(a: Bool, +b: Bool) -> Bool:
  match a:
    case True{}:
      True{}
    case False{}:
      b

def neg(a: Bool) -> Bool:
  match a:
    case True{}:
      False{}
    case False{}:
      True{}

# A key outside its vocabulary.
def bad_knob(k: M.Knob) -> Bool:
  match k:
    case M.Default{}:
      False{}
    case M.Engaged{}:
      False{}
    case M.Bad{}:
      True{}

# A key set away from its default (a bad value has refused before this is read).
def set_knob(k: M.Knob) -> Bool:
  match k:
    case M.Default{}:
      False{}
    case M.Engaged{}:
      True{}
    case M.Bad{}:
      True{}

def bad_env(e: M.Env) -> Bool:
  match e:
    case M.EnvOff{}:
      False{}
    case M.EnvLine{}:
      False{}
    case M.EnvRadial{}:
      False{}
    case M.EnvBad{}:
      True{}

def env_set(e: M.Env) -> Bool:
  match e:
    case M.EnvOff{}:
      False{}
    case M.EnvLine{}:
      True{}
    case M.EnvRadial{}:
      True{}
    case M.EnvBad{}:
      True{}

def line_env(e: M.Env) -> Bool:
  match e:
    case M.EnvOff{}:
      False{}
    case M.EnvLine{}:
      True{}
    case M.EnvRadial{}:
      False{}
    case M.EnvBad{}:
      False{}

def radial_env(e: M.Env) -> Bool:
  match e:
    case M.EnvOff{}:
      False{}
    case M.EnvLine{}:
      False{}
    case M.EnvRadial{}:
      True{}
    case M.EnvBad{}:
      False{}

def hard_dc(d: M.Dc) -> Bool:
  match d:
    case M.Hard{}:
      True{}
    case M.NoDc{}:
      False{}
    case M.NoiseAdaptive{}:
      False{}
    case M.OtherDc{}:
      False{}

def disabled_dc(d: M.Dc) -> Bool:
  match d:
    case M.Hard{}:
      False{}
    case M.NoDc{}:
      True{}
    case M.NoiseAdaptive{}:
      False{}
    case M.OtherDc{}:
      False{}

def noise_adaptive_dc(d: M.Dc) -> Bool:
  match d:
    case M.Hard{}:
      False{}
    case M.NoDc{}:
      False{}
    case M.NoiseAdaptive{}:
      True{}
    case M.OtherDc{}:
      False{}

# The loop that reads reverse_support_radius.
def reads_radius(m: M.Mode) -> Bool:
  match m:
    case M.Additive{}:
      False{}
    case M.Pinned{}:
      False{}
    case M.Unconstrainable{}:
      False{}
    case M.Support{}:
      True{}
    case M.Hooked{}:
      False{}

# The loops whose measured lines may be left unconstrained, so that read reverse_dc and
# reverse_observed_input.
def reads_unconstrained(m: M.Mode) -> Bool:
  match m:
    case M.Additive{}:
      False{}
    case M.Pinned{}:
      False{}
    case M.Unconstrainable{}:
      True{}
    case M.Support{}:
      False{}
    case M.Hooked{}:
      False{}

# The loops that call the per-call physics hooks (envelope, projection, trust, noise order).
def reads_hooks(m: M.Mode) -> Bool:
  match m:
    case M.Additive{}:
      False{}
    case M.Pinned{}:
      False{}
    case M.Unconstrainable{}:
      True{}
    case M.Support{}:
      True{}
    case M.Hooked{}:
      True{}

# The loop that pins its measured lines to the measurement and reads no dc_method.
def pins_measured(m: M.Mode) -> Bool:
  match m:
    case M.Additive{}:
      False{}
    case M.Pinned{}:
      True{}
    case M.Unconstrainable{}:
      False{}
    case M.Support{}:
      False{}
    case M.Hooked{}:
      False{}

# The radius a well-formed arm declares: required by the support-ordered loop, absent elsewhere.
def declared_radius(m: M.Mode) -> M.Knob:
  match m:
    case M.Additive{}:
      M.Default{}
    case M.Pinned{}:
      M.Default{}
    case M.Unconstrainable{}:
      M.Default{}
    case M.Support{}:
      M.Engaged{}
    case M.Hooked{}:
      M.Default{}

def admitted(o: M.Out) -> Bool:
  match o:
    case M.Ok{}:
      True{}
    case M.BadValue{}:
      False{}
    case M.RadiusUnread{}:
      False{}
    case M.RadiusMissing{}:
      False{}
    case M.RadiusBad{}:
      False{}
    case M.ObservedUnread{}:
      False{}
    case M.ObservedInert{}:
      False{}
    case M.DcNoneConstrained{}:
      False{}
    case M.UnconstrainedUnread{}:
      False{}
    case M.UnconstrainedTrust{}:
      False{}
    case M.HooksUnread{}:
      False{}
    case M.PinnedReadsNoDc{}:
      False{}
    case M.TrustNeedsNoiseAdaptive{}:
      False{}
    case M.TrustNeedsEnvelope{}:
      False{}
    case M.TrustNeedsLineEnvelope{}:
      False{}

def spec_radius(s: Bool, r: M.Knob, +rest: M.Out) -> M.Out:
  match s:
    case True{}:
      match r:
        case M.Default{}:
          M.RadiusMissing{}
        case M.Engaged{}:
          rest
        case M.Bad{}:
          M.RadiusBad{}
    case False{}:
      match r:
        case M.Default{}:
          rest
        case M.Engaged{}:
          M.RadiusUnread{}
        case M.Bad{}:
          M.RadiusUnread{}

def any_hook_set(+env: M.Env, +proj: M.Knob, +trust: M.Knob, +noise: M.Knob) -> Bool:
  or2(env_set(env), or2(set_knob(proj), or2(set_knob(trust), set_knob(noise))))

# The refusals that read the mode and dc_method, each named by the key it protects; the
# first that applies names the outcome.
def spec_checks(+m: M.Mode, +dc: M.Dc, +env: M.Env, +proj: M.Knob, +trust: M.Knob, +rdc: M.Knob, +obs: M.Knob, +noise: M.Knob) -> M.Out:
  refuse(and2(set_knob(obs), neg(reads_unconstrained(m))), M.ObservedUnread{}, refuse(and2(set_knob(obs), and2(hard_dc(dc), neg(set_knob(rdc)))), M.ObservedInert{}, refuse(and2(disabled_dc(dc), neg(set_knob(rdc))), M.DcNoneConstrained{}, refuse(and2(set_knob(rdc), neg(reads_unconstrained(m))), M.UnconstrainedUnread{}, refuse(and2(set_knob(rdc), set_knob(trust)), M.UnconstrainedTrust{}, refuse(and2(any_hook_set(env, proj, trust, noise), neg(reads_hooks(m))), M.HooksUnread{}, refuse(and2(pins_measured(m), neg(hard_dc(dc))), M.PinnedReadsNoDc{}, refuse(and2(set_knob(trust), neg(noise_adaptive_dc(dc))), M.TrustNeedsNoiseAdaptive{}, refuse(and2(set_knob(trust), neg(env_set(env))), M.TrustNeedsEnvelope{}, refuse(and2(set_knob(trust), radial_env(env)), M.TrustNeedsLineEnvelope{}, M.Ok{}))))))))))

# Values are checked before meaning; then the radius, then the mode/dc_method refusals.
def spec_resolve(+m: M.Mode, +dc: M.Dc, +env: M.Env, +proj: M.Knob, +trust: M.Knob, +rad: M.Knob, +rdc: M.Knob, +obs: M.Knob, +noise: M.Knob) -> M.Out:
  refuse(bad_env(env), M.BadValue{}, refuse(bad_knob(proj), M.BadValue{}, refuse(bad_knob(trust), M.BadValue{}, spec_radius(reads_radius(m), rad, refuse(bad_knob(rdc), M.BadValue{}, refuse(bad_knob(obs), M.BadValue{}, refuse(bad_knob(noise), M.BadValue{}, spec_checks(m, dc, env, proj, trust, rdc, obs, noise))))))))

# Refinement: the model refuses with the same code as the intent, on every input.
law model_is_spec:
  for +env: M.Env
  for +proj: M.Knob
  for +trust: M.Knob
  for +m: M.Mode
  for +rad: M.Knob
  for +rdc: M.Knob
  for +obs: M.Knob
  for +noise: M.Knob
  for +dc: M.Dc
  {M.resolve(m, dc, env, proj, trust, rad, rdc, obs, noise) == spec_resolve(m, dc, env, proj, trust, rad, rdc, obs, noise) : M.Out}

# Non-negotiable 3: an envelope outside its vocabulary refuses, whatever else is declared.
law bad_value_refuses:
  for proj: M.Knob
  for trust: M.Knob
  for m: M.Mode
  for rad: M.Knob
  for rdc: M.Knob
  for obs: M.Knob
  for noise: M.Knob
  for dc: M.Dc
  {M.resolve(m, dc, M.EnvBad{}, proj, trust, rad, rdc, obs, noise) == M.BadValue{} : M.Out}

# Non-negotiable 8: a hook key (here the envelope) is admitted exactly under a loop that calls the hooks.
law hooks_need_a_hooked_mode:
  for +m: M.Mode
  {admitted(M.resolve(m, M.Hard{}, M.EnvLine{}, M.Default{}, M.Default{}, declared_radius(m), M.Default{}, M.Default{}, M.Default{})) == reads_hooks(m) : Bool}

# Non-negotiable 8: reverse_support_radius is admitted exactly under the loop that reads it.
law radius_only_under_support:
  for +m: M.Mode
  {admitted(M.resolve(m, M.Hard{}, M.EnvOff{}, M.Default{}, M.Default{}, M.Engaged{}, M.Default{}, M.Default{}, M.Default{})) == reads_radius(m) : Bool}

# Article 6: the support-ordered loop never runs on a defaulted radius; it refuses as missing.
law support_needs_radius:
  for rdc: M.Knob
  for obs: M.Knob
  for noise: M.Knob
  for dc: M.Dc
  {M.resolve(M.Support{}, dc, M.EnvOff{}, M.Default{}, M.Default{}, M.Default{}, rdc, obs, noise) == M.RadiusMissing{} : M.Out}

# Non-negotiable 8: reverse_dc unconstrained is admitted exactly under a loop that reads it.
law unconstrained_only_where_read:
  for +m: M.Mode
  {admitted(M.resolve(m, M.Hard{}, M.EnvOff{}, M.Default{}, M.Default{}, declared_radius(m), M.Engaged{}, M.Default{}, M.Default{})) == reads_unconstrained(m) : Bool}

# Non-negotiable 8: reverse_observed_input is admitted exactly under a loop that reads it.
law observed_only_where_read:
  for +m: M.Mode
  {admitted(M.resolve(m, M.OtherDc{}, M.EnvOff{}, M.Default{}, M.Default{}, declared_radius(m), M.Default{}, M.Engaged{}, M.Default{})) == reads_unconstrained(m) : Bool}

# Non-negotiable 8: under per-step hard DC the observed bins are already the measurement, so
# reverse_observed_input changes nothing and refuses. (proj is not read; it is bound only
# because the proof's signature names it.)
law observed_inert_under_hard_dc:
  for proj: M.Knob
  {M.resolve(M.Unconstrainable{}, M.Hard{}, M.EnvOff{}, M.Default{}, M.Default{}, M.Default{}, M.Default{}, M.Engaged{}, M.Default{}) == M.ObservedInert{} : M.Out}

# Non-negotiable 3: dc_method none is admitted exactly when the loop reads, and the arm
# declares, reverse_dc unconstrained.
law dc_none_only_unconstrained:
  for +m: M.Mode
  for +rdc: M.Knob
  {admitted(M.resolve(m, M.NoDc{}, M.EnvOff{}, M.Default{}, M.Default{}, declared_radius(m), rdc, M.Default{}, M.Default{})) == and2(reads_unconstrained(m), and2(set_knob(rdc), neg(bad_knob(rdc)))) : Bool}

# Non-negotiable 8: the pinning loop reads no dc_method, so it admits only hard DC.
law pinned_mode_needs_hard_dc:
  for +dc: M.Dc
  {admitted(M.resolve(M.Pinned{}, dc, M.EnvOff{}, M.Default{}, M.Default{}, M.Default{}, M.Default{}, M.Default{}, M.Default{})) == hard_dc(dc) : Bool}

# Non-negotiables 3 and 8: fitted_decay trust is admitted exactly with noise_adaptive DC and a line envelope.
law fitted_trust_needs_noise_adaptive_line_envelope:
  for +env: M.Env
  for +dc: M.Dc
  {admitted(M.resolve(M.Hooked{}, dc, env, M.Default{}, M.Engaged{}, M.Default{}, M.Default{}, M.Default{}, M.Default{})) == and2(noise_adaptive_dc(dc), line_env(env)) : Bool}
