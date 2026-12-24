import Base

# models/diffusion/reverse_physics.resolve_reverse_physics as a decision. Python supplies
# each input classified: the reverse mode by its loop family, dc_method as hard / none /
# noise_adaptive / any other, and each reverse_* knob as Default (absent or its default
# value), Engaged (any other valid value) or Bad; the envelope also says line or radial.
# The outcome names the check that refuses, in the order Python runs them, or Ok.

type Mode is Data:
  Additive{}
  Pinned{}
  Unconstrainable{}
  Support{}
  Hooked{}

type Dc is Data:
  Hard{}
  NoDc{}
  NoiseAdaptive{}
  OtherDc{}

type Env is Data:
  EnvOff{}
  EnvLine{}
  EnvRadial{}
  EnvBad{}

type Knob is Data:
  Default{}
  Engaged{}
  Bad{}

type Out is Data:
  Ok{}
  BadValue{}
  RadiusUnread{}
  RadiusMissing{}
  RadiusBad{}
  ObservedUnread{}
  ObservedInert{}
  DcNoneConstrained{}
  UnconstrainedUnread{}
  UnconstrainedTrust{}
  HooksUnread{}
  PinnedReadsNoDc{}
  TrustNeedsNoiseAdaptive{}
  TrustNeedsEnvelope{}
  TrustNeedsLineEnvelope{}

def stop(b: Bool, +r: Out, +rest: Out) -> Out:
  match b:
    case True{}:
      r
    case False{}:
      rest

def both(a: Bool, +b: Bool) -> Bool:
  match a:
    case False{}:
      False{}
    case True{}:
      b

def either(a: Bool, +b: Bool) -> Bool:
  match a:
    case True{}:
      True{}
    case False{}:
      b

def flip(a: Bool) -> Bool:
  match a:
    case True{}:
      False{}
    case False{}:
      True{}

def bad(k: Knob) -> Bool:
  match k:
    case Default{}:
      False{}
    case Engaged{}:
      False{}
    case Bad{}:
      True{}

# Away from the default; a Bad value never reaches a check that reads this.
def moved(k: Knob) -> Bool:
  match k:
    case Default{}:
      False{}
    case Engaged{}:
      True{}
    case Bad{}:
      True{}

def env_bad(e: Env) -> Bool:
  match e:
    case EnvOff{}:
      False{}
    case EnvLine{}:
      False{}
    case EnvRadial{}:
      False{}
    case EnvBad{}:
      True{}

def env_on(e: Env) -> Bool:
  match e:
    case EnvOff{}:
      False{}
    case EnvLine{}:
      True{}
    case EnvRadial{}:
      True{}
    case EnvBad{}:
      True{}

def env_radial(e: Env) -> Bool:
  match e:
    case EnvOff{}:
      False{}
    case EnvLine{}:
      False{}
    case EnvRadial{}:
      True{}
    case EnvBad{}:
      False{}

def dc_is(d: Dc, +hard: Bool, +none: Bool, +na: Bool, +other: Bool) -> Bool:
  match d:
    case Hard{}:
      hard
    case NoDc{}:
      none
    case NoiseAdaptive{}:
      na
    case OtherDc{}:
      other

def mode_is(m: Mode, +add: Bool, +pin: Bool, +unc: Bool, +sup: Bool, +hook: Bool) -> Bool:
  match m:
    case Additive{}:
      add
    case Pinned{}:
      pin
    case Unconstrainable{}:
      unc
    case Support{}:
      sup
    case Hooked{}:
      hook

def is_hard(d: Dc) -> Bool:
  dc_is(d, True{}, False{}, False{}, False{})

def no_dc(d: Dc) -> Bool:
  dc_is(d, False{}, True{}, False{}, False{})

def noise_adaptive(d: Dc) -> Bool:
  dc_is(d, False{}, False{}, True{}, False{})

# SUPPORT_ORDERED_REVERSE_MODE.
def support(m: Mode) -> Bool:
  mode_is(m, False{}, False{}, False{}, True{}, False{})

# UNCONSTRAINABLE_REVERSE_MODES.
def unconstrainable(m: Mode) -> Bool:
  mode_is(m, False{}, False{}, True{}, False{}, False{})

# HOOKED_REVERSE_MODES.
def hooked(m: Mode) -> Bool:
  mode_is(m, False{}, False{}, True{}, True{}, True{})

# HARD_PINNED_REVERSE_MODE.
def pinned(m: Mode) -> Bool:
  mode_is(m, False{}, True{}, False{}, False{}, False{})

def radius_for(s: Bool, r: Knob, +rest: Out) -> Out:
  match s:
    case True{}:
      match r:
        case Default{}:
          RadiusMissing{}
        case Engaged{}:
          rest
        case Bad{}:
          RadiusBad{}
    case False{}:
      match r:
        case Default{}:
          rest
        case Engaged{}:
          RadiusUnread{}
        case Bad{}:
          RadiusUnread{}

def engaged(+env: Env, +proj: Knob, +trust: Knob, +noise: Knob) -> Bool:
  either(env_on(env), either(moved(proj), either(moved(trust), moved(noise))))

def semantics(+m: Mode, +dc: Dc, +env: Env, +proj: Knob, +trust: Knob, +rdc: Knob, +obs: Knob, +noise: Knob) -> Out:
  stop(both(moved(obs), flip(unconstrainable(m))), ObservedUnread{}, stop(both(moved(obs), both(is_hard(dc), flip(moved(rdc)))), ObservedInert{}, stop(both(no_dc(dc), flip(moved(rdc))), DcNoneConstrained{}, stop(both(moved(rdc), flip(unconstrainable(m))), UnconstrainedUnread{}, stop(both(moved(rdc), moved(trust)), UnconstrainedTrust{}, stop(both(engaged(env, proj, trust, noise), flip(hooked(m))), HooksUnread{}, stop(both(pinned(m), flip(is_hard(dc))), PinnedReadsNoDc{}, stop(both(moved(trust), flip(noise_adaptive(dc))), TrustNeedsNoiseAdaptive{}, stop(both(moved(trust), flip(env_on(env))), TrustNeedsEnvelope{}, stop(both(moved(trust), env_radial(env)), TrustNeedsLineEnvelope{}, Ok{}))))))))))

# Argument order: mode, dc_method, envelope, projection, trust, radius, reverse_dc, observed, noise.
def resolve(+m: Mode, +dc: Dc, +env: Env, +proj: Knob, +trust: Knob, +rad: Knob, +rdc: Knob, +obs: Knob, +noise: Knob) -> Out:
  stop(env_bad(env), BadValue{}, stop(bad(proj), BadValue{}, stop(bad(trust), BadValue{}, radius_for(support(m), rad, stop(bad(rdc), BadValue{}, stop(bad(obs), BadValue{}, stop(bad(noise), BadValue{}, semantics(m, dc, env, proj, trust, rdc, obs, noise))))))))
