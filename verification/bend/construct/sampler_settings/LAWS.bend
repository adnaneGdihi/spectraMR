import Base
import ./model.bend as M

# Intent. The sampler a cold-diffusion run samples with is built from the settings its
# generator was built with: every build-validated setting reaches the cold_mri sampler
# under its own kwarg name with its own value. None is dropped, none is forwarded under
# another setting's name, and none is replaced by a default when the generator holds a
# value (Article 6; non-negotiables 3 and 8). A generator that never learned whether its
# k-space is log-scaled cannot build the sampler (issue #1281). The noise sigma reaches the
# sampler only when the DC noise source supplies one, and only cold_mri applies it, so
# every other sampler refuses it. A generator that holds no value for one of the
# ten settings read directly was not fully constructed, and the build
# refuses rather than taking the sampler's default (owner decision 2026-11-26; Article 6).
# dc_method and dc_weight are read for every sampler, the other eight only for cold_mri.
# Owned by a human.
#
# Scope: proved of `_sampler_kwargs`
# (models/generators/kspace_cold_diffusion/sampler_kwargs.py), taking what
# `_dc_noise_kwargs` provides as an input. The differential runs the production
# `_sampler_kwargs` and `_dc_noise_kwargs` bound to a stub over every registered sampler
# name and a domain where each setting takes its default, another value and, for the
# ten settings read directly, no attribute (production raises AttributeError
# naming the attribute); the class of the absent settings (shared or cold_mri-only) is read
# off that run, and the test pins it; it
# reads each kwarg back by value, and binds the parameter lists of ColdMRISampler and
# PhysicsInformedColdDiffusion to the kwargs the model claims. A value is classified only
# as the sampler's own default or as another value. NOT covered: clip_reference (its
# hand-on and default belong to construct/clip_reference_default); the validation of each
# value at build (init_stages/reverse_config.py); the `model` kwarg's other value (it is
# always the generator); `_reverse_physics` absent (an AttributeError today); and what the
# sampler does with the kwargs.

# The kwarg a key names, given the generator's settings, the sampler's kspace_log_scaled
# and the noise sigma the DC layer supplies.
def spec_get(k: M.Key, +g: M.Gen, ls: M.Sent, nz: M.Sent) -> M.Sent:
  match k:
    case M.KModel{}:
      match g:
        case M.Gen{+m, +nt, +ma, +cf, +dm, +dw, +st, +mo, +cr, +ss, +sd, +sr, +ra, +fz, +ic, +de, +pr, +tr, +sp, +rd, +oi, +no}:
          M.Sent{m}
    case M.KNumTimesteps{}:
      match g:
        case M.Gen{+m, +nt, +ma, +cf, +dm, +dw, +st, +mo, +cr, +ss, +sd, +sr, +ra, +fz, +ic, +de, +pr, +tr, +sp, +rd, +oi, +no}:
          M.Sent{nt}
    case M.KMaxAcceleration{}:
      match g:
        case M.Gen{+m, +nt, +ma, +cf, +dm, +dw, +st, +mo, +cr, +ss, +sd, +sr, +ra, +fz, +ic, +de, +pr, +tr, +sp, +rd, +oi, +no}:
          M.Sent{ma}
    case M.KCenterFraction{}:
      match g:
        case M.Gen{+m, +nt, +ma, +cf, +dm, +dw, +st, +mo, +cr, +ss, +sd, +sr, +ra, +fz, +ic, +de, +pr, +tr, +sp, +rd, +oi, +no}:
          M.Sent{cf}
    case M.KDcMethod{}:
      match g:
        case M.Gen{+m, +nt, +ma, +cf, +dm, +dw, +st, +mo, +cr, +ss, +sd, +sr, +ra, +fz, +ic, +de, +pr, +tr, +sp, +rd, +oi, +no}:
          M.Sent{dm}
    case M.KDcWeight{}:
      match g:
        case M.Gen{+m, +nt, +ma, +cf, +dm, +dw, +st, +mo, +cr, +ss, +sd, +sr, +ra, +fz, +ic, +de, +pr, +tr, +sp, +rd, +oi, +no}:
          M.Sent{dw}
    case M.KSamplingSteps{}:
      match g:
        case M.Gen{+m, +nt, +ma, +cf, +dm, +dw, +st, +mo, +cr, +ss, +sd, +sr, +ra, +fz, +ic, +de, +pr, +tr, +sp, +rd, +oi, +no}:
          M.Sent{st}
    case M.KReverseMode{}:
      match g:
        case M.Gen{+m, +nt, +ma, +cf, +dm, +dw, +st, +mo, +cr, +ss, +sd, +sr, +ra, +fz, +ic, +de, +pr, +tr, +sp, +rd, +oi, +no}:
          M.Sent{mo}
    case M.KReverseClipRatio{}:
      match g:
        case M.Gen{+m, +nt, +ma, +cf, +dm, +dw, +st, +mo, +cr, +ss, +sd, +sr, +ra, +fz, +ic, +de, +pr, +tr, +sp, +rd, +oi, +no}:
          M.Sent{cr}
    case M.KSamplerSigma{}:
      match g:
        case M.Gen{+m, +nt, +ma, +cf, +dm, +dw, +st, +mo, +cr, +ss, +sd, +sr, +ra, +fz, +ic, +de, +pr, +tr, +sp, +rd, +oi, +no}:
          M.Sent{ss}
    case M.KSamplerSeed{}:
      match g:
        case M.Gen{+m, +nt, +ma, +cf, +dm, +dw, +st, +mo, +cr, +ss, +sd, +sr, +ra, +fz, +ic, +de, +pr, +tr, +sp, +rd, +oi, +no}:
          M.Sent{sd}
    case M.KSelectionRule{}:
      match g:
        case M.Gen{+m, +nt, +ma, +cf, +dm, +dw, +st, +mo, +cr, +ss, +sd, +sr, +ra, +fz, +ic, +de, +pr, +tr, +sp, +rd, +oi, +no}:
          M.Sent{sr}
    case M.KRefineAlpha{}:
      match g:
        case M.Gen{+m, +nt, +ma, +cf, +dm, +dw, +st, +mo, +cr, +ss, +sd, +sr, +ra, +fz, +ic, +de, +pr, +tr, +sp, +rd, +oi, +no}:
          M.Sent{ra}
    case M.KFreezeFromAcceleration{}:
      match g:
        case M.Gen{+m, +nt, +ma, +cf, +dm, +dw, +st, +mo, +cr, +ss, +sd, +sr, +ra, +fz, +ic, +de, +pr, +tr, +sp, +rd, +oi, +no}:
          M.Sent{fz}
    case M.KIntegrityCheck{}:
      match g:
        case M.Gen{+m, +nt, +ma, +cf, +dm, +dw, +st, +mo, +cr, +ss, +sd, +sr, +ra, +fz, +ic, +de, +pr, +tr, +sp, +rd, +oi, +no}:
          M.Sent{ic}
    case M.KDecayEnvelope{}:
      match g:
        case M.Gen{+m, +nt, +ma, +cf, +dm, +dw, +st, +mo, +cr, +ss, +sd, +sr, +ra, +fz, +ic, +de, +pr, +tr, +sp, +rd, +oi, +no}:
          M.Sent{de}
    case M.KProjection{}:
      match g:
        case M.Gen{+m, +nt, +ma, +cf, +dm, +dw, +st, +mo, +cr, +ss, +sd, +sr, +ra, +fz, +ic, +de, +pr, +tr, +sp, +rd, +oi, +no}:
          M.Sent{pr}
    case M.KDcTrust{}:
      match g:
        case M.Gen{+m, +nt, +ma, +cf, +dm, +dw, +st, +mo, +cr, +ss, +sd, +sr, +ra, +fz, +ic, +de, +pr, +tr, +sp, +rd, +oi, +no}:
          M.Sent{tr}
    case M.KSupportRadius{}:
      match g:
        case M.Gen{+m, +nt, +ma, +cf, +dm, +dw, +st, +mo, +cr, +ss, +sd, +sr, +ra, +fz, +ic, +de, +pr, +tr, +sp, +rd, +oi, +no}:
          M.Sent{sp}
    case M.KReverseDc{}:
      match g:
        case M.Gen{+m, +nt, +ma, +cf, +dm, +dw, +st, +mo, +cr, +ss, +sd, +sr, +ra, +fz, +ic, +de, +pr, +tr, +sp, +rd, +oi, +no}:
          M.Sent{rd}
    case M.KObservedInput{}:
      match g:
        case M.Gen{+m, +nt, +ma, +cf, +dm, +dw, +st, +mo, +cr, +ss, +sd, +sr, +ra, +fz, +ic, +de, +pr, +tr, +sp, +rd, +oi, +no}:
          M.Sent{oi}
    case M.KNoiseOrder{}:
      match g:
        case M.Gen{+m, +nt, +ma, +cf, +dm, +dw, +st, +mo, +cr, +ss, +sd, +sr, +ra, +fz, +ic, +de, +pr, +tr, +sp, +rd, +oi, +no}:
          M.Sent{no}
    case M.KKspaceLogScaled{}:
      ls
    case M.KMeasurementNoiseSigma{}:
      nz

# What another sampler is handed: the shared kwargs and nothing cold_mri-only.
def spec_other(k: M.Key, +g: M.Gen) -> M.Sent:
  match k:
    case M.KModel{}:
      spec_get(M.KModel{}, g, M.NotSent{}, M.NotSent{})
    case M.KNumTimesteps{}:
      spec_get(M.KNumTimesteps{}, g, M.NotSent{}, M.NotSent{})
    case M.KMaxAcceleration{}:
      spec_get(M.KMaxAcceleration{}, g, M.NotSent{}, M.NotSent{})
    case M.KCenterFraction{}:
      spec_get(M.KCenterFraction{}, g, M.NotSent{}, M.NotSent{})
    case M.KDcMethod{}:
      spec_get(M.KDcMethod{}, g, M.NotSent{}, M.NotSent{})
    case M.KDcWeight{}:
      spec_get(M.KDcWeight{}, g, M.NotSent{}, M.NotSent{})
    case M.KSamplingSteps{}:
      spec_get(M.KSamplingSteps{}, g, M.NotSent{}, M.NotSent{})
    case M.KReverseMode{}:
      M.NotSent{}
    case M.KReverseClipRatio{}:
      M.NotSent{}
    case M.KSamplerSigma{}:
      M.NotSent{}
    case M.KSamplerSeed{}:
      M.NotSent{}
    case M.KSelectionRule{}:
      M.NotSent{}
    case M.KRefineAlpha{}:
      M.NotSent{}
    case M.KFreezeFromAcceleration{}:
      M.NotSent{}
    case M.KIntegrityCheck{}:
      M.NotSent{}
    case M.KDecayEnvelope{}:
      M.NotSent{}
    case M.KProjection{}:
      M.NotSent{}
    case M.KDcTrust{}:
      M.NotSent{}
    case M.KSupportRadius{}:
      M.NotSent{}
    case M.KReverseDc{}:
      M.NotSent{}
    case M.KObservedInput{}:
      M.NotSent{}
    case M.KNoiseOrder{}:
      M.NotSent{}
    case M.KKspaceLogScaled{}:
      M.NotSent{}
    case M.KMeasurementNoiseSigma{}:
      M.NotSent{}

def spec_cold_kw(+g: M.Gen, ls: M.Sent, nz: M.Sent) -> M.Kw:
  match g:
    case M.Gen{+m, +nt, +ma, +cf, +dm, +dw, +st, +mo, +cr, +ss, +sd, +sr, +ra, +fz, +ic, +de, +pr, +tr, +sp, +rd, +oi, +no}:
      M.Kw{M.Sent{m}, M.Sent{nt}, M.Sent{ma}, M.Sent{cf}, M.Sent{dm}, M.Sent{dw}, M.Sent{st}, M.Sent{mo}, M.Sent{cr}, M.Sent{ss}, M.Sent{sd}, M.Sent{sr}, M.Sent{ra}, M.Sent{fz}, M.Sent{ic}, M.Sent{de}, M.Sent{pr}, M.Sent{tr}, M.Sent{sp}, M.Sent{rd}, M.Sent{oi}, M.Sent{no}, ls, nz}

def spec_base_kw(+g: M.Gen) -> M.Kw:
  match g:
    case M.Gen{+m, +nt, +ma, +cf, +dm, +dw, +st, +mo, +cr, +ss, +sd, +sr, +ra, +fz, +ic, +de, +pr, +tr, +sp, +rd, +oi, +no}:
      M.Kw{M.Sent{m}, M.Sent{nt}, M.Sent{ma}, M.Sent{cf}, M.Sent{dm}, M.Sent{dw}, M.Sent{st}, M.NotSent{}, M.NotSent{}, M.NotSent{}, M.NotSent{}, M.NotSent{}, M.NotSent{}, M.NotSent{}, M.NotSent{}, M.NotSent{}, M.NotSent{}, M.NotSent{}, M.NotSent{}, M.NotSent{}, M.NotSent{}, M.NotSent{}, M.NotSent{}, M.NotSent{}}

def spec_cold(+g: M.Gen, ls: M.Ls, nz: M.Noise) -> M.Res:
  match ls:
    case M.LsUnset{}:
      M.Raised{}
    case M.LsGiven{+l}:
      match nz:
        case M.NoNoise{}:
          M.Built{spec_cold_kw(g, M.Sent{l}, M.NotSent{})}
        case M.HasNoise{+w}:
          M.Built{spec_cold_kw(g, M.Sent{l}, M.Sent{w})}
        case M.NoiseRefused{}:
          M.Raised{}

def spec_other_build(+g: M.Gen, nz: M.Noise) -> M.Res:
  match nz:
    case M.NoNoise{}:
      M.Built{spec_base_kw(g)}
    case M.HasNoise{+w}:
      M.Raised{}
    case M.NoiseRefused{}:
      M.Raised{}

# An absent shared setting refuses every sampler; an absent cold_mri-only one refuses cold_mri.
def spec_build(sm: M.Sampler, +g: M.Gen, ab: M.Ab, ls: M.Ls, nz: M.Noise) -> M.Res:
  match sm:
    case M.ColdMri{}:
      match ab:
        case M.NoneAbsent{}:
          spec_cold(g, ls, nz)
        case M.SharedAbsent{}:
          M.Raised{}
        case M.ColdAbsent{}:
          M.Raised{}
    case M.OtherSampler{}:
      match ab:
        case M.NoneAbsent{}:
          spec_other_build(g, nz)
        case M.SharedAbsent{}:
          M.Raised{}
        case M.ColdAbsent{}:
          spec_other_build(g, nz)

# model_is_spec: the model builds exactly the spec's dict (or refusal), on every input.
law model_is_spec:
  for sm: M.Sampler
  for +g: M.Gen
  for ab: M.Ab
  for ls: M.Ls
  for nz: M.Noise
  {M.build(sm, g, ab, ls, nz) == spec_build(sm, g, ab, ls, nz) : M.Res}

# Every kwarg a cold_mri sampler is built with carries its own setting, under its own name:
# none dropped, none swapped with another, and a value the generator set is never replaced
# by the default.
law each_kwarg_carries_its_own_setting:
  for k: M.Key
  for +g: M.Gen
  for v: M.Val
  for w: M.Val
  {M.get(k, M.build(M.ColdMri{}, g, M.NoneAbsent{}, M.LsGiven{v}, M.HasNoise{w})) == spec_get(k, g, M.Sent{v}, M.Sent{w}) : M.Sent}

# With no noise sigma supplied, measurement_noise_sigma is not sent, and every other kwarg is as before.
law the_noise_kwarg_is_sent_only_with_a_noise_sigma:
  for k: M.Key
  for +g: M.Gen
  for v: M.Val
  {M.get(k, M.build(M.ColdMri{}, g, M.NoneAbsent{}, M.LsGiven{v}, M.NoNoise{})) == spec_get(k, g, M.Sent{v}, M.NotSent{}) : M.Sent}

# A generator that never learned whether its k-space is log-scaled cannot build a cold_mri sampler.
law an_unset_kspace_log_scaled_refuses:
  for +g: M.Gen
  for nz: M.Noise
  {M.build(M.ColdMri{}, g, M.NoneAbsent{}, M.LsUnset{}, nz) == M.Raised{} : M.Res}

# A DC layer that cannot supply the sigma its source promises refuses, whatever the sampler.
law a_refused_noise_source_refuses:
  for sm: M.Sampler
  for +g: M.Gen
  for ab: M.Ab
  for ls: M.Ls
  {M.build(sm, g, ab, ls, M.NoiseRefused{}) == M.Raised{} : M.Res}

# Another sampler is handed the shared kwargs with their own settings, and no cold_mri-only kwarg.
law another_sampler_gets_only_the_shared_kwargs:
  for k: M.Key
  for +g: M.Gen
  for ls: M.Ls
  {M.get(k, M.build(M.OtherSampler{}, g, M.NoneAbsent{}, ls, M.NoNoise{})) == spec_other(k, g) : M.Sent}

# A noise sigma that only cold_mri applies is refused for any other sampler.
law a_noise_sigma_never_reaches_another_sampler:
  for +g: M.Gen
  for ls: M.Ls
  for w: M.Val
  {M.build(M.OtherSampler{}, g, M.NoneAbsent{}, ls, M.HasNoise{w}) == M.Raised{} : M.Res}

# A shared setting (dc_method, dc_weight) the generator does not hold refuses every sampler:
# it is never replaced by the sampler's default.
law an_absent_shared_setting_refuses_every_sampler:
  for sm: M.Sampler
  for +g: M.Gen
  for ls: M.Ls
  for nz: M.Noise
  {M.build(sm, g, M.SharedAbsent{}, ls, nz) == M.Raised{} : M.Res}

# A setting only cold_mri reads, which the generator does not hold, refuses cold_mri.
law an_absent_cold_only_setting_refuses_cold_mri:
  for +g: M.Gen
  for ls: M.Ls
  for nz: M.Noise
  {M.build(M.ColdMri{}, g, M.ColdAbsent{}, ls, nz) == M.Raised{} : M.Res}

# Another sampler never reads a cold_mri-only setting, so its absence changes nothing for it.
law an_absent_cold_only_setting_does_not_refuse_another_sampler:
  for +g: M.Gen
  for nz: M.Noise
  {M.build(M.OtherSampler{}, g, M.ColdAbsent{}, M.LsUnset{}, nz) == spec_other_build(g, nz) : M.Res}
