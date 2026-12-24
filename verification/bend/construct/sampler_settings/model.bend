import Base

# models.generators.kspace_cold_diffusion.sampler_kwargs._sampler_kwargs as a decision.
#
# A setting is classified by the value the generator holds: Dflt (the value equals the
# sampler's own constructor default) or Alt (any other value). The kwarg it reaches the
# sampler under is a Sent value: the same class, or NotSent. The ten settings the
# generator's constructor assigns unconditionally are read directly: one that is absent
# means a half-built generator and the build refuses, rather than taking a default. Which
# absent setting refuses under which sampler is the class Ab, which Python reads off the
# production function: dc_method and dc_weight go to every sampler, the other eight
# only to cold_mri. clip_reference is not modelled: its hand-on and its default belong to
# construct/clip_reference_default.
#
# Python supplies the sampler (cold_mri or another), what the DC noise source provides
# (nothing, a sigma, or a refusal), whether kspace_log_scaled was supplied, and the class
# of the absent settings.

type Val is Data:
  Dflt{}
  Alt{}

type Ab is Data:
  NoneAbsent{}
  SharedAbsent{}
  ColdAbsent{}

type Sent is Data:
  NotSent{}
  Sent{v: Val}

type Ls is Data:
  LsUnset{}
  LsGiven{v: Val}

type Noise is Data:
  NoNoise{}
  HasNoise{v: Val}
  NoiseRefused{}

type Sampler is Data:
  ColdMri{}
  OtherSampler{}

type Gen is Data:
  Gen{m: Val, nt: Val, ma: Val, cf: Val, dm: Val, dw: Val, st: Val, mo: Val, cr: Val, ss: Val, sd: Val, sr: Val, ra: Val, fz: Val, ic: Val, de: Val, pr: Val, tr: Val, sp: Val, rd: Val, oi: Val, no: Val}

type Kw is Data:
  Kw{m: Sent, nt: Sent, ma: Sent, cf: Sent, dm: Sent, dw: Sent, st: Sent, mo: Sent, cr: Sent, ss: Sent, sd: Sent, sr: Sent, ra: Sent, fz: Sent, ic: Sent, de: Sent, pr: Sent, tr: Sent, sp: Sent, rd: Sent, oi: Sent, no: Sent, ls: Sent, nz: Sent}

type Res is Data:
  Raised{}
  Built{kw: Kw}

type Key is Data:
  KModel{}
  KNumTimesteps{}
  KMaxAcceleration{}
  KCenterFraction{}
  KDcMethod{}
  KDcWeight{}
  KSamplingSteps{}
  KReverseMode{}
  KReverseClipRatio{}
  KSamplerSigma{}
  KSamplerSeed{}
  KSelectionRule{}
  KRefineAlpha{}
  KFreezeFromAcceleration{}
  KIntegrityCheck{}
  KDecayEnvelope{}
  KProjection{}
  KDcTrust{}
  KSupportRadius{}
  KReverseDc{}
  KObservedInput{}
  KNoiseOrder{}
  KKspaceLogScaled{}
  KMeasurementNoiseSigma{}

# The kwargs a cold_mri sampler is built with.
def cold_kw(+g: Gen, ls: Sent, nz: Sent) -> Kw:
  match g:
    case Gen{+m, +nt, +ma, +cf, +dm, +dw, +st, +mo, +cr, +ss, +sd, +sr, +ra, +fz, +ic, +de, +pr, +tr, +sp, +rd, +oi, +no}:
      Kw{Sent{m}, Sent{nt}, Sent{ma}, Sent{cf}, Sent{dm}, Sent{dw}, Sent{st}, Sent{mo}, Sent{cr}, Sent{ss}, Sent{sd}, Sent{sr}, Sent{ra}, Sent{fz}, Sent{ic}, Sent{de}, Sent{pr}, Sent{tr}, Sent{sp}, Sent{rd}, Sent{oi}, Sent{no}, ls, nz}

# The kwargs every other sampler is built with: the shared ones only.
def base_kw(+g: Gen) -> Kw:
  match g:
    case Gen{+m, +nt, +ma, +cf, +dm, +dw, +st, +mo, +cr, +ss, +sd, +sr, +ra, +fz, +ic, +de, +pr, +tr, +sp, +rd, +oi, +no}:
      Kw{Sent{m}, Sent{nt}, Sent{ma}, Sent{cf}, Sent{dm}, Sent{dw}, Sent{st}, NotSent{}, NotSent{}, NotSent{}, NotSent{}, NotSent{}, NotSent{}, NotSent{}, NotSent{}, NotSent{}, NotSent{}, NotSent{}, NotSent{}, NotSent{}, NotSent{}, NotSent{}, NotSent{}, NotSent{}}

# kspace_log_scaled unset refuses; a refused noise source refuses (the DC call raises).
def cold(+g: Gen, ls: Ls, nz: Noise) -> Res:
  match ls:
    case LsUnset{}:
      Raised{}
    case LsGiven{+l}:
      match nz:
        case NoNoise{}:
          Built{cold_kw(g, Sent{l}, NotSent{})}
        case HasNoise{+w}:
          Built{cold_kw(g, Sent{l}, Sent{w})}
        case NoiseRefused{}:
          Raised{}

# Any other sampler refuses a noise sigma that only cold_mri applies.
def other(+g: Gen, nz: Noise) -> Res:
  match nz:
    case NoNoise{}:
      Built{base_kw(g)}
    case HasNoise{+w}:
      Raised{}
    case NoiseRefused{}:
      Raised{}

# An absent shared setting refuses every sampler; an absent cold_mri-only one refuses cold_mri.
def build(sm: Sampler, +g: Gen, ab: Ab, ls: Ls, nz: Noise) -> Res:
  match sm:
    case ColdMri{}:
      match ab:
        case NoneAbsent{}:
          cold(g, ls, nz)
        case SharedAbsent{}:
          Raised{}
        case ColdAbsent{}:
          Raised{}
    case OtherSampler{}:
      match ab:
        case NoneAbsent{}:
          other(g, nz)
        case SharedAbsent{}:
          Raised{}
        case ColdAbsent{}:
          other(g, nz)

# What a built dict holds under a key; a refused build holds nothing.
def field(k: Key, +kw: Kw) -> Sent:
  match k:

    case KModel{}:
      match kw:
        case Kw{+m, +nt, +ma, +cf, +dm, +dw, +st, +mo, +cr, +ss, +sd, +sr, +ra, +fz, +ic, +de, +pr, +tr, +sp, +rd, +oi, +no, +ls, +nz}:
          m

    case KNumTimesteps{}:
      match kw:
        case Kw{+m, +nt, +ma, +cf, +dm, +dw, +st, +mo, +cr, +ss, +sd, +sr, +ra, +fz, +ic, +de, +pr, +tr, +sp, +rd, +oi, +no, +ls, +nz}:
          nt

    case KMaxAcceleration{}:
      match kw:
        case Kw{+m, +nt, +ma, +cf, +dm, +dw, +st, +mo, +cr, +ss, +sd, +sr, +ra, +fz, +ic, +de, +pr, +tr, +sp, +rd, +oi, +no, +ls, +nz}:
          ma

    case KCenterFraction{}:
      match kw:
        case Kw{+m, +nt, +ma, +cf, +dm, +dw, +st, +mo, +cr, +ss, +sd, +sr, +ra, +fz, +ic, +de, +pr, +tr, +sp, +rd, +oi, +no, +ls, +nz}:
          cf

    case KDcMethod{}:
      match kw:
        case Kw{+m, +nt, +ma, +cf, +dm, +dw, +st, +mo, +cr, +ss, +sd, +sr, +ra, +fz, +ic, +de, +pr, +tr, +sp, +rd, +oi, +no, +ls, +nz}:
          dm

    case KDcWeight{}:
      match kw:
        case Kw{+m, +nt, +ma, +cf, +dm, +dw, +st, +mo, +cr, +ss, +sd, +sr, +ra, +fz, +ic, +de, +pr, +tr, +sp, +rd, +oi, +no, +ls, +nz}:
          dw

    case KSamplingSteps{}:
      match kw:
        case Kw{+m, +nt, +ma, +cf, +dm, +dw, +st, +mo, +cr, +ss, +sd, +sr, +ra, +fz, +ic, +de, +pr, +tr, +sp, +rd, +oi, +no, +ls, +nz}:
          st

    case KReverseMode{}:
      match kw:
        case Kw{+m, +nt, +ma, +cf, +dm, +dw, +st, +mo, +cr, +ss, +sd, +sr, +ra, +fz, +ic, +de, +pr, +tr, +sp, +rd, +oi, +no, +ls, +nz}:
          mo

    case KReverseClipRatio{}:
      match kw:
        case Kw{+m, +nt, +ma, +cf, +dm, +dw, +st, +mo, +cr, +ss, +sd, +sr, +ra, +fz, +ic, +de, +pr, +tr, +sp, +rd, +oi, +no, +ls, +nz}:
          cr

    case KSamplerSigma{}:
      match kw:
        case Kw{+m, +nt, +ma, +cf, +dm, +dw, +st, +mo, +cr, +ss, +sd, +sr, +ra, +fz, +ic, +de, +pr, +tr, +sp, +rd, +oi, +no, +ls, +nz}:
          ss

    case KSamplerSeed{}:
      match kw:
        case Kw{+m, +nt, +ma, +cf, +dm, +dw, +st, +mo, +cr, +ss, +sd, +sr, +ra, +fz, +ic, +de, +pr, +tr, +sp, +rd, +oi, +no, +ls, +nz}:
          sd

    case KSelectionRule{}:
      match kw:
        case Kw{+m, +nt, +ma, +cf, +dm, +dw, +st, +mo, +cr, +ss, +sd, +sr, +ra, +fz, +ic, +de, +pr, +tr, +sp, +rd, +oi, +no, +ls, +nz}:
          sr

    case KRefineAlpha{}:
      match kw:
        case Kw{+m, +nt, +ma, +cf, +dm, +dw, +st, +mo, +cr, +ss, +sd, +sr, +ra, +fz, +ic, +de, +pr, +tr, +sp, +rd, +oi, +no, +ls, +nz}:
          ra

    case KFreezeFromAcceleration{}:
      match kw:
        case Kw{+m, +nt, +ma, +cf, +dm, +dw, +st, +mo, +cr, +ss, +sd, +sr, +ra, +fz, +ic, +de, +pr, +tr, +sp, +rd, +oi, +no, +ls, +nz}:
          fz

    case KIntegrityCheck{}:
      match kw:
        case Kw{+m, +nt, +ma, +cf, +dm, +dw, +st, +mo, +cr, +ss, +sd, +sr, +ra, +fz, +ic, +de, +pr, +tr, +sp, +rd, +oi, +no, +ls, +nz}:
          ic

    case KDecayEnvelope{}:
      match kw:
        case Kw{+m, +nt, +ma, +cf, +dm, +dw, +st, +mo, +cr, +ss, +sd, +sr, +ra, +fz, +ic, +de, +pr, +tr, +sp, +rd, +oi, +no, +ls, +nz}:
          de

    case KProjection{}:
      match kw:
        case Kw{+m, +nt, +ma, +cf, +dm, +dw, +st, +mo, +cr, +ss, +sd, +sr, +ra, +fz, +ic, +de, +pr, +tr, +sp, +rd, +oi, +no, +ls, +nz}:
          pr

    case KDcTrust{}:
      match kw:
        case Kw{+m, +nt, +ma, +cf, +dm, +dw, +st, +mo, +cr, +ss, +sd, +sr, +ra, +fz, +ic, +de, +pr, +tr, +sp, +rd, +oi, +no, +ls, +nz}:
          tr

    case KSupportRadius{}:
      match kw:
        case Kw{+m, +nt, +ma, +cf, +dm, +dw, +st, +mo, +cr, +ss, +sd, +sr, +ra, +fz, +ic, +de, +pr, +tr, +sp, +rd, +oi, +no, +ls, +nz}:
          sp

    case KReverseDc{}:
      match kw:
        case Kw{+m, +nt, +ma, +cf, +dm, +dw, +st, +mo, +cr, +ss, +sd, +sr, +ra, +fz, +ic, +de, +pr, +tr, +sp, +rd, +oi, +no, +ls, +nz}:
          rd

    case KObservedInput{}:
      match kw:
        case Kw{+m, +nt, +ma, +cf, +dm, +dw, +st, +mo, +cr, +ss, +sd, +sr, +ra, +fz, +ic, +de, +pr, +tr, +sp, +rd, +oi, +no, +ls, +nz}:
          oi

    case KNoiseOrder{}:
      match kw:
        case Kw{+m, +nt, +ma, +cf, +dm, +dw, +st, +mo, +cr, +ss, +sd, +sr, +ra, +fz, +ic, +de, +pr, +tr, +sp, +rd, +oi, +no, +ls, +nz}:
          no

    case KKspaceLogScaled{}:
      match kw:
        case Kw{+m, +nt, +ma, +cf, +dm, +dw, +st, +mo, +cr, +ss, +sd, +sr, +ra, +fz, +ic, +de, +pr, +tr, +sp, +rd, +oi, +no, +ls, +nz}:
          ls

    case KMeasurementNoiseSigma{}:
      match kw:
        case Kw{+m, +nt, +ma, +cf, +dm, +dw, +st, +mo, +cr, +ss, +sd, +sr, +ra, +fz, +ic, +de, +pr, +tr, +sp, +rd, +oi, +no, +ls, +nz}:
          nz


def get(k: Key, +r: Res) -> Sent:
  match r:
    case Raised{}:
      NotSent{}
    case Built{+kw}:
      field(k, kw)

def code(s: Sent) -> U32:
  match s:
    case NotSent{}:
      0
    case Sent{v}:
      match v:
        case Dflt{}:
          1
        case Alt{}:
          2


# One U32 per kwarg, in key order; 9 alone for a refusal.
def enc(+r: Res) -> List<U32>:
  match r:
    case Raised{}:
      [9]
    case Built{+kw}:
      match kw:
        case Kw{+m, +nt, +ma, +cf, +dm, +dw, +st, +mo, +cr, +ss, +sd, +sr, +ra, +fz, +ic, +de, +pr, +tr, +sp, +rd, +oi, +no, +ls, +nz}:
          [code(m), code(nt), code(ma), code(cf), code(dm), code(dw), code(st), code(mo), code(cr), code(ss), code(sd), code(sr), code(ra), code(fz), code(ic), code(de), code(pr), code(tr), code(sp), code(rd), code(oi), code(no), code(ls), code(nz)]
