import Base

# models/generators/bridge_seats.bridge_seat_plan as a decision. Python supplies the
# declared network_kspace_units (an unregistered value is UUnknown), force_pure_kspace,
# network_log_compress, the loader's log1p, whether the noise_sigma_source supplies a
# per-sample sigma, and the backbone's seat facts read from the production sets. A plan
# is the seats forward opens, outermost first, or every rule that refuses it, in the
# order the refusal reports them.

type Units is Data:
  UNone{}
  UNoise{}
  ULog1p{}
  UAsinh{}
  UUnknown{}

type Backbone is Data:
  Backbone{unet: Bool, solver: Bool, raw: Bool, score: Bool, features: Bool, host: Bool}

type Rule is Data:
  LogcBackbone{}
  UnknownUnits{}
  BentNotPure{}
  NoSigma{}
  TwoOwners{}
  LoaderLog{}
  NoBridge{}
  Solver{}
  RawReader{}
  ScorePrior{}
  BentBackbone{}
  LogcLoader{}

type Seat is Data:
  SNoise{}
  SNoiseLog1p{}
  SNoiseAsinh{}
  SLog1p{}
  SImage{}

type Plan is Data:
  Seats{seats: +List<Seat>}
  Refused{rules: +List<Rule>}

def take(b: Bool, +r: Rule, rest: +List<Rule>) -> +List<Rule>:
  match b:
    case True{}:
      r <> rest
    case False{}:
      rest

def cat(xs: +List<Rule>, ys: +List<Rule>) -> +List<Rule>:
  match xs:
    case Nil{}:
      ys
    case Con{+h, +t}:
      h <> cat(t, ys)

def compressing(u: Units) -> Bool:
  match u:
    case UNone{}:
      False{}
    case UNoise{}:
      False{}
    case ULog1p{}:
      True{}
    case UAsinh{}:
      True{}
    case UUnknown{}:
      False{}

# The rules a known, declared unit change breaks on its own.
def own_rules(+u: Units, +p: Bool, +lc: Bool, +ld: Bool, +s: Bool) -> +List<Rule>:
  take(Bool.and(compressing(u), Bool.not(p)), BentNotPure{}, take(Bool.not(s), NoSigma{}, take(lc, TwoOwners{}, take(ld, LoaderLog{}, []))))

# The first backbone that reads k-space other than through the seat, or a bent modulus
# on a backbone that does not read its input as features.
def pick(b: Bool, +x: +List<Rule>, +y: +List<Rule>) -> +List<Rule>:
  match b:
    case True{}:
      x
    case False{}:
      y

def backbone_rule(+u: Units, +p: Bool, b: Backbone) -> +List<Rule>:
  match b:
    case Backbone{+un, +so, +ra, +sc, +fe, +ho}:
      pick(Bool.and(un, p), [NoBridge{}], pick(so, [Solver{}], pick(ra, [RawReader{}], pick(sc, [ScorePrior{}], pick(Bool.and(compressing(u), Bool.not(fe)), [BentBackbone{}], [])))))

def own_or_backbone(own: +List<Rule>, +u: Units, +p: Bool, +b: Backbone) -> +List<Rule>:
  match own:
    case Nil{}:
      backbone_rule(u, p, b)
    case Con{+h, +t}:
      h <> t

def unit_rules(u: Units, +p: Bool, +lc: Bool, +ld: Bool, +s: Bool, +b: Backbone) -> +List<Rule>:
  match u:
    case UNone{}:
      []
    case UNoise{}:
      own_or_backbone(own_rules(UNoise{}, p, lc, ld, s), UNoise{}, p, b)
    case ULog1p{}:
      own_or_backbone(own_rules(ULog1p{}, p, lc, ld, s), ULog1p{}, p, b)
    case UAsinh{}:
      own_or_backbone(own_rules(UAsinh{}, p, lc, ld, s), UAsinh{}, p, b)
    case UUnknown{}:
      [UnknownUnits{}]

def host(b: Backbone) -> Bool:
  match b:
    case Backbone{+un, +so, +ra, +sc, +fe, +ho}:
      ho

def unit_seat(u: Units, rest: +List<Seat>) -> +List<Seat>:
  match u:
    case UNone{}:
      rest
    case UNoise{}:
      SNoise{} <> rest
    case ULog1p{}:
      SNoiseLog1p{} <> rest
    case UAsinh{}:
      SNoiseAsinh{} <> rest
    case UUnknown{}:
      rest

def inner_seat(p: Bool, lc: Bool) -> +List<Seat>:
  match p:
    case True{}:
      match lc:
        case True{}:
          [SLog1p{}]
        case False{}:
          []
    case False{}:
      [SImage{}]

def finish(rules: +List<Rule>, seats: +List<Seat>) -> Plan:
  match rules:
    case Nil{}:
      Seats{seats}
    case Con{+h, +t}:
      Refused{h <> t}

def decide(+u: Units, +p: Bool, +lc: Bool, +ld: Bool, +s: Bool, +b: Backbone) -> Plan:
  finish(cat(take(Bool.and(lc, Bool.not(Bool.and(p, host(b)))), LogcBackbone{}, []), cat(unit_rules(u, p, lc, ld, s, b), take(Bool.and(lc, ld), LogcLoader{}, []))), unit_seat(u, inner_seat(p, lc)))
