import Base
import ./model.bend as M

# Intent. The network reads k-space through at most one change of units, and each change
# it opens is undone exactly once, innermost first, before data consistency (data
# contract I3, 2026-11-20). A noise-unit seat divides by a per-sample sigma, so it needs a
# noise_sigma_source that supplies one. A bent modulus (noise_log1p, noise_asinh or the
# network's own log1p) is read only by a backbone that runs in k-space and reads its
# input as features, and never twice. A backbone that reads k-space beside the seat (no
# bridge, a solver, a raw-measurement reader, a score prior) never sits behind a unit
# seat. An unknown units value refuses (non-negotiable 3); with nothing declared the
# network reads the k-space it is handed through no unit or log1p seat. Owned by a human.
#
# Scope: proved of bridge_seat_plan (models/generators/bridge_seats.py), the one owner of
# the seat decision that backbone_kwargs_defects and the generator's construction read
# through network_seat_plan. The differential (tests/verification/bend/
# test_bend_network_seat.py) enumerates its whole finite fact space against this model;
# bridge_seat_facts (kspace_cold_diffusion_generator.py) supplies the backbone facts from
# the production sets, and supplies_noise_sigma the sigma fact. NOT covered: the open and
# close order inside FourierBridgeNetwork.forward (tensor code; runtime check R1), the
# loader-log image branch's decompress before ifft2c and recompress after fft2c, and the
# bridge constructor's own network_log_compress guard on direct construction.

def unknown(u: M.Units) -> Bool:
  match u:
    case M.UNone{}:
      False{}
    case M.UNoise{}:
      False{}
    case M.ULog1p{}:
      False{}
    case M.UAsinh{}:
      False{}
    case M.UUnknown{}:
      True{}

# A registered unit change: the network divides by sigma.
def unit_seat(u: M.Units) -> Bool:
  match u:
    case M.UNone{}:
      False{}
    case M.UNoise{}:
      True{}
    case M.ULog1p{}:
      True{}
    case M.UAsinh{}:
      True{}
    case M.UUnknown{}:
      False{}

# A unit change that bends the modulus.
def bends(u: M.Units) -> Bool:
  match u:
    case M.UNone{}:
      False{}
    case M.UNoise{}:
      False{}
    case M.ULog1p{}:
      True{}
    case M.UAsinh{}:
      True{}
    case M.UUnknown{}:
      False{}

def seat_of(u: M.Units, rest: +List<M.Seat>) -> +List<M.Seat>:
  match u:
    case M.UNone{}:
      rest
    case M.UNoise{}:
      M.SNoise{} <> rest
    case M.ULog1p{}:
      M.SNoiseLog1p{} <> rest
    case M.UAsinh{}:
      M.SNoiseAsinh{} <> rest
    case M.UUnknown{}:
      rest

# A backbone that reads k-space beside the seat: no bridge to encode (unet in k-space), a
# solver, a reader of the raw measurement, or a score prior trained outside the bridge.
def reads_beside(b: M.Backbone, p: Bool) -> Bool:
  match b:
    case M.Backbone{+un, +so, +ra, +sc, +fe, +ho}:
      Bool.or(Bool.and(un, p), Bool.or(so, Bool.or(ra, sc)))

def features(b: M.Backbone) -> Bool:
  match b:
    case M.Backbone{+un, +so, +ra, +sc, +fe, +ho}:
      fe

def log_host(b: M.Backbone) -> Bool:
  match b:
    case M.Backbone{+un, +so, +ra, +sc, +fe, +ho}:
      ho

# Two changes of units among the unit seat, the network's log1p and the loader's log1p.
def two_changes(+u: M.Units, +lc: Bool, +ld: Bool) -> Bool:
  Bool.or(Bool.and(unit_seat(u), Bool.or(lc, ld)), Bool.and(lc, ld))

def implies(a: Bool, b: Bool) -> Bool:
  match a:
    case True{}:
      b
    case False{}:
      True{}

def accepted(d: M.Plan) -> Bool:
  match d:
    case M.Seats{+ss}:
      True{}
    case M.Refused{+rs}:
      False{}

def is_image(s: M.Seat) -> Bool:
  match s:
    case M.SNoise{}:
      False{}
    case M.SNoiseLog1p{}:
      False{}
    case M.SNoiseAsinh{}:
      False{}
    case M.SLog1p{}:
      False{}
    case M.SImage{}:
      True{}

def is_log1p(s: M.Seat) -> Bool:
  match s:
    case M.SNoise{}:
      False{}
    case M.SNoiseLog1p{}:
      False{}
    case M.SNoiseAsinh{}:
      False{}
    case M.SLog1p{}:
      True{}
    case M.SImage{}:
      False{}

def is_unit(s: M.Seat) -> Bool:
  match s:
    case M.SNoise{}:
      True{}
    case M.SNoiseLog1p{}:
      True{}
    case M.SNoiseAsinh{}:
      True{}
    case M.SLog1p{}:
      False{}
    case M.SImage{}:
      False{}

def bump(b: Bool, n: Nat) -> Nat:
  match b:
    case True{}:
      Succ{n}
    case False{}:
      n

def images(ss: +List<M.Seat>) -> Nat:
  match ss:
    case Nil{}:
      0n
    case Con{+h, +t}:
      bump(is_image(h), images(t))

def units(ss: +List<M.Seat>) -> Nat:
  match ss:
    case Nil{}:
      0n
    case Con{+h, +t}:
      bump(is_unit(h), units(t))

def logs(ss: +List<M.Seat>) -> Nat:
  match ss:
    case Nil{}:
      0n
    case Con{+h, +t}:
      bump(is_log1p(h), logs(t))

# The seats a plan opens; a refused plan opens none.
def seats(d: M.Plan) -> +List<M.Seat>:
  match d:
    case M.Seats{+ss}:
      ss
    case M.Refused{+rs}:
      []

def as_nat(b: Bool) -> Nat:
  match b:
    case True{}:
      1n
    case False{}:
      0n

# The refusal, stated from the intent.
def spec_refused(+u: M.Units, +p: Bool, +lc: Bool, +ld: Bool, +s: Bool, +b: M.Backbone) -> Bool:
  Bool.or(unknown(u), Bool.or(Bool.and(unit_seat(u), Bool.or(Bool.not(s), Bool.or(reads_beside(b, p), Bool.and(bends(u), Bool.not(Bool.and(p, features(b))))))), Bool.or(Bool.and(lc, Bool.not(Bool.and(p, log_host(b)))), two_changes(u, lc, ld))))

# The seats, outermost first: the unit change, then the image or the network's log1p.
def spec_seats(+u: M.Units, p: Bool, +lc: Bool) -> +List<M.Seat>:
  match p:
    case True{}:
      match lc:
        case True{}:
          seat_of(u, [M.SLog1p{}])
        case False{}:
          seat_of(u, [])
    case False{}:
      seat_of(u, [M.SImage{}])

def spec_plan(r: Bool, +ss: +List<M.Seat>) -> M.Plan:
  match r:
    case True{}:
      M.Refused{[]}
    case False{}:
      M.Seats{ss}

def outcome(d: M.Plan) -> M.Plan:
  match d:
    case M.Seats{+ss}:
      M.Seats{ss}
    case M.Refused{+rs}:
      M.Refused{[]}

# A unit seat divides by sigma: without a supplied sigma it refuses.
law units_need_sigma:
  for ld: Bool
  for u: M.Units
  for lc: Bool
  for p: Bool
  for b: M.Backbone
  {implies(unit_seat(u), Bool.not(accepted(M.decide(u, p, lc, ld, False{}, b)))) == True{} : Bool}

# At most one change of units: two of the unit seat, the network's log1p and the
# loader's log1p refuse.
law one_change_of_units:
  for u: M.Units
  for lc: Bool
  for ld: Bool
  for p: Bool
  for s: Bool
  for b: M.Backbone
  {implies(two_changes(u, lc, ld), Bool.not(accepted(M.decide(u, p, lc, ld, s, b)))) == True{} : Bool}

# A bent modulus is read only in k-space by a feature backbone; the network's log1p only
# by its one host.
law bent_units_need_kspace_features:
  for lc: Bool
  for p: Bool
  for u: M.Units
  for s: Bool
  for ld: Bool
  for b: M.Backbone
  {implies(accepted(M.decide(u, p, lc, ld, s, b)), Bool.and(implies(bends(u), Bool.and(p, features(b))), implies(lc, Bool.and(p, log_host(b))))) == True{} : Bool}

# A backbone that reads k-space beside the seat never sits behind a unit seat.
law units_read_only_through_the_seat:
  for u: M.Units
  for lc: Bool
  for p: Bool
  for s: Bool
  for ld: Bool
  for b: M.Backbone
  {implies(Bool.and(unit_seat(u), reads_beside(b, p)), Bool.not(accepted(M.decide(u, p, lc, ld, s, b)))) == True{} : Bool}

# An unknown units value refuses; it is never read as none.
law unknown_units_refuse:
  for lc: Bool
  for ld: Bool
  for p: Bool
  for s: Bool
  for b: M.Backbone
  {accepted(M.decide(M.UUnknown{}, p, lc, ld, s, b)) == False{} : Bool}

# The image seat is opened exactly when the backbone runs in the image domain.
law image_seat_iff_not_pure:
  for lc: Bool
  for p: Bool
  for u: M.Units
  for s: Bool
  for ld: Bool
  for b: M.Backbone
  {implies(accepted(M.decide(u, p, lc, ld, s, b)), Nat.is_eq(images(seats(M.decide(u, p, lc, ld, s, b))), as_nat(Bool.not(p)))) == True{} : Bool}

# Every declared change is opened as its seat, once.
law each_declared_change_is_a_seat:
  for lc: Bool
  for p: Bool
  for u: M.Units
  for s: Bool
  for ld: Bool
  for b: M.Backbone
  {implies(accepted(M.decide(u, p, lc, ld, s, b)), Bool.and(Nat.is_eq(units(seats(M.decide(u, p, lc, ld, s, b))), as_nat(unit_seat(u))), Nat.is_eq(logs(seats(M.decide(u, p, lc, ld, s, b))), as_nat(lc)))) == True{} : Bool}

# No seat is opened twice, so none is undone twice.
law no_seat_twice:
  for lc: Bool
  for p: Bool
  for u: M.Units
  for s: Bool
  for ld: Bool
  for b: M.Backbone
  {implies(accepted(M.decide(u, p, lc, ld, s, b)), Bool.and(Nat.is_le(units(seats(M.decide(u, p, lc, ld, s, b))), 1n), Bool.and(Nat.is_le(logs(seats(M.decide(u, p, lc, ld, s, b))), 1n), Nat.is_le(images(seats(M.decide(u, p, lc, ld, s, b))), 1n)))) == True{} : Bool}

# Nothing declared: the network reads the k-space as handed, through no unit or log1p seat.
law undeclared_is_linear:
  for p: Bool
  for ld: Bool
  for s: Bool
  for b: M.Backbone
  {M.decide(M.UNone{}, p, False{}, ld, s, b) == spec_plan(False{}, spec_seats(M.UNone{}, p, False{})) : M.Plan}

# Liveness: a declaration the intent admits is built, never refused.
law admitted_is_built:
  for u: M.Units
  for s: Bool
  for p: Bool
  for lc: Bool
  for ld: Bool
  for b: M.Backbone
  {implies(Bool.not(spec_refused(u, p, lc, ld, s, b)), accepted(M.decide(u, p, lc, ld, s, b))) == True{} : Bool}

# The model is the intent, on every input.
law model_is_spec:
  for lc: Bool
  for u: M.Units
  for s: Bool
  for p: Bool
  for ld: Bool
  for b: M.Backbone
  {outcome(M.decide(u, p, lc, ld, s, b)) == spec_plan(spec_refused(u, p, lc, ld, s, b), spec_seats(u, p, lc)) : M.Plan}
