import Base

# Three decisions of the k-space cold-diffusion generator, as Bend sees them.
#
# 1. time_route mirrors backbone_reads_timestep (backbone_capabilities.py) with the rung
#    check of _conditioning_defects (kspace_cold_diffusion_generator.py). Python supplies
#    the declared caps (reads_timestep, reads_mask) of every registered or chain backbone.
# 2. contrast_route mirrors contrast_conditioning_mode and contrast_index_route. Python
#    supplies the num_contrasts class, the declared reads_contrast, whether the name is a
#    bridge-chain branch, and whether forward received a contrast_idx.
# 3. sampler / label mirror the step schedule (sampling.py get_acceleration_factor and
#    timestep_for_acceleration) behind cold_rung.rung_for_acceleration. Ladder values
#    are ids, one per Python equality class (1e-6), so no float reaches Bend; tm1 is T-1.

type TRoute is Data:
  Delivered{}
  Withheld{}
  RungBlind{}

def time_route(rt: Bool, rm: Bool) -> TRoute:
  match rt:
    case True{}:
      Delivered{}
    case False{}:
      match rm:
        case True{}:
          Withheld{}
        case False{}:
          RungBlind{}

type Count is Data:
  NoContrast{}
  OneContrast{}
  Contrasts{}

type CRoute is Data:
  Off{}
  Embeds{}
  Ignored{}
  TooFew{}
  ChainBlind{}
  NoIndex{}
  StrayIndex{}

def blind(chain: Bool) -> CRoute:
  match chain:
    case True{}:
      ChainBlind{}
    case False{}:
      Ignored{}

def embeds(has: Bool) -> CRoute:
  match has:
    case True{}:
      Embeds{}
    case False{}:
      NoIndex{}

def unconditioned(has: Bool) -> CRoute:
  match has:
    case True{}:
      StrayIndex{}
    case False{}:
      Off{}

def contrast_route(n: Count, rc: Bool, chain: Bool, has: Bool) -> CRoute:
  match n:
    case NoContrast{}:
      unconditioned(has)
    case OneContrast{}:
      TooFew{}
    case Contrasts{}:
      match rc:
        case True{}:
          embeds(has)
        case False{}:
          blind(chain)

type Rung is Data:
  At{t: U32}
  NotDeclared{}
  Unrealised{}

def when(b: Bool, +p: Rung, +q: Rung) -> Rung:
  match b:
    case True{}:
      p
    case False{}:
      q

def pick(b: Bool, +x: U32, +y: U32) -> U32:
  match b:
    case True{}:
      x
    case False{}:
      y

def len(+xs: +List<U32>) -> U32:
  match xs:
    case Nil{}:
      0
    case Con{+h, +t}:
      (1 + len(t) : U32)

def at(+xs: +List<U32>, +i: Nat) -> U32:
  match xs i:
    case Nil{} _:
      0
    case Con{+h, +t} 0n:
      h
    case Con{+h, +t} 1n+p:
      at(t, p)

def nth(+xs: +List<U32>, +i: U32) -> U32:
  at(xs, U32.to_nat(i))

def found(b: Bool, +i: +Maybe<U32>, +rest: +Maybe<U32>) -> +Maybe<U32>:
  match b:
    case True{}:
      i
    case False{}:
      rest

def first(+xs: +List<U32>, +v: U32, +i: U32) -> +Maybe<U32>:
  match xs:
    case Nil{}:
      None{}
    case Con{+h, +t}:
      found(U32.is_eq(h, v), Some{i}, first(t, v, (i + 1 : U32)))

# Forward: the ladder index min(floor(t * L / (T-1)), L-1).
def fwd(+t: U32, +l: U32, +tm1: U32) -> U32:
  +i = (t * l / tm1 : U32)
  pick(U32.is_lt(i, l), i, (l - 1 : U32))

# Inverse: round((j + 1/2) / L * (T-1)), half to even, as Python's round.
def inv(+j: U32, +l: U32, +tm1: U32) -> U32:
  +num = ((2 * j + 1) * tm1 : U32)
  +den = (2 * l : U32)
  +q = (num / den : U32)
  +r2 = (2 * (num % den) : U32)
  +up = (q + 1 : U32)
  pick(U32.is_lt(den, r2), up, pick(U32.is_eq(r2, den), pick(U32.is_eq((q % 2 : U32), 1), up, q), q))

def realised(+xs: +List<U32>, +l: U32, +v: U32, +t: U32, +tm1: U32) -> Rung:
  when(U32.is_eq(nth(xs, fwd(t, l, tm1)), v), At{t}, Unrealised{})

def resolve(+xs: +List<U32>, +l: U32, +v: U32, +tm1: U32, j: +Maybe<U32>) -> Rung:
  match j:
    case None{}:
      NotDeclared{}
    case Some{+k}:
      realised(xs, l, v, inv(k, l, tm1), tm1)

# The sampler's timestep for the rung whose id is v.
def sampler(+xs: +List<U32>, +v: U32, +tm1: U32) -> Rung:
  resolve(xs, len(xs), v, tm1, first(xs, v, 0))

# The rung id training labels timestep t with.
def label(+xs: +List<U32>, +t: U32, +tm1: U32) -> U32:
  nth(xs, fwd(t, len(xs), tm1))

# The sampler's timestep for the rung training labels t with, for each t.
def round_trips(+ts: +List<U32>, +xs: +List<U32>, +tm1: U32) -> +List<Rung>:
  match ts:
    case Nil{}:
      []
    case Con{+t, +rest}:
      sampler(xs, label(xs, t, tm1), tm1) <> round_trips(rest, xs, tm1)

# The rung id training labels each t with.
def labels(+ts: +List<U32>, +xs: +List<U32>, +tm1: U32) -> +List<U32>:
  match ts:
    case Nil{}:
      []
    case Con{+t, +rest}:
      label(xs, t, tm1) <> labels(rest, xs, tm1)
