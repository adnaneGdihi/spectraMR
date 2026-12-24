import Base
import ./model.bend as M

# Intent for a model's spatial rank, stated independently of model.bend. The rank a
# run builds is the registry-resolved rank: the registry owns a model's native rank,
# and an explicit YAML rank the model cannot run raises instead of being built or
# overridden. An implicit schema default never overrides the registry; an unannotated
# model takes the YAML rank; a model with several native ranks runs only at one of
# them. Owned by a human.
#
# Scope: proved of `resolve_model_spatial_dims` (models/registry.py), with
# `model_is_spec` equating the model to `spec_rank` on every input. The schema's own
# rank check was deleted (#3932), so the resolver is the one owner. That every
# consumer reads the resolver rather than the raw `model.spatial_dims` is not a Bend
# law: tests/architecture/test_model_rank_read_through_resolver.py scans src/ for raw reads.

def member(+x: U32, xs: +List<U32>) -> Bool:
  match xs:
    case Nil{}:
      False{}
    case Con{h, t}:
      Bool.or(U32.is_eq(x, h), member(x, t))

# An explicit YAML rank that contradicts the registry's single rank refuses.
law explicit_contradiction_refuses:
  for +d: U32
  for +n: U32
  for h: {U32.is_eq(d, n) == False{} : Bool}
  {M.rank(d, True{}, M.One{n}) == M.Refused{} : M.Rank}

# An explicit YAML rank that agrees with the registry runs at it.
law agreeing_rank_runs:
  for +d: U32
  for +n: U32
  for h: {U32.is_eq(d, n) == True{} : Bool}
  {M.rank(d, True{}, M.One{n}) == M.Runs{n} : M.Rank}

# The schema default (not set in the YAML) never overrides the registry's rank.
law implicit_default_defers_to_registry:
  for +d: U32
  for +n: U32
  {M.rank(d, False{}, M.One{n}) == M.Runs{n} : M.Rank}

# A model the registry does not annotate runs at the YAML rank.
law unannotated_takes_yaml:
  for +d: U32
  for e: Bool
  {M.rank(d, e, M.Unannotated{}) == M.Runs{d} : M.Rank}

# A model with several native ranks runs at the YAML rank only when it is one of them.
law multi_rank_member_runs:
  for +d: U32
  for e: Bool
  for +ns: +List<U32>
  for h: {member(d, ns) == True{} : Bool}
  {M.rank(d, e, M.Many{ns}) == M.Runs{d} : M.Rank}

law multi_rank_nonmember_refuses:
  for +d: U32
  for e: Bool
  for +ns: +List<U32>
  for h: {member(d, ns) == False{} : Bool}
  {M.rank(d, e, M.Many{ns}) == M.Refused{} : M.Rank}

def either(b: Bool, +p: M.Rank, +q: M.Rank) -> M.Rank:
  match b:
    case True{}:
      p
    case False{}:
      q

# The rank a run builds, stated as a policy: the registry's single rank unless an
# explicit YAML rank contradicts it; one of several native ranks only by membership.
def spec_rank(+d: U32, explicit: Bool, nat: M.Native) -> M.Rank:
  match nat:
    case M.Unannotated{}:
      M.Runs{d}
    case M.One{+n}:
      either(Bool.and(explicit, Bool.not(U32.is_eq(d, n))), M.Refused{}, M.Runs{n})
    case M.Many{+ns}:
      either(member(d, ns), M.Runs{d}, M.Refused{})

# The model is the policy, on every input.
law model_is_spec:
  for +d: U32
  for e: Bool
  for nat: M.Native
  {M.rank(d, e, nat) == spec_rank(d, e, nat) : M.Rank}
