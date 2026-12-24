import Base
import ./model.bend as M

# Intent, stated independently of model.bend. A loss term a strategy computes inline
# contributes at the weight the arm declares, and at one weight only. Where the term
# can be declared both in `losses.*` (the weight table) and in the strategy's training
# block, two different declared values refuse: neither surface silently wins (F3 of the
# 2026-11-21 strategy audit; non-negotiables 3, 8 and 17; owner directive 2026-11-18,
# a run does what its YAML declares). When both agree, the term takes the weight the
# table resolves at the live iteration, so its schedule and warm-up apply. A term the
# table does not declare takes the block's value. Owned by a human.
#
# Scope: proved of `BaseTrainingStrategy._live_or_static_weight`
# (infrastructure/training/strategies/base.py), given its inputs. The differential test
# feeds it the table `build_loss_weight_table` builds from the two field_cocycle arms
# of findings B6-6/B6-7 (their real `training.field_cocycle` values, plus one perturbed
# block value per declared term) and from drawn blocks, and the live weight the real
# `_live_loss_weight` resolves at drawn iterations and schedules. Those arms run
# `_term_weight`, which now calls this function (field_cocycle `_term_weight`,
# bloch_synth's segmentation weight and hypernetwork's lambda_l1 all route through it
# since the pass-2 cleanup, commit dc948468df). Not covered: whether every other
# strategy routes an inline term through this function at all; whether the block
# value was declared by the arm or is a literal in the strategy (field_cocycle passes
# 1.0 for l1), since the function receives a float;
# `_live_loss_weight` itself, an input here; and float products inside a strategy (a
# weight multiplied in twice, B3-2, B3-9).

# Two different declared values refuse, whatever the live weight.
law disagreement_refuses:
  for +v: U32
  for +s: U32
  for +l: U32
  for h: {U32.is_eq(v, s) == False{} : Bool}
  {M.weigh(M.Declared{v}, s, l) == M.Refused{} : M.Applied}

# Agreeing declarations apply the live weight (schedule, warm-up), not the static value.
law agreement_applies_live:
  for +v: U32
  for +s: U32
  for +l: U32
  for h: {U32.is_eq(v, s) == True{} : Bool}
  {M.weigh(M.Declared{v}, s, l) == M.Applies{l} : M.Applied}

# A term only the block declares applies the block's value.
law block_only_applies_block:
  for +s: U32
  for +l: U32
  {M.weigh(M.Undeclared{}, s, l) == M.Applies{s} : M.Applied}

def either(b: Bool, +p: M.Applied, +q: M.Applied) -> M.Applied:
  match b:
    case True{}:
      p
    case False{}:
      q

# The applied weight, stated as a policy.
def spec_weigh(d: M.Decl, +s: U32, +l: U32) -> M.Applied:
  match d:
    case M.Undeclared{}:
      M.Applies{s}
    case M.Declared{+v}:
      either(Bool.not(U32.is_eq(v, s)), M.Refused{}, M.Applies{l})

# The model is the policy, on every input.
law model_is_spec:
  for d: M.Decl
  for +s: U32
  for +l: U32
  {M.weigh(d, s, l) == spec_weigh(d, s, l) : M.Applied}
