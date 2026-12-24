import Base
import ./model.bend as M

# Intent: a run's metrics are computed under the one transform its YAML declares.
# validation.scoring.output_transform is the canonical declaration; metrics.transform is
# the training-metrics input and may only restate it (or, when the scoring key is
# undeclared, its schema default), so train_<m> and val_<m> are one measurement under one
# name. Two declarations that disagree refuse, and neither wins; a name no registered
# transform implements refuses; the default runs only when the scoring key is undeclared
# (non-negotiables 3 and 17; the owner's domain ruling of 2026-11-20: the resolver raises
# on disagreement, the canonical spelling is validation.scoring.output_transform, and
# metrics.transform is refused if it disagrees). Owned by a human.
#
# Scope: proved of resolve_metric_transform with strict=True
# (infrastructure/training/utils/metric_transform.py), on the training, validation,
# audit, fallback-block, mapping and flat-spelling call shapes, with
# MetricTransformResolution.is_implemented as the unknown-name refusal that
# MetricsMixin._metric_transform_views raises on. The differential test
# (test_bend_metric_transform.py) supplies from live code the registered set
# (IMPLEMENTED_METRIC_TRANSFORMS), the canonical spelling (canonical_metric_transform) and
# the schema default of output_transform (scoring_default), and binds the model on a
# finite space of declarations and on live arms read by metric_transform_inputs. NOT
# covered: the strict=False branch, which on a disagreement warns and returns the
# pre-ruling per-path winner so that the active/, validated/ and training/ arms that still
# disagree keep their numbers (transitional; spectramr audit refuses them through the
# PLAN.bend intent metric_transform_is_the_declared_one); the auto-magnitude gate
# _metric_transform_views applies when no name runs; what each transform computes.

def spec_checked(b: Bool, +o: M.Out) -> M.Out:
  match b:
    case True{}:
      o
    case False{}:
      M.Unknown{}

def spec_agree(b: Bool, +o: M.Out) -> M.Out:
  match b:
    case True{}:
      o
    case False{}:
      M.Disagreed{}

# With no disagreement: suppression, then the caller's own name, then the scoring
# declaration, then the schema default; each name is checked against the registered set.
def spec_settled(sup: Bool, c: +Maybe<U32>, +s: +Maybe<U32>, +d: U32, +k: U32) -> M.Out:
  match sup:
    case True{}:
      M.Suppressed{}
    case False{}:
      match c:
        case Some{+n}:
          spec_checked(U32.is_le(n, k), M.ByCaller{n})
        case None{}:
          match s:
            case None{}:
              spec_checked(U32.is_le(d, k), M.Default{d})
            case Some{+y}:
              spec_checked(U32.is_le(y, k), M.Declared{y})

# The whole policy: metrics.transform agrees with what validation scores with, or refuses.
def spec_resolve(sup: Bool, +c: +Maybe<U32>, t: +Maybe<U32>, +s: +Maybe<U32>, +d: U32, +k: U32) -> M.Out:
  match t:
    case None{}:
      spec_settled(sup, c, s, d, k)
    case Some{+x}:
      match s:
        case None{}:
          spec_agree(U32.is_eq(x, d), spec_settled(sup, c, None{}, d, k))
        case Some{+y}:
          spec_agree(U32.is_eq(x, y), spec_settled(sup, c, Some{y}, d, k))

# The model is the policy, on every input.
law model_is_spec:
  for +sup: Bool
  for +c: +Maybe<U32>
  for +t: +Maybe<U32>
  for +s: +Maybe<U32>
  for +d: U32
  for +k: U32
  {M.resolve(sup, c, t, s, d, k) == spec_resolve(sup, c, t, s, d, k) : M.Out}

# A registered transform declared at validation.scoring.output_transform is the one that
# runs; the schema default never replaces it.
law scoring_declaration_is_applied:
  for +y: U32
  for +d: U32
  for +k: U32
  for h: {U32.is_le(y, k) == True{} : Bool}
  {M.resolve(False{}, None{}, None{}, Some{y}, d, k) == M.Declared{y} : M.Out}

# metrics.transform restating the scoring declaration changes nothing: it runs.
law agreeing_declarations_apply:
  for +x: U32
  for +y: U32
  for +d: U32
  for +k: U32
  for h: {U32.is_eq(x, y) == True{} : Bool}
  for hk: {U32.is_le(y, k) == True{} : Bool}
  {M.resolve(False{}, None{}, Some{x}, Some{y}, d, k) == M.Declared{y} : M.Out}

# metrics.transform naming another transform than the scoring declaration refuses,
# whatever else is declared: neither surface wins.
law disagreeing_declarations_refuse:
  for +sup: Bool
  for +c: +Maybe<U32>
  for +x: U32
  for +y: U32
  for +d: U32
  for +k: U32
  for h: {U32.is_eq(x, y) == False{} : Bool}
  {M.resolve(sup, c, Some{x}, Some{y}, d, k) == M.Disagreed{} : M.Out}

# With the scoring key undeclared, validation scores under the schema default, so
# metrics.transform alone naming anything else refuses too.
law lone_training_declaration_must_name_the_default:
  for +sup: Bool
  for +c: +Maybe<U32>
  for +x: U32
  for +d: U32
  for +k: U32
  for h: {U32.is_eq(x, d) == False{} : Bool}
  {M.resolve(sup, c, Some{x}, None{}, d, k) == M.Disagreed{} : M.Out}

# The schema default runs only when the scoring key is undeclared, with or without a
# metrics.transform that restates it.
law default_only_when_undeclared:
  for +x: U32
  for +d: U32
  for +k: U32
  for h: {U32.is_eq(x, d) == True{} : Bool}
  for hk: {U32.is_le(d, k) == True{} : Bool}
  {[M.resolve(False{}, None{}, None{}, None{}, d, k), M.resolve(False{}, None{}, Some{x}, None{}, d, k)] == [M.Default{d}, M.Default{d}] : List<M.Out>}

# A name outside the registered set refuses on every surface that can supply one.
law unknown_transform_refused:
  for +n: U32
  for +d: U32
  for +k: U32
  for h: {U32.is_le(n, k) == False{} : Bool}
  {[M.resolve(False{}, None{}, None{}, Some{n}, d, k), M.resolve(False{}, Some{n}, None{}, None{}, d, k), M.resolve(False{}, None{}, None{}, None{}, n, k)] == [M.Unknown{}, M.Unknown{}, M.Unknown{}] : List<M.Out>}

# domain: none runs no transform, whatever name is declared or handed in.
law suppression_runs_no_transform:
  for +c: +Maybe<U32>
  for +s: +Maybe<U32>
  for +d: U32
  for +k: U32
  {M.resolve(True{}, c, None{}, s, d, k) == M.Suppressed{} : M.Out}

# A caller that resolves its own registered name runs it in place of the declarations.
law caller_name_is_applied:
  for +n: U32
  for +s: +Maybe<U32>
  for +d: U32
  for +k: U32
  for h: {U32.is_le(n, k) == True{} : Bool}
  {M.resolve(False{}, Some{n}, None{}, s, d, k) == M.ByCaller{n} : M.Out}
