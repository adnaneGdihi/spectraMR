import Base
import ./model.bend as M

# Intent. `optimization.optimizer.weight_decay_exclude` does what its schema description
# declares, and nothing else (a run does what its YAML declares: constitution Article 1,
# adopted 2026-11-20; non-negotiable 8, a knob is read, validated and stamped). Each
# declared category's parameters train at weight_decay 0; a parameter goes to the first
# DECLARED category that fits, in the order gamma, position, bias, norm, so an undeclared
# category never takes a parameter and declaring a subset never loses one a skipped
# category would have taken; position covers pos/position name tokens, mask tokens and a
# module class declaring weight_decay_category "position"; norm covers norm-layer
# parameters and other non-bias 1-D parameters, recorded apart as norm_layer and one_dim.
# An illegal class category raises (non-negotiable 3); categories matching no trainable
# parameter raise, since the knob would change nothing (non-negotiable 8, pitfall 15).
# Each optimizer group is split into its decayed part and a weight_decay 0 sibling that
# keeps the group's other keys, so per-group learning rates survive. The knob's meaning
# is its schema description (optimization.py, `weight_decay_exclude`, commits 34f18561ad,
# 2327884500, 91e8464de0, a865bb2fcd, 2026-11-16/17); the owner ratifies that description
# as the intent by signing this file. Owned by a human.
#
# Scope: proved of the per-visit decision and the first-classifying-visit fold of
# `classify_parameters`, the nothing-matched refusal and the per-group split of
# `apply_weight_decay_exclusion`, both in
# src/spectramr/infrastructure/training/weight_decay_exclusion.py, given their inputs.
# The differential (test_bend_param_groups.py, test_bend_param_groups_split.py) supplies
# from live code the production `_tokens` of each leaf, `isinstance(module, _NORM_TYPES)`,
# `attention_gammas`, numel, ndim, requires_grad and the class `weight_decay_category`,
# on two small modules for 16 category subsets, and 60 group splits. Not covered: the
# completeness of `_NORM_TYPES` and of `attention_gammas`; that a class category claims
# only its direct parameters (Python passes recurse=False); the model.modules() visit
# order; the provenance record's numel counts; the call in `optimizer_resolution.py` and
# the zero-decay refusal at resolution; the discriminator optimizer.

# --- spec defs, independent of model.bend -----------------------------------------------

def spec_str_eq(a: +List<U32>, b: +List<U32>) -> Bool:
  match a:
    case Nil{}:
      match b:
        case Nil{}:
          True{}
        case Con{+h2, +t2}:
          False{}
    case Con{+h, +t}:
      match b:
        case Nil{}:
          False{}
        case Con{+h2, +t2}:
          Bool.and(U32.is_eq(h, h2), spec_str_eq(t, t2))

# A name token fits only when it equals the word exactly.
def spec_has(toks: +List<+List<U32>>, +w: +List<U32>) -> Bool:
  match toks:
    case Nil{}:
      False{}
    case Con{+h, +t}:
      Bool.or(spec_str_eq(h, w), spec_has(t, w))

def spec_cat_eq(a: M.Cat, b: M.Cat) -> Bool:
  match a:
    case M.Gamma{}:
      match b:
        case M.Gamma{}:
          True{}
        case M.Position{}:
          False{}
        case M.Bias{}:
          False{}
        case M.Norm{}:
          False{}
    case M.Position{}:
      match b:
        case M.Gamma{}:
          False{}
        case M.Position{}:
          True{}
        case M.Bias{}:
          False{}
        case M.Norm{}:
          False{}
    case M.Bias{}:
      match b:
        case M.Gamma{}:
          False{}
        case M.Position{}:
          False{}
        case M.Bias{}:
          True{}
        case M.Norm{}:
          False{}
    case M.Norm{}:
      match b:
        case M.Gamma{}:
          False{}
        case M.Position{}:
          False{}
        case M.Bias{}:
          False{}
        case M.Norm{}:
          True{}

# The module class declares category c for its parameters.
def spec_is(d: M.Decl, c: M.Cat) -> Bool:
  match d:
    case M.Undeclared{}:
      False{}
    case M.Invalid{}:
      False{}
    case M.Declares{e}:
      spec_cat_eq(e, c)

# Norm is reported as norm_layer for a torch norm layer, one_dim otherwise.
def spec_norm_label(isn: Bool) -> M.Label:
  match isn:
    case True{}:
      M.LNormLayer{}
    case False{}:
      M.LOneDim{}

def spec_cat_label(c: M.Cat, isn: Bool) -> M.Label:
  match c:
    case M.Gamma{}:
      M.LGamma{}
    case M.Position{}:
      M.LPosition{}
    case M.Bias{}:
      M.LBias{}
    case M.Norm{}:
      spec_norm_label(isn)

# The first declared category that fits, in the order gamma, position, bias, norm.
def spec_decide(+gfit: Bool, +pfit: Bool, +bfit: Bool, +isn: Bool, +nd1: Bool, +d: M.Decl, +cg: Bool, +cp: Bool, +cb: Bool, +cn: Bool) -> M.Label:
  Bool.pick(M.Label, Bool.and(cg, Bool.or(gfit, spec_is(d, M.Gamma{}))), M.LGamma{}, Bool.pick(M.Label, Bool.and(cp, Bool.or(pfit, spec_is(d, M.Position{}))), M.LPosition{}, Bool.pick(M.Label, Bool.and(cb, Bool.or(bfit, spec_is(d, M.Bias{}))), M.LBias{}, Bool.pick(M.Label, Bool.and(cn, Bool.or(Bool.or(isn, Bool.and(nd1, Bool.not(bfit))), spec_is(d, M.Norm{}))), Bool.pick(M.Label, isn, M.LNormLayer{}, M.LOneDim{}), M.Unclassified{}))))

# Some declared category fits the parameter.
def spec_some_fits(+gfit: Bool, +pfit: Bool, +bfit: Bool, +isn: Bool, +nd1: Bool, +d: M.Decl, +cg: Bool, +cp: Bool, +cb: Bool, +cn: Bool) -> Bool:
  Bool.or(Bool.and(cg, Bool.or(gfit, spec_is(d, M.Gamma{}))), Bool.or(Bool.and(cp, Bool.or(pfit, spec_is(d, M.Position{}))), Bool.or(Bool.and(cb, Bool.or(bfit, spec_is(d, M.Bias{}))), Bool.or(Bool.and(cn, Bool.or(Bool.or(isn, Bool.and(nd1, Bool.not(bfit))), spec_is(d, M.Norm{}))), False{}))))

def spec_classified(l: M.Label) -> Bool:
  match l:
    case M.Unclassified{}:
      False{}
    case M.Refused{}:
      False{}
    case M.LGamma{}:
      True{}
    case M.LPosition{}:
      True{}
    case M.LBias{}:
      True{}
    case M.LNormLayer{}:
      True{}
    case M.LOneDim{}:
      True{}

# A label is admissible when its category is declared; no label is always admissible.
def spec_label_declared(l: M.Label, +cg: Bool, +cp: Bool, +cb: Bool, +cn: Bool) -> Bool:
  match l:
    case M.Unclassified{}:
      True{}
    case M.Refused{}:
      True{}
    case M.LGamma{}:
      cg
    case M.LPosition{}:
      cp
    case M.LBias{}:
      cb
    case M.LNormLayer{}:
      cn
    case M.LOneDim{}:
      cn

def spec_count_if(b: Bool, +n: Nat) -> Nat:
  match b:
    case True{}:
      1n+n
    case False{}:
      n

# The recorded entries that carry a category label.
def spec_len(es: +List<M.Tagged>) -> Nat:
  match es:
    case Nil{}:
      0n
    case Con{+h, +t}:
      match h:
        case M.Tagged{+p, +l}:
          spec_count_if(spec_classified(l), spec_len(t))

def spec_entry_count(o: M.Out) -> Nat:
  match o:
    case M.Raised{}:
      0n
    case M.Entries{es}:
      spec_len(es)

def spec_ids(ps: +List<M.P>) -> +List<Nat>:
  match ps:
    case Nil{}:
      []
    case Con{+h, +t}:
      match h:
        case M.P{+i, +e}:
          Con{i, spec_ids(t)}

# The parameters that keep their decay.
def spec_decayed(ps: +List<M.P>) -> +List<Nat>:
  match ps:
    case Nil{}:
      []
    case Con{+h, +t}:
      match h:
        case M.P{+i, e}:
          match e:
            case True{}:
              spec_decayed(t)
            case False{}:
              Con{i, spec_decayed(t)}

# The parameters a declared category takes out of decay.
def spec_excluded(ps: +List<M.P>) -> +List<Nat>:
  match ps:
    case Nil{}:
      []
    case Con{+h, +t}:
      match h:
        case M.P{+i, e}:
          match e:
            case True{}:
              Con{i, spec_excluded(t)}
            case False{}:
              spec_excluded(t)

# A group with nothing excluded stays whole; otherwise its decayed part (when non-empty)
# keeps the group, and the excluded part is a sibling with the same keys at decay 0.
def spec_partition(ex: +List<Nat>, dec: +List<Nat>, +keys: +List<U32>, +every: +List<Nat>) -> +List<M.Group>:
  match ex:
    case Nil{}:
      [M.Group{keys, M.Kept{}, every}]
    case Con{+h, +t}:
      match dec:
        case Nil{}:
          [M.Group{keys, M.Zeroed{}, Con{h, t}}]
        case Con{+h2, +t2}:
          [M.Group{keys, M.Kept{}, Con{h2, t2}}, M.Group{keys, M.Zeroed{}, Con{h, t}}]

# --- laws ---------------------------------------------------------------------------------

# Rationale: the refinement law; the per-visit decision is the declared-first-fit rule.
law model_is_spec:
  for +gfit: Bool
  for +pfit: Bool
  for +bfit: Bool
  for +isn: Bool
  for +nd1: Bool
  for +d: M.Decl
  for +cg: Bool
  for +cp: Bool
  for +cb: Bool
  for +cn: Bool
  {M.decide(gfit, pfit, bfit, isn, nd1, d, cg, cp, cb, cn) == spec_decide(gfit, pfit, bfit, isn, nd1, d, cg, cp, cb, cn) : M.Label}

# Rationale: position is a pos or position name token or a mask_token leaf (schema description).
law position_fit_is_an_exact_token:
  for +toks: +List<+List<U32>>
  for +leaf: +List<U32>
  {M.pos_fit(toks, leaf) == Bool.or(spec_has(toks, [112, 111, 115]), Bool.or(spec_has(toks, [112, 111, 115, 105, 116, 105, 111, 110]), spec_str_eq(leaf, [109, 97, 115, 107, 95, 116, 111, 107, 101, 110]))) : Bool}

# Rationale: bias is a bias name token (schema description).
law bias_fit_is_an_exact_token:
  for +toks: +List<+List<U32>>
  {M.bias_fit(toks) == spec_has(toks, [98, 105, 97, 115]) : Bool}

# Rationale: tokens match whole; posterior, positional, biases, normal name no category.
law lookalike_names_fit_nothing:
  {Bool.or(M.pos_fit([[112, 111, 115, 116, 101, 114, 105, 111, 114], [112, 111, 115, 105, 116, 105, 111, 110, 97, 108], [98, 105, 97, 115, 101, 115], [110, 111, 114, 109, 97, 108]], [112, 111, 115, 105, 116, 105, 111, 110, 97, 108]), M.bias_fit([[112, 111, 115, 116, 101, 114, 105, 111, 114], [112, 111, 115, 105, 116, 105, 111, 110, 97, 108], [98, 105, 97, 115, 101, 115], [110, 111, 114, 109, 97, 108]])) == False{} : Bool}

# Rationale: relative_position_bias_table is a position table; position precedes bias.
law relative_position_bias_table_is_position:
  {M.visit(True{}, False{}, False{}, [[114, 101, 108, 97, 116, 105, 118, 101], [112, 111, 115, 105, 116, 105, 111, 110], [98, 105, 97, 115], [116, 97, 98, 108, 101]], [114, 101, 108, 97, 116, 105, 118, 101, 95, 112, 111, 115, 105, 116, 105, 111, 110, 95, 98, 105, 97, 115, 95, 116, 97, 98, 108, 101], False{}, False{}, M.Undeclared{}, True{}, True{}, True{}, True{}) == M.LPosition{} : M.Label}

# Rationale: norm is decided by module type and dimension, never by a parameter's name.
law a_name_never_makes_norm:
  for +toks: +List<+List<U32>>
  for +leaf: +List<U32>
  {M.visit(True{}, False{}, False{}, toks, leaf, False{}, False{}, M.Undeclared{}, False{}, False{}, False{}, True{}) == M.Unclassified{} : M.Label}

# Rationale: gamma is first in the declared precedence order.
law gamma_comes_first:
  for +pfit: Bool
  for +bfit: Bool
  for +isn: Bool
  for +nd1: Bool
  for +d: M.Decl
  for +cp: Bool
  for +cb: Bool
  for +cn: Bool
  {M.decide(True{}, pfit, bfit, isn, nd1, d, True{}, cp, cb, cn) == M.LGamma{} : M.Label}

# Rationale: position precedes bias and norm whenever gamma is not declared.
law position_comes_before_bias_and_norm:
  for +gfit: Bool
  for +bfit: Bool
  for +isn: Bool
  for +nd1: Bool
  for +d: M.Decl
  for +cb: Bool
  for +cn: Bool
  {M.decide(gfit, True{}, bfit, isn, nd1, d, False{}, True{}, cb, cn) == M.LPosition{} : M.Label}

# Rationale: bias precedes norm whenever gamma and position are not declared.
law bias_comes_before_norm:
  for +gfit: Bool
  for +pfit: Bool
  for +isn: Bool
  for +nd1: Bool
  for +d: M.Decl
  for +cn: Bool
  {M.decide(gfit, pfit, True{}, isn, nd1, d, False{}, False{}, True{}, cn) == M.LBias{} : M.Label}

# Rationale: provenance counts norm-layer parameters apart from other 1-D content.
law norm_is_reported_by_module_type:
  for +isn: Bool
  {M.decide(False{}, False{}, False{}, isn, True{}, M.Undeclared{}, False{}, False{}, False{}, True{}) == spec_norm_label(isn) : M.Label}

# Rationale: a module class naming an unknown category raises (non-negotiable 3).
law invalid_class_category_refused:
  for +req: Bool
  for +gid: Bool
  for +one: Bool
  for +toks: +List<+List<U32>>
  for +leaf: +List<U32>
  for +isn: Bool
  for +nd1: Bool
  for +cg: Bool
  for +cp: Bool
  for +cb: Bool
  for +cn: Bool
  {M.visit(req, gid, one, toks, leaf, isn, nd1, M.Invalid{}, cg, cp, cb, cn) == M.Refused{} : M.Label}

# Rationale: a frozen parameter never counts as a match, so it cannot hide an inert knob (pitfall 15).
law frozen_parameter_unclassified:
  for +c: M.Cat
  for +gid: Bool
  for +one: Bool
  for +toks: +List<+List<U32>>
  for +leaf: +List<U32>
  for +isn: Bool
  for +nd1: Bool
  {M.visit(False{}, gid, one, toks, leaf, isn, nd1, M.Declares{c}, True{}, True{}, True{}, True{}) == M.Unclassified{} : M.Label}

# Rationale: the refusal of an illegal class category reaches the caller (non-negotiable 3).
law refused_visit_raises:
  for +p: Nat
  for +t: +List<M.Tagged>
  for +found: +List<Nat>
  {M.collect(M.Tagged{p, M.Refused{}} <> t, found) == M.Raised{} : M.Out}

# Rationale: categories matching no trainable parameter raise; the knob would change nothing (pitfall 15).
law nothing_matched_is_rejected:
  {M.verdict(M.collect([M.Tagged{0n, M.Unclassified{}}], [])) == M.Rejected{} : M.Verdict}

# Rationale: a class declaring a category claims its parameters for it (schema description).
law declared_class_category_claims:
  for +c: M.Cat
  {M.decide(False{}, False{}, False{}, False{}, False{}, M.Declares{c}, True{}, True{}, True{}, True{}) == spec_cat_label(c, False{}) : M.Label}

# Rationale: a parameter is recorded once, and an unclassified visit does not claim it.
# It does not fix WHICH classifying visit's label is kept: the owner has stated no intent
# for that (the model keeps the first in model.modules() order).
law first_classifying_visit_wins:
  for +a: M.Cat
  for +b: M.Cat
  {spec_entry_count(M.collect([M.Tagged{0n, M.Unclassified{}}, M.Tagged{0n, spec_cat_label(a, False{})}, M.Tagged{0n, spec_cat_label(b, False{})}], [])) == 1n : Nat}

# Rationale: an undeclared category never takes a parameter (commit 2327884500's defect).
law undeclared_category_never_assigned:
  for +cg: Bool
  for +cp: Bool
  for +cb: Bool
  for +cn: Bool
  for +d: M.Decl
  for +gfit: Bool
  for +pfit: Bool
  for +bfit: Bool
  for +isn: Bool
  for +nd1: Bool
  {spec_label_declared(M.decide(gfit, pfit, bfit, isn, nd1, d, cg, cp, cb, cn), cg, cp, cb, cn) == True{} : Bool}

# Rationale: declaring a subset never loses a parameter some declared category fits.
law a_fitting_declared_category_is_assigned:
  for +cg: Bool
  for +cp: Bool
  for +cb: Bool
  for +cn: Bool
  for +d: M.Decl
  for +gfit: Bool
  for +pfit: Bool
  for +bfit: Bool
  for +isn: Bool
  for +nd1: Bool
  {Bool.or(Bool.not(spec_some_fits(gfit, pfit, bfit, isn, nd1, d, cg, cp, cb, cn)), spec_classified(M.decide(gfit, pfit, bfit, isn, nd1, d, cg, cp, cb, cn))) == True{} : Bool}

# Rationale: a group already at weight_decay 0 is left whole with every parameter.
law zero_decay_group_left_whole:
  for +keys: +List<U32>
  for +ps: +List<M.P>
  {M.split(True{}, keys, ps) == [M.Group{keys, M.Kept{}, spec_ids(ps)}] : +List<M.Group>}

# Rationale: each group splits into its decayed part and a decay-0 sibling with the same keys.
law split_partitions_the_group:
  for +keys: +List<U32>
  for +ps: +List<M.P>
  {M.split(False{}, keys, ps) == spec_partition(spec_excluded(ps), spec_decayed(ps), keys, spec_ids(ps)) : +List<M.Group>}
