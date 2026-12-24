import Base
import ./model.bend as M

# Intent: an arm is in the k-space filling cohort exactly when it declares
# workflow.cohort: kspace_filling. Nothing else about the arm decides it: not its model type,
# not its dataset, not its YAML path, not whether it is a raw YAML dict, a settings object or
# one with enum leaves; a missing workflow block or key, and any other value or near miss
# (another case, a longer or shorter spelling), are not membership. A declared cohort on a
# model type other than kspace_cold_diffusion is refused at load, an unknown cohort value is
# refused at load, and an arm that declares no cohort is admitted whatever its model type.
# A member that declares a retired metric (kspace_error) on metrics.compute, on
# validation.scoring.compute (a dict form counts only the entries that are on), or through the
# legacy compute_kspace_error flag while metrics.compute is empty is refused, whatever the case
# of the name; an arm outside the cohort keeps kspace_error (owner decisions of 2026-11-22 on
# #4090 for the refusal, and of 2026-11-26 for membership by declaration; replaces the rule
# that every kspace_cold_diffusion arm is a member).
# Owned by a human.
#
# Scope: proved of `is_kspace_filling_cohort` (infrastructure/validation/cohort_scope.py), of
# `cohort_metric_refusal` (infrastructure/training/strategies/mixins/validation_metric_set.py)
# with `retired_metric_refusal` (core/metrics/retired_names.py), and of the load-time rules
# `TrainingSettings._declared_cohort_needs_its_model` (config/settings.py) and the `Cohort`
# enum on `WorkflowConfigSchema.cohort` (config/schemas/workflow.py), and bound by the
# differential test to all of them. Python supplies each fact classified, and the live
# vocabulary: the KSPACE_FILLING_COHORT table, the Cohort enum and COHORT_RETIRED_METRICS.
# The declaration states each read form can carry are the ones the differential runs: a raw
# dict carries every state; an attribute tree with plain leaves carries every state; a settings
# object (enum leaves) carries only the cohort's value, no key or no block, because the enum
# refuses any other value at load, which the load laws state. The refusal is covered for
# settings objects only: it reads attributes, so a raw dict is never refused (a strict xfail in
# test_bend_cohort_scope.py). NOT covered: the other behaviours the predicate gates (the
# calibration-region rule, the witness checks, the generator's reverse operators), the wording
# of any refusal, the provenance stamp, and the 51 kspace_cold_diffusion arms of the corpus
# that do not declare the cohort (checked by one corpus test, not proved), and a loaded
# model with no model type (a settings object always carries one).

def spec_exact(f: M.Fact) -> Bool:
  match f:
    case M.Exact{}:
      True{}
    case M.Near{}:
      False{}
    case M.Other{}:
      False{}
    case M.Missing{}:
      False{}

def spec_not(a: Bool) -> Bool:
  match a:
    case True{}:
      False{}
    case False{}:
      True{}

def spec_and(a: Bool, +b: Bool) -> Bool:
  match a:
    case True{}:
      b
    case False{}:
      False{}

def spec_or(a: Bool, +b: Bool) -> Bool:
  match a:
    case True{}:
      True{}
    case False{}:
      b

# The cohort is the declaration alone: exactly the cohort's value is membership.
def spec_declared(d: M.Decl) -> Bool:
  match d:
    case M.Declared{}:
      True{}
    case M.Wrong{}:
      False{}
    case M.NoKey{}:
      False{}
    case M.NoBlock{}:
      False{}

# metrics.compute names a retired metric; the legacy flag counts only when it is empty.
def spec_compute(c: M.Compute, legacy: Bool) -> Bool:
  match c:
    case M.CNone{}:
      legacy
    case M.CRetired{}:
      True{}
    case M.CClean{}:
      False{}

# validation.scoring.compute names a retired metric that is on.
def spec_scoring(s: M.Scoring) -> Bool:
  match s:
    case M.SNone{}:
      False{}
    case M.SRetired{}:
      True{}
    case M.SOff{}:
      False{}
    case M.SClean{}:
      False{}

def spec_refuses(d: M.Decl, c: M.Compute, legacy: Bool, k: M.Scoring) -> Bool:
  spec_and(spec_declared(d), spec_or(spec_compute(c, legacy), spec_scoring(k)))

# Loading is refused for an unknown value (the Cohort enum), and for a declared cohort on a
# model type other than the cohort's; never for an undeclared cohort.
def spec_load_refuses(d: M.Decl, x: M.Fact) -> Bool:
  match d:
    case M.Declared{}:
      spec_not(spec_exact(x))
    case M.Wrong{}:
      True{}
    case M.NoKey{}:
      False{}
    case M.NoBlock{}:
      False{}

# Membership is exactly the declaration of the cohort's value.
law member_iff_the_cohort_is_declared:
  for f: M.Form
  for d: M.Decl
  for s: M.Fact
  for x: M.Fact
  {M.member(f, d, s, x) == spec_declared(d) : Bool}

# Two configs that differ only in the model type decide alike.
law the_model_type_does_not_matter:
  for f: M.Form
  for d: M.Decl
  for s: M.Fact
  for x: M.Fact
  for y: M.Fact
  {M.member(f, d, s, x) == M.member(f, d, s, y) : Bool}

# Two configs that differ only in the dataset type decide alike.
law the_dataset_does_not_matter:
  for f: M.Form
  for d: M.Decl
  for s: M.Fact
  for x: M.Fact
  for t: M.Fact
  {M.member(f, d, s, x) == M.member(f, d, t, x) : Bool}

# A raw dict, a settings object and one with enum leaves decide alike.
law the_form_does_not_matter:
  for f: M.Form
  for g: M.Form
  for d: M.Decl
  for s: M.Fact
  for x: M.Fact
  {M.member(f, d, s, x) == M.member(g, d, s, x) : Bool}

# No workflow block, or a block with no cohort key, is not membership, whatever the model.
law a_missing_declaration_is_not_a_member:
  for f: M.Form
  for s: M.Fact
  for x: M.Fact
  {spec_or(M.member(f, M.NoKey{}, s, x), M.member(f, M.NoBlock{}, s, x)) == False{} : Bool}

# Another value or a near miss is not membership, whatever the model.
law a_wrong_value_is_not_a_member:
  for f: M.Form
  for s: M.Fact
  for x: M.Fact
  {M.member(f, M.Wrong{}, s, x) == False{} : Bool}

# A declared retired metric is refused exactly for a member, whatever the dataset and model.
law a_retired_metric_is_refused_only_for_a_member:
  for f: M.Form
  for d: M.Decl
  for s: M.Fact
  for x: M.Fact
  {M.refuses(f, d, s, x, M.CRetired{}, False{}, M.SNone{}) == spec_declared(d) : Bool}

# The refusal reads neither the model type nor the dataset.
law the_refusal_ignores_the_model_type_and_dataset:
  for f: M.Form
  for d: M.Decl
  for s: M.Fact
  for x: M.Fact
  for t: M.Fact
  for y: M.Fact
  {M.refuses(f, d, s, x, M.CRetired{}, False{}, M.SNone{}) == M.refuses(f, d, t, y, M.CRetired{}, False{}, M.SNone{}) : Bool}

# With nothing on the scoring surface, metrics.compute and the legacy flag decide.
law compute_declaration_decides:
  for f: M.Form
  for c: M.Compute
  for l: Bool
  {M.refuses(f, M.Declared{}, M.Other{}, M.Exact{}, c, l, M.SNone{}) == spec_compute(c, l) : Bool}

# With a clean metrics.compute, validation.scoring.compute alone decides: a retired name
# that a dict form switches off is not declared, and the legacy flag is ignored.
law scoring_declaration_decides:
  for f: M.Form
  for l: Bool
  for k: M.Scoring
  {M.refuses(f, M.Declared{}, M.Other{}, M.Exact{}, M.CClean{}, l, k) == spec_scoring(k) : Bool}

# The model is the policy, on every input.
law model_is_spec:
  for f: M.Form
  for d: M.Decl
  for s: M.Fact
  for x: M.Fact
  for c: M.Compute
  for l: Bool
  for k: M.Scoring
  {M.refuses(f, d, s, x, c, l, k) == spec_refuses(d, c, l, k) : Bool}

# An unknown cohort value is refused at load, whatever the model type.
law a_wrong_value_is_refused_at_load:
  for x: M.Fact
  {M.load_refuses(M.Wrong{}, x) == True{} : Bool}

# A declared cohort is admitted exactly on the cohort's model type.
law a_declared_cohort_is_admitted_only_on_its_model_type:
  for x: M.Fact
  {M.load_refuses(M.Declared{}, x) == spec_not(spec_exact(x)) : Bool}

# No declaration is admitted whatever the model type: there is no converse rule.
law no_declaration_is_admitted_whatever_the_model_type:
  for x: M.Fact
  {spec_or(M.load_refuses(M.NoKey{}, x), M.load_refuses(M.NoBlock{}, x)) == False{} : Bool}

# The load model is the policy, on every input.
law load_decision_is_spec:
  for d: M.Decl
  for x: M.Fact
  {M.load_refuses(d, x) == spec_load_refuses(d, x) : Bool}
