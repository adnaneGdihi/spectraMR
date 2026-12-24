import Base
import ./model.bend as M

# Intent for whether a declared loss entry, in any of the four loss lists, reaches the
# training objective, stated independently of model.bend. What an arm's YAML declares
# is what runs (owner directive 2026-11-18): every declared term with a nonzero weight
# reaches the objective, none is silently dropped, and the audit never reads silence as
# a pass. An entry whose weight-table weight is zero is declared off and judged no
# further. Otherwise a term the strategy computes inline reaches; else it reaches only
# when the strategy folds its list and the registry can build it. A list the strategy
# drops loses the term, and a list whose folding it has not declared leaves the term
# unverified. The witness fails on a lost term; an unverified term is never a pass: it
# warns for a strategy on the legacy baseline and fails for any other. Owned by a human.
#
# Scope: proved of `unreachable_losses` (loss_folding.py) and `ownership_outcome`
# (loss_ownership_checks.py) given their inputs. The differential test feeds them from
# real strategy classes (`declared_inline_losses`, `list_folding`), the live
# `LossRegistry.is_registered` and `build_loss_weight_table`. Not covered: the image
# witness's own reachability (contribute/loss_reachability), and which modules the
# builder puts into `env.losses` per list.

def member(+x: U32, xs: +List<U32>) -> Bool:
  match xs:
    case Nil{}:
      False{}
    case Con{h, t}:
      Bool.or(U32.is_eq(x, h), member(x, t))

def either(b: Bool, +p: M.Verdict, +q: M.Verdict) -> M.Verdict:
  match b:
    case True{}:
      p
    case False{}:
      q

# The decision table read list-first: what each folding state makes of an entry.
def by_list(f: M.Fold, +inline: Bool, +r: Bool) -> M.Verdict:
  match f:
    case M.Folds{}:
      either(Bool.or(inline, r), M.Reaches{}, M.Dropped{})
    case M.Drops{}:
      either(inline, M.Reaches{}, M.Dropped{})
    case M.Unknown{}:
      either(inline, M.Reaches{}, M.Unverified{})

def spec_verdict(e: M.Entry, +inl: +List<U32>) -> M.Verdict:
  match e:
    case M.Entry{_, +c, +r, +f, +on}:
      either(on, by_list(f, member(c, inl), r), M.Off{})

def is_dropped(v: M.Verdict) -> Bool:
  match v:
    case M.Reaches{}:
      False{}
    case M.Dropped{}:
      True{}
    case M.Unverified{}:
      False{}
    case M.Off{}:
      False{}

def is_unverified(v: M.Verdict) -> Bool:
  match v:
    case M.Reaches{}:
      False{}
    case M.Dropped{}:
      False{}
    case M.Unverified{}:
      True{}
    case M.Off{}:
      False{}

def any_dropped(vs: +List<M.Verdict>) -> Bool:
  match vs:
    case Nil{}:
      False{}
    case Con{+h, t}:
      Bool.or(is_dropped(h), any_dropped(t))

def any_unverified(vs: +List<M.Verdict>) -> Bool:
  match vs:
    case Nil{}:
      False{}
    case Con{+h, t}:
      Bool.or(is_unverified(h), any_unverified(t))

def outcome_if(b: Bool, +p: M.Outcome, +q: M.Outcome) -> M.Outcome:
  match b:
    case True{}:
      p
    case False{}:
      q

# The witness fails when anything is lost, otherwise is not a pass when anything is
# unverified, and passes only when every active entry reaches.
def spec_report(+vs: +List<M.Verdict>, +legacy: Bool) -> M.Outcome:
  outcome_if(any_dropped(vs), M.Fails{}, outcome_if(any_unverified(vs), outcome_if(legacy, M.Warns{}, M.Fails{}), M.Passes{}))

def is_pass(o: M.Outcome) -> Bool:
  match o:
    case M.Passes{}:
      True{}
    case M.Warns{}:
      False{}
    case M.Fails{}:
      False{}

# The model classifies every entry exactly as the intent says.
law model_is_spec:
  for +e: M.Entry
  for +inl: +List<U32>
  {M.verdict(e, inl) == spec_verdict(e, inl) : M.Verdict}

# The witness reports exactly the outcome the intent says, for every list of verdicts.
law report_is_spec:
  for +vs: +List<M.Verdict>
  for +legacy: Bool
  {M.report(vs, legacy) == spec_report(vs, legacy) : M.Outcome}

# An entry whose weight is zero is declared off, whatever its list or registration.
law zero_weight_is_off:
  for +i: U32
  for +c: U32
  for +r: Bool
  for +f: M.Fold
  for +inl: +List<U32>
  {M.verdict(M.Entry{i, c, r, f, False{}}, inl) == M.Off{} : M.Verdict}

# An inline term reaches, whatever its list or registration.
law inline_reaches:
  for +i: U32
  for +c: U32
  for +r: Bool
  for +f: M.Fold
  for +inl: +List<U32>
  for h: {member(c, inl) == True{} : Bool}
  {M.verdict(M.Entry{i, c, r, f, True{}}, inl) == M.Reaches{} : M.Verdict}

# A built term on a folded list reaches.
law folded_built_reaches:
  for +i: U32
  for +c: U32
  for +inl: +List<U32>
  {M.verdict(M.Entry{i, c, True{}, M.Folds{}, True{}}, inl) == M.Reaches{} : M.Verdict}

# A non-inline term the registry cannot build is lost even on a folded list.
law folded_unbuildable_is_lost:
  for +i: U32
  for +c: U32
  for +inl: +List<U32>
  for h: {member(c, inl) == False{} : Bool}
  {M.verdict(M.Entry{i, c, False{}, M.Folds{}, True{}}, inl) == M.Dropped{} : M.Verdict}

# A non-inline term on a list the strategy drops is lost.
law dropped_list_loses:
  for +i: U32
  for +c: U32
  for +r: Bool
  for +inl: +List<U32>
  for h: {member(c, inl) == False{} : Bool}
  {M.verdict(M.Entry{i, c, r, M.Drops{}, True{}}, inl) == M.Dropped{} : M.Verdict}

# A non-inline term on an undeclared list is unverified.
law undeclared_is_unverified:
  for +i: U32
  for +c: U32
  for +r: Bool
  for +inl: +List<U32>
  for h: {member(c, inl) == False{} : Bool}
  {M.verdict(M.Entry{i, c, r, M.Unknown{}, True{}}, inl) == M.Unverified{} : M.Verdict}

# A lost term fails the witness, whatever else is declared.
law lost_term_fails:
  for +t: +List<M.Verdict>
  for +legacy: Bool
  {M.report(M.Dropped{} <> t, legacy) == M.Fails{} : M.Outcome}

# Silence is never a pass: an unverified term keeps the witness from passing.
law unverified_is_never_a_pass:
  for +t: +List<M.Verdict>
  for +legacy: Bool
  {is_pass(M.report(M.Unverified{} <> t, legacy)) == False{} : Bool}

# A strategy off the legacy baseline that leaves a term unverified fails.
law unverified_off_baseline_fails:
  for +t: +List<M.Verdict>
  {M.report(M.Unverified{} <> t, False{}) == M.Fails{} : M.Outcome}

# A strategy on the legacy baseline that leaves a term unverified, and loses none, warns.
law unverified_on_baseline_warns:
  for +t: +List<M.Verdict>
  for h: {any_dropped(t) == False{} : Bool}
  {M.report(M.Unverified{} <> t, True{}) == M.Warns{} : M.Outcome}

# A reaching term changes nothing about the verdict.
law reached_changes_nothing:
  for +t: +List<M.Verdict>
  for +legacy: Bool
  {M.report(M.Reaches{} <> t, legacy) == M.report(t, legacy) : M.Outcome}

# A term declared off changes nothing about the verdict.
law off_changes_nothing:
  for +t: +List<M.Verdict>
  for +legacy: Bool
  {M.report(M.Off{} <> t, legacy) == M.report(t, legacy) : M.Outcome}
