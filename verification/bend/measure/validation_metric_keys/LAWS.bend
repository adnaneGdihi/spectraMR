import Base
import ./model.bend as M

# Intent: a validation pass emits exactly the metric set the arm declares, under the keys the
# monitor resolves, and a monitor reads only the key it names (owner-approved plan Phase 3
# "B2", 2026-11-21; settled definition 1 of 2026-11-18, "metrics.compute is the whole metric
# set"; one name per class, 2026-11-18; non-negotiable 3). Each declared metric is emitted
# once as its bare key when the strategy does not emit rungs, and once per declared rung plus
# its cascade mean when it does, never bare; no metric outside the declared set is emitted. A
# monitor resolves exactly when the key it names is emitted, the `val_` prefix being a
# namespace and nothing more; a monitor never resolves to a key other than the one it names,
# so a bare name never reads a rung and a rung name never reads the bare key. Owned by a
# human.
#
# Scope: proved of `metric_keys.early_stop_monitor_candidates` read first-hit as
# `resolve_metric_key` (infrastructure/services/metric_keys.py), over the registry-metric keys
# a pass emits, given `validation_metric_set(config, cls).registry`
# (strategies/mixins/validation_metric_set.py), `cls.validation_emits_rung_keys_only(config)`
# (strategies/base.py and its overrides) and `resolve_cascade_levels(config.validation)`
# (core/cascade_levels.py). The differential test supplies those three facts from live code
# for every class in TrainingStrategyFactory.STRATEGY_CLASS_PATHS over a finite set of
# declared configs, renders the emitted keys as `[val_]<m>`, `[val_]<m>_<R>x` and
# `[val_]<m>_mean`, and compares the live resolver with the model. The audit resolves a
# monitor through the same `resolve_metric_key` over `emitted_validation_keys`
# (validation_metric_checks.py), so it is no second owner, and the shared
# ModelValidationMixin.validation_step no longer writes an inline `val_psnr`/`val_mse` when
# the metrics computer raises (dc948468df). NOT covered: the key spelling is not read off an
# executed validation_step, so a strategy whose own validation_step writes another set (see
# the census in the B2 report) is not shown to emit what the model emits;
# diagnostic keys (`val_zf_*`, `_vs_zf_mean`, ensemble and gate keys), held-out
# (`_heldout_<R>x`) and `_mean_partial` keys; the universal `val_loss`/`loss` keys, which
# both default validation paths write whatever the metric set (d1d4ec250a), and their
# loss-family aliases.

def keys_bare(+p: Bool, ds: +List<U32>) -> +List<M.Name>:
  match ds:
    case Nil{}:
      []
    case Con{+h, +t}:
      M.Name{p, h, M.Bare{}} <> keys_bare(p, t)

def rung_keys(+p: Bool, +m: U32, ls: +List<U32>, +rest: +List<M.Name>) -> +List<M.Name>:
  match ls:
    case Nil{}:
      rest
    case Con{+h, +t}:
      M.Name{p, m, M.Rung{h}} <> rung_keys(p, m, t, rest)

# A metric's ladder: one key per rung, then the cascade mean; an empty ladder writes nothing.
def metric_ladder(+p: Bool, +m: U32, ls: +List<U32>, +rest: +List<M.Name>) -> +List<M.Name>:
  match ls:
    case Nil{}:
      rest
    case Con{+h, +t}:
      rung_keys(p, m, h <> t, M.Name{p, m, M.Mean{}} <> rest)

def keys_ladder(+p: Bool, ds: +List<U32>, +ls: +List<U32>) -> +List<M.Name>:
  match ds:
    case Nil{}:
      []
    case Con{+h, +t}:
      metric_ladder(p, h, ls, keys_ladder(p, t, ls))

def spec_emit(+ds: +List<U32>, rungs: Bool, +p: Bool, +ls: +List<U32>) -> +List<M.Name>:
  match rungs:
    case False{}:
      keys_bare(p, ds)
    case True{}:
      keys_ladder(p, ds, ls)

def same_bool(a: Bool, b: Bool) -> Bool:
  match a:
    case True{}:
      b
    case False{}:
      Bool.not(b)

def same_form(a: M.Form, b: M.Form) -> Bool:
  match a:
    case M.Bare{}:
      match b:
        case M.Bare{}:
          True{}
        case M.Rung{_}:
          False{}
        case M.Mean{}:
          False{}
    case M.Rung{+r}:
      match b:
        case M.Bare{}:
          False{}
        case M.Rung{+s}:
          U32.is_eq(r, s)
        case M.Mean{}:
          False{}
    case M.Mean{}:
      match b:
        case M.Bare{}:
          False{}
        case M.Rung{_}:
          False{}
        case M.Mean{}:
          True{}

# The exact spelling, `val_` included.
def same_name(a: M.Name, b: M.Name) -> Bool:
  match a:
    case M.Name{+p, +m, +f}:
      match b:
        case M.Name{+q, +n, +g}:
          Bool.and(same_bool(p, q), Bool.and(U32.is_eq(m, n), same_form(f, g)))

def emitted(+n: M.Name, es: +List<M.Name>) -> Bool:
  match es:
    case Nil{}:
      False{}
    case Con{+h, +t}:
      Bool.or(same_name(n, h), emitted(n, t))

# The key a name names, `val_` being a namespace only.
def same_key(+m: U32, +f: M.Form, n: M.Name) -> Bool:
  match n:
    case M.Name{_, +k, +g}:
      Bool.and(U32.is_eq(m, k), same_form(f, g))

def key_emitted(+m: U32, +f: M.Form, es: +List<M.Name>) -> Bool:
  match es:
    case Nil{}:
      False{}
    case Con{+h, +t}:
      Bool.or(same_key(m, f, h), key_emitted(m, f, t))

def found(h: M.Hit) -> Bool:
  match h:
    case M.Found{_}:
      True{}
    case M.Missing{}:
      False{}

# A hit reads the key (m, f), or nothing.
def reads_only(+m: U32, +f: M.Form, h: M.Hit) -> Bool:
  match h:
    case M.Found{+n}:
      same_key(m, f, n)
    case M.Missing{}:
      True{}

def reads_rung(h: M.Hit) -> Bool:
  match h:
    case M.Found{+n}:
      match n:
        case M.Name{_, _, +f}:
          match f:
            case M.Bare{}:
              False{}
            case M.Rung{_}:
              True{}
            case M.Mean{}:
              False{}
    case M.Missing{}:
      False{}

# The emitted keys are exactly what the intent says, for every arm.
law model_is_spec:
  for +ds: +List<U32>
  for rungs: Bool
  for +p: Bool
  for +ls: +List<U32>
  {M.emit(ds, rungs, p, ls) == spec_emit(ds, rungs, p, ls) : +List<M.Name>}

# A strategy that does not emit rungs writes each declared metric once, bare, and nothing else.
law no_rungs_emits_each_declared_metric_bare:
  for +ds: +List<U32>
  for +p: Bool
  for +ls: +List<U32>
  {M.emit(ds, False{}, p, ls) == keys_bare(p, ds) : +List<M.Name>}

# A strategy that emits rungs writes each declared metric once per rung plus its cascade
# mean, never bare, and nothing else.
law rungs_emit_the_declared_ladder_only:
  for +ds: +List<U32>
  for +p: Bool
  for +ls: +List<U32>
  {M.emit(ds, True{}, p, ls) == keys_ladder(p, ds, ls) : +List<M.Name>}

# No silent alias: a bare monitor never reads a rung key.
law bare_monitor_never_reads_a_rung:
  for +p: Bool
  for +m: U32
  for +es: +List<M.Name>
  {reads_rung(M.resolve(M.Name{p, m, M.Bare{}}, es)) == False{} : Bool}

# A monitor whose exact spelling is emitted reads that key.
law emitted_monitor_reads_itself:
  for +mon: M.Name
  for +es: +List<M.Name>
  for he: {emitted(mon, es) == True{} : Bool}
  {M.resolve(mon, es) == M.Found{mon} : M.Hit}

# `val_` is a namespace: `val_<k>` reads `<k>` when only `<k>` is emitted.
law val_prefix_is_a_namespace:
  for +m: U32
  for +f: M.Form
  for +es: +List<M.Name>
  for hp: {emitted(M.Name{True{}, m, f}, es) == False{} : Bool}
  for hu: {emitted(M.Name{False{}, m, f}, es) == True{} : Bool}
  {M.resolve(M.Name{True{}, m, f}, es) == M.Found{M.Name{False{}, m, f}} : M.Hit}

# A monitor never reads a key other than the one it names.
law monitor_reads_only_its_own_key:
  for +p: Bool
  for +m: U32
  for +f: M.Form
  for +es: +List<M.Name>
  {reads_only(m, f, M.resolve(M.Name{p, m, f}, es)) == True{} : Bool}

# A monitor resolves exactly when the key it names is emitted, in either namespace.
law monitor_resolves_iff_its_key_is_emitted:
  for +p: Bool
  for +m: U32
  for +f: M.Form
  for +es: +List<M.Name>
  {found(M.resolve(M.Name{p, m, f}, es)) == key_emitted(m, f, es) : Bool}
