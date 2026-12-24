import Base
import ./model.bend as M

# Intent: a retired config key never changes what a run does without saying so (owner
# directive 2026-11-18 "one name per class"; non-negotiables 1 and 3; constitution
# Articles 6 and 8). A key the tables do not retire is left exactly as authored; it is never
# refused or rewritten. A key retired with posture raise, removed outright, or drained
# (a drained fold record is a raise record) always refuses. A key retired with posture
# fold is moved to its canonical path with its value unchanged, except by the negation its
# record declares, and a negating record accepts only a bool. A fold never overwrites a
# canonical key the author declared: the same value drops the legacy spelling, a different
# value refuses, and a canonical path that runs through something that is not a block
# refuses. Folding what a fold produced changes nothing. Owned by a human.
#
# Scope: proved of the per-key decision of reject_renamed_keys and fold_renamed_keys
# (config/schemas/renames.py) over the RENAMES table, and of the raise table that
# reject_renamed_keys also reads from REMOVALS (config/schemas/removals.py). The
# differential (tests/verification/bend/test_bend_config_renames.py) calls both builders on
# plain dicts for every record of the live tables (class from the record's own posture and
# from _DRAINED), generating one input per case class (key absent, canonical absent / equal
# / different / through a non-block, bool and non-bool values, a decoy key), and reads the
# outcome off the returned mapping and the raised message. The second pass of the idempotence
# law is run on the returned mapping and compared with the model run again. NOT covered: the schema-level
# order in which a block's two validators run (the harness applies reject, then fold);
# that the validator sees a retired key where a YAML puts it (the harness puts the key directly
# under the record's mount, which for every raise record is the block holding its leaf, and the
# differential pins that and that no two records share a mount and a leaf); the negating route
# on the live table (no live record negates: it is driven on an injected fixture table through
# the same two builders); that idempotence holds for several keys in one mapping; the
# `superseded_by` field and the migrator, neither of which these functions read; several
# retired keys in one mapping (hits are folded in mapping order); canonical_override_path,
# default_knob, override_knob and declared_knob; that a mount exists for every record
# (rename_mounts.audit_mounts); the ledger record _record_fold writes; that a canonical
# path names a real schema field.

def spec_when(+b: Bool, +x: M.Out, +y: M.Out) -> M.Out:
  match b:
    case True{}:
      x
    case False{}:
      y

def spec_flip(+b: Bool) -> Bool:
  match b:
    case True{}:
      False{}
    case False{}:
      True{}

def spec_same(+a: Bool, +b: Bool) -> Bool:
  match a:
    case True{}:
      b
    case False{}:
      spec_flip(b)

# A negating record carries only a bool; any other record carries any value.
def spec_value_ok(+neg: Bool, +isbool: Bool) -> Bool:
  match neg:
    case True{}:
      isbool
    case False{}:
      True{}

def spec_walk(+neg: Bool, +k: M.Canon) -> M.Out:
  match k:
    case M.CAbsent{}:
      M.Folded{neg}
    case M.CEqual{}:
      M.Dropped{}
    case M.CDiffer{}:
      M.Refused{M.KDisagree{}}
    case M.CNotBlock{}:
      M.Refused{M.KNotBlock{}}

def spec_staged(+neg: Bool, +isbool: Bool, +k: M.Canon) -> M.Out:
  spec_when(spec_value_ok(neg, isbool), spec_walk(neg, k), M.Refused{M.KNotBool{}})

def spec_by(+c: M.Cls, +neg: Bool, +isbool: Bool, +k: M.Canon) -> M.Out:
  match c:
    case M.NoRec{}:
      M.Untouched{}
    case M.Retired{}:
      M.Refused{M.KRetired{}}
    case M.Staged{}:
      spec_staged(neg, isbool, k)

# A fold record that _DRAINED names is a raise record.
def spec_class(+drained: Bool, +c: M.Cls) -> M.Cls:
  match drained:
    case False{}:
      c
    case True{}:
      match c:
        case M.NoRec{}:
          M.NoRec{}
        case M.Retired{}:
          M.Retired{}
        case M.Staged{}:
          M.Retired{}

def spec_decide(+present: Bool, +drained: Bool, +c: M.Cls, +neg: Bool, +isbool: Bool, +k: M.Canon) -> M.Out:
  match present:
    case False{}:
      M.Untouched{}
    case True{}:
      spec_by(spec_class(drained, c), neg, isbool, k)

# A fold carries the value as authored, or negated exactly when its record declares it.
def spec_negation_ok(+neg: Bool, +o: M.Out) -> Bool:
  match o:
    case M.Untouched{}:
      True{}
    case M.Refused{+k}:
      True{}
    case M.Folded{+n}:
      spec_same(n, neg)
    case M.Dropped{}:
      True{}

# A second pass over what a first pass left moves and drops nothing.
def spec_settled(+o: M.Out) -> Bool:
  match o:
    case M.Untouched{}:
      True{}
    case M.Refused{+k}:
      True{}
    case M.Folded{+n}:
      False{}
    case M.Dropped{}:
      False{}

# The decision is the one the intent describes, for every key.
law model_is_spec:
  for +p: Bool
  for +d: Bool
  for +c: M.Cls
  for +n: Bool
  for +b: Bool
  for +k: M.Canon
  {M.decide(p, d, c, n, b, k) == spec_decide(p, d, c, n, b, k) : M.Out}

# A key the mapping does not carry is not touched, whatever the tables say of it.
law absent_key_is_untouched:
  for +d: Bool
  for +c: M.Cls
  for +n: Bool
  for +b: Bool
  for +k: M.Canon
  {M.decide(False{}, d, c, n, b, k) == M.Untouched{} : M.Out}

# A key no table retires passes through unchanged: it is never refused, folded or dropped.
law unrecorded_key_is_untouched:
  for +d: Bool
  for +n: Bool
  for +b: Bool
  for +k: M.Canon
  {M.decide(True{}, d, M.NoRec{}, n, b, k) == M.Untouched{} : M.Out}

# A raise record, or a removal, always refuses, whatever else the mapping holds.
law retired_key_always_refuses:
  for +d: Bool
  for +n: Bool
  for +b: Bool
  for +k: M.Canon
  {M.decide(True{}, d, M.Retired{}, n, b, k) == M.Refused{M.KRetired{}} : M.Out}

# A fold record that _DRAINED names refuses like a raise record, never folds.
law drained_record_refuses:
  for +n: Bool
  for +b: Bool
  for +k: M.Canon
  {M.decide(True{}, True{}, M.Staged{}, n, b, k) == M.Refused{M.KRetired{}} : M.Out}

# A fold never changes a value except by the negation its record declares.
law fold_changes_the_value_only_by_its_declared_negation:
  for +d: Bool
  for +n: Bool
  for +b: Bool
  for +k: M.Canon
  {spec_negation_ok(n, M.decide(True{}, d, M.Staged{}, n, b, k)) == True{} : Bool}

# A fold never overwrites a canonical key the author declared with another value.
law differing_canonical_refuses:
  for +n: Bool
  {M.decide(True{}, False{}, M.Staged{}, n, True{}, M.CDiffer{}) == M.Refused{M.KDisagree{}} : M.Out}

# The same value under both spellings keeps the canonical one and drops the legacy key.
law equal_canonical_drops_the_legacy_key:
  for +n: Bool
  {M.decide(True{}, False{}, M.Staged{}, n, True{}, M.CEqual{}) == M.Dropped{} : M.Out}

# Nothing in the way: the value arrives at the canonical path, negated only if declared.
law absent_canonical_receives_the_value:
  for +n: Bool
  {M.decide(True{}, False{}, M.Staged{}, n, True{}, M.CAbsent{}) == M.Folded{n} : M.Out}

# A canonical path that runs through a non-block refuses; nothing is overwritten.
law non_block_on_the_path_refuses:
  for +n: Bool
  {M.decide(True{}, False{}, M.Staged{}, n, True{}, M.CNotBlock{}) == M.Refused{M.KNotBlock{}} : M.Out}

# A negating record given anything but a bool refuses, whatever the canonical path holds.
law negation_needs_a_bool:
  for +k: M.Canon
  {M.decide(True{}, False{}, M.Staged{}, True{}, False{}, k) == M.Refused{M.KNotBool{}} : M.Out}

# A record that does not negate carries any value: its type is never inspected.
law plain_rename_ignores_the_value_type:
  for +k: M.Canon
  {M.decide(True{}, False{}, M.Staged{}, False{}, False{}, k) == M.decide(True{}, False{}, M.Staged{}, False{}, True{}, k) : M.Out}

# Folding what a fold left changes nothing: a second pass moves and drops no key.
law folding_is_idempotent:
  for +d: Bool
  for +c: M.Cls
  for +n: Bool
  for +b: Bool
  for +k: M.Canon
  {spec_settled(M.decide(M.survives(M.decide(True{}, d, c, n, b, k)), d, c, n, b, k)) == True{} : Bool}
