import Base
import ./LAWS.bend as Laws
import ./model.bend as M

def elem_member(+x: U32, xs: +List<U32>) -> {M.elem(x, xs) == Laws.member(x, xs) : Bool}:
  match xs:
    case Nil{}:
      {==}
    case Con{+h, +t}:
      %elem_member(x, t) : {Bool.or(U32.is_eq(x, h), M.elem(x, t)) == Bool.or(U32.is_eq(x, h), _) : Bool}
      {==}

def twice_spec(calls: +List<U32>) -> {M.runs_twice(calls) == Laws.spec_repeats(calls) : Bool}:
  match calls:
    case Nil{}:
      {==}
    case Con{+h, +t}:
      %elem_member(h, t) : {Bool.or(M.elem(h, t), M.runs_twice(t)) == Bool.or(_, Laws.spec_repeats(t)) : Bool}
      %twice_spec(t) : {Bool.or(M.elem(h, t), M.runs_twice(t)) == Bool.or(M.elem(h, t), _) : Bool}
      {==}

def orphan_spec(+defined: +List<U32>, +inert: +List<U32>, +calls: +List<U32>) -> {M.orphan(defined, inert, calls) == Laws.spec_orphaned(defined, inert, calls) : Bool}:
  match defined:
    case Nil{}:
      {==}
    case Con{+h, +t}:
      %elem_member(h, calls) : {Bool.or(Bool.and(Bool.not(M.elem(h, calls)), Bool.not(M.elem(h, inert))), M.orphan(t, inert, calls)) == Bool.or(Bool.and(Bool.not(_), Bool.not(Laws.member(h, inert))), Laws.spec_orphaned(t, inert, calls)) : Bool}
      %elem_member(h, inert) : {Bool.or(Bool.and(Bool.not(M.elem(h, calls)), Bool.not(M.elem(h, inert))), M.orphan(t, inert, calls)) == Bool.or(Bool.and(Bool.not(M.elem(h, calls)), Bool.not(_)), Laws.spec_orphaned(t, inert, calls)) : Bool}
      %orphan_spec(t, inert, calls) : {Bool.or(Bool.and(Bool.not(M.elem(h, calls)), Bool.not(M.elem(h, inert))), M.orphan(t, inert, calls)) == Bool.or(Bool.and(Bool.not(M.elem(h, calls)), Bool.not(M.elem(h, inert))), _) : Bool}
      {==}

def unknown_spec(+calls: +List<U32>, +defined: +List<U32>) -> {M.unknown(calls, defined) == Laws.spec_unknown(calls, defined) : Bool}:
  match calls:
    case Nil{}:
      {==}
    case Con{+h, +t}:
      %elem_member(h, defined) : {Bool.or(Bool.not(M.elem(h, defined)), M.unknown(t, defined)) == Bool.or(Bool.not(_), Laws.spec_unknown(t, defined)) : Bool}
      %unknown_spec(t, defined) : {Bool.or(Bool.not(M.elem(h, defined)), M.unknown(t, defined)) == Bool.or(Bool.not(M.elem(h, defined)), _) : Bool}
      {==}

def stale_spec(+inert: +List<U32>, +defined: +List<U32>, +calls: +List<U32>) -> {M.stale_entry(inert, defined, calls) == Laws.spec_stale(inert, defined, calls) : Bool}:
  match inert:
    case Nil{}:
      {==}
    case Con{+h, +t}:
      %elem_member(h, calls) : {Bool.or(Bool.or(M.elem(h, calls), Bool.not(M.elem(h, defined))), M.stale_entry(t, defined, calls)) == Bool.or(Bool.or(_, Bool.not(Laws.member(h, defined))), Laws.spec_stale(t, defined, calls)) : Bool}
      %elem_member(h, defined) : {Bool.or(Bool.or(M.elem(h, calls), Bool.not(M.elem(h, defined))), M.stale_entry(t, defined, calls)) == Bool.or(Bool.or(M.elem(h, calls), Bool.not(_)), Laws.spec_stale(t, defined, calls)) : Bool}
      %stale_spec(t, defined, calls) : {Bool.or(Bool.or(M.elem(h, calls), Bool.not(M.elem(h, defined))), M.stale_entry(t, defined, calls)) == Bool.or(Bool.or(M.elem(h, calls), Bool.not(M.elem(h, defined))), _) : Bool}
      {==}

def same_spec(+a: +List<U32>, +b: +List<U32>) -> {M.same_order(a, b) == Laws.spec_same(a, b) : Bool}:
  match a:
    case Nil{}:
      match b:
        case Nil{}:
          {==}
        case Con{+k, +u}:
          {==}
    case Con{+h, +t}:
      match b:
        case Nil{}:
          {==}
        case Con{+k, +u}:
          %same_spec(t, u) : {Bool.and(U32.is_eq(h, k), M.same_order(t, u)) == Bool.and(U32.is_eq(h, k), _) : Bool}
          {==}

def outside_spec(+xs: +List<U32>, +ys: +List<U32>) -> {M.outside(xs, ys) == Laws.spec_missing(xs, ys) : Bool}:
  match xs:
    case Nil{}:
      {==}
    case Con{+h, +t}:
      %elem_member(h, ys) : {Bool.or(Bool.not(M.elem(h, ys)), M.outside(t, ys)) == Bool.or(Bool.not(_), Laws.spec_missing(t, ys)) : Bool}
      %outside_spec(t, ys) : {Bool.or(Bool.not(M.elem(h, ys)), M.outside(t, ys)) == Bool.or(Bool.not(M.elem(h, ys)), _) : Bool}
      {==}

def Laws.model_is_spec(defined, inert, calls, manifest, emitted, ledger, fatal):
  %twice_spec(calls) : {M.audit(defined, inert, calls, manifest, emitted, ledger, fatal) == M.Verdict{_, Laws.spec_orphaned(defined, inert, calls), Laws.spec_unknown(calls, defined), Laws.spec_stale(inert, defined, calls), Bool.not(Laws.spec_same(calls, manifest)), Laws.spec_missing(emitted, ledger), Laws.spec_missing(ledger, emitted), Laws.spec_missing(fatal, emitted)} : M.Verdict}
  %orphan_spec(defined, inert, calls) : {M.audit(defined, inert, calls, manifest, emitted, ledger, fatal) == M.Verdict{M.runs_twice(calls), _, Laws.spec_unknown(calls, defined), Laws.spec_stale(inert, defined, calls), Bool.not(Laws.spec_same(calls, manifest)), Laws.spec_missing(emitted, ledger), Laws.spec_missing(ledger, emitted), Laws.spec_missing(fatal, emitted)} : M.Verdict}
  %unknown_spec(calls, defined) : {M.audit(defined, inert, calls, manifest, emitted, ledger, fatal) == M.Verdict{M.runs_twice(calls), M.orphan(defined, inert, calls), _, Laws.spec_stale(inert, defined, calls), Bool.not(Laws.spec_same(calls, manifest)), Laws.spec_missing(emitted, ledger), Laws.spec_missing(ledger, emitted), Laws.spec_missing(fatal, emitted)} : M.Verdict}
  %stale_spec(inert, defined, calls) : {M.audit(defined, inert, calls, manifest, emitted, ledger, fatal) == M.Verdict{M.runs_twice(calls), M.orphan(defined, inert, calls), M.unknown(calls, defined), _, Bool.not(Laws.spec_same(calls, manifest)), Laws.spec_missing(emitted, ledger), Laws.spec_missing(ledger, emitted), Laws.spec_missing(fatal, emitted)} : M.Verdict}
  %same_spec(calls, manifest) : {M.audit(defined, inert, calls, manifest, emitted, ledger, fatal) == M.Verdict{M.runs_twice(calls), M.orphan(defined, inert, calls), M.unknown(calls, defined), M.stale_entry(inert, defined, calls), Bool.not(_), Laws.spec_missing(emitted, ledger), Laws.spec_missing(ledger, emitted), Laws.spec_missing(fatal, emitted)} : M.Verdict}
  %outside_spec(emitted, ledger) : {M.audit(defined, inert, calls, manifest, emitted, ledger, fatal) == M.Verdict{M.runs_twice(calls), M.orphan(defined, inert, calls), M.unknown(calls, defined), M.stale_entry(inert, defined, calls), Bool.not(M.same_order(calls, manifest)), _, Laws.spec_missing(ledger, emitted), Laws.spec_missing(fatal, emitted)} : M.Verdict}
  %outside_spec(ledger, emitted) : {M.audit(defined, inert, calls, manifest, emitted, ledger, fatal) == M.Verdict{M.runs_twice(calls), M.orphan(defined, inert, calls), M.unknown(calls, defined), M.stale_entry(inert, defined, calls), Bool.not(M.same_order(calls, manifest)), M.outside(emitted, ledger), _, Laws.spec_missing(fatal, emitted)} : M.Verdict}
  %outside_spec(fatal, emitted) : {M.audit(defined, inert, calls, manifest, emitted, ledger, fatal) == M.Verdict{M.runs_twice(calls), M.orphan(defined, inert, calls), M.unknown(calls, defined), M.stale_entry(inert, defined, calls), Bool.not(M.same_order(calls, manifest)), M.outside(emitted, ledger), M.outside(ledger, emitted), _} : M.Verdict}
  {==}

# Each law below is proven through its own lemma, never through model_is_spec.

def Laws.no_check_runs_twice(defined, inert, calls, manifest, emitted, ledger, fatal):
  twice_spec(calls)

def Laws.every_check_runs_or_is_allowlisted(defined, inert, calls, manifest, emitted, ledger, fatal):
  orphan_spec(defined, inert, calls)

def Laws.only_defined_checks_run(defined, inert, calls, manifest, emitted, ledger, fatal):
  unknown_spec(calls, defined)

def Laws.an_allowlisted_check_neither_runs_nor_outlives_its_method(defined, inert, calls, manifest, emitted, ledger, fatal):
  stale_spec(inert, defined, calls)

def Laws.calls_follow_the_manifest(defined, inert, calls, manifest, emitted, ledger, fatal):
  %same_spec(calls, manifest) : {Bool.not(M.same_order(calls, manifest)) == Bool.not(_) : Bool}
  {==}

def Laws.every_emitted_name_is_ledgered(defined, inert, calls, manifest, emitted, ledger, fatal):
  outside_spec(emitted, ledger)

def Laws.every_ledgered_name_is_emitted(defined, inert, calls, manifest, emitted, ledger, fatal):
  outside_spec(ledger, emitted)

def Laws.every_fatal_name_is_emitted(defined, inert, calls, manifest, emitted, ledger, fatal):
  outside_spec(fatal, emitted)
