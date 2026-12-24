import Base
import ./LAWS.bend as Laws
import ./model.bend as M

def excess_spec(t: M.Term) -> {M.excess(t) == Laws.spec_excess(t) : M.Ex}:
  match t:
    case M.Missing{}:
      {==}
    case M.NonFinite{}:
      {==}
    case M.Within{}:
      {==}
    case M.Over{}:
      {==}

def ring_spec(g: M.Ring) -> {M.ring_excess(g) == Laws.spec_ring_of(g) : M.Ex}:
  match g:
    case M.Ring{s, r}:
      match s:
        case M.SnrMissing{}:
          {==}
        case M.SnrNonFinite{}:
          match r:
            case M.Missing{}:
              {==}
            case M.NonFinite{}:
              {==}
            case M.Within{}:
              {==}
            case M.Over{}:
              {==}
        case M.Below{}:
          match r:
            case M.Missing{}:
              {==}
            case M.NonFinite{}:
              {==}
            case M.Within{}:
              {==}
            case M.Over{}:
              {==}
        case M.Guarded{}:
          excess_spec(r)

def add_spec(a: M.Ex, b: M.Ex) -> {M.add(a, b) == Laws.spec_join(a, b) : M.Ex}:
  match a:
    case M.Raised{}:
      {==}
    case M.Unmeasurable{}:
      match b:
        case M.Raised{}:
          {==}
        case M.Unmeasurable{}:
          {==}
        case M.Exceeds{}:
          {==}
        case M.Clean{}:
          {==}
    case M.Exceeds{}:
      match b:
        case M.Raised{}:
          {==}
        case M.Unmeasurable{}:
          {==}
        case M.Exceeds{}:
          {==}
        case M.Clean{}:
          {==}
    case M.Clean{}:
      {==}

# The model's sum and the spec's join agree on agreeing operands.
def add_cong(+a: M.Ex, +a2: M.Ex, +b: M.Ex, +b2: M.Ex, ea: {a == a2 : M.Ex}, eb: {b == b2 : M.Ex}) -> {M.add(a, b) == Laws.spec_join(a2, b2) : M.Ex}:
  %ea : {M.add(a, b) == Laws.spec_join(_, b2) : M.Ex}
  %eb : {M.add(a, b) == Laws.spec_join(a, _) : M.Ex}
  add_spec(a, b)

def rung_spec(+g: M.Rung) -> {M.rung_excess(g) == Laws.spec_rung(g) : M.Ex}:
  match g:
    case M.Rung{+f, +n, +a, +b, +c}:
      add_cong(M.excess(f), Laws.spec_excess(f), M.add(M.excess(n), M.add(M.ring_excess(a), M.add(M.ring_excess(b), M.ring_excess(c)))), Laws.spec_join(Laws.spec_excess(n), Laws.spec_join(Laws.spec_ring_of(a), Laws.spec_join(Laws.spec_ring_of(b), Laws.spec_ring_of(c)))), excess_spec(f), add_cong(M.excess(n), Laws.spec_excess(n), M.add(M.ring_excess(a), M.add(M.ring_excess(b), M.ring_excess(c))), Laws.spec_join(Laws.spec_ring_of(a), Laws.spec_join(Laws.spec_ring_of(b), Laws.spec_ring_of(c))), excess_spec(n), add_cong(M.ring_excess(a), Laws.spec_ring_of(a), M.add(M.ring_excess(b), M.ring_excess(c)), Laws.spec_join(Laws.spec_ring_of(b), Laws.spec_ring_of(c)), ring_spec(a), add_cong(M.ring_excess(b), Laws.spec_ring_of(b), M.ring_excess(c), Laws.spec_ring_of(c), ring_spec(b), ring_spec(c)))))

def total_spec(+rs: +List<M.Rung>) -> {M.total(rs) == Laws.spec_total(rs) : M.Ex}:
  match rs:
    case Nil{}:
      {==}
    case Con{+h, +t}:
      add_cong(M.rung_excess(h), Laws.spec_rung(h), M.total(t), Laws.spec_total(t), rung_spec(h), total_spec(t))

def composite_spec(e: M.Ex) -> {M.composite(e) == Laws.spec_composite(e) : M.Out}:
  match e:
    case M.Raised{}:
      {==}
    case M.Unmeasurable{}:
      {==}
    case M.Exceeds{}:
      {==}
    case M.Clean{}:
      {==}

def ring_rule_spec(m1: Bool, m2: Bool, e: M.Ex) -> {M.ring_rule(m1, m2, e) == Laws.spec_ring_rule(m1, m2, e) : M.Out}:
  match m1:
    case True{}:
      match m2:
        case True{}:
          composite_spec(e)
        case False{}:
          match e:
            case M.Raised{}:
              {==}
            case M.Unmeasurable{}:
              {==}
            case M.Exceeds{}:
              {==}
            case M.Clean{}:
              {==}
    case False{}:
      match m2:
        case True{}:
          match e:
            case M.Raised{}:
              {==}
            case M.Unmeasurable{}:
              {==}
            case M.Exceeds{}:
              {==}
            case M.Clean{}:
              {==}
        case False{}:
          {==}

def Laws.model_is_spec(r, rs):
  match r:
    case M.NoRule{}:
      {==}
    case M.RingFidelity{m1, m2}:
      %total_spec(rs) : {M.ring_rule(m1, m2, M.total(rs)) == Laws.spec_ring_rule(m1, m2, _) : M.Out}
      ring_rule_spec(m1, m2, M.total(rs))
    case M.HfenVsZf{p}:
      match p:
        case True{}:
          %total_spec(rs) : {M.composite(M.total(rs)) == Laws.spec_composite(_) : M.Out}
          composite_spec(M.total(rs))
        case False{}:
          {==}

def Laws.guard_term_lattice():
  {==}

def Laws.missing_ring_input_raises(s, r):
  match s:
    case M.SnrMissing{}:
      {==}
    case M.SnrNonFinite{}:
      {==}
    case M.Below{}:
      {==}
    case M.Guarded{}:
      {==}

def Laws.nonfinite_snr_fails_the_guard():
  {==}

def Laws.nonfinite_ratio_fails_the_guard():
  {==}

def Laws.guarded_ring_is_the_hinge():
  {==}

def Laws.snr_below_threshold_is_unguarded():
  {==}

def Laws.rung_reads_every_guard(g):
  rung_spec(g)

def Laws.excess_reads_every_rung(rs):
  total_spec(rs)

def Laws.failed_guard_is_unselectable():
  {==}

def has_composite_ring(m1: Bool, m2: Bool, e: M.Ex) -> {Laws.spec_has_composite(M.ring_rule(m1, m2, e)) == Bool.and(Bool.and(m1, m2), Bool.not(Laws.spec_raises(e))) : Bool}:
  match m1:
    case True{}:
      match m2:
        case True{}:
          match e:
            case M.Raised{}:
              {==}
            case M.Unmeasurable{}:
              {==}
            case M.Exceeds{}:
              {==}
            case M.Clean{}:
              {==}
        case False{}:
          match e:
            case M.Raised{}:
              {==}
            case M.Unmeasurable{}:
              {==}
            case M.Exceeds{}:
              {==}
            case M.Clean{}:
              {==}
    case False{}:
      match m2:
        case True{}:
          match e:
            case M.Raised{}:
              {==}
            case M.Unmeasurable{}:
              {==}
            case M.Exceeds{}:
              {==}
            case M.Clean{}:
              {==}
        case False{}:
          {==}

def Laws.ring_composite_needs_every_ring(m1, m2, rs):
  %total_spec(rs) : {Laws.spec_has_composite(M.ring_rule(m1, m2, M.total(rs))) == Bool.and(Bool.and(m1, m2), Bool.not(Laws.spec_raises(_))) : Bool}
  has_composite_ring(m1, m2, M.total(rs))

def Laws.absent_error_column_refused(rs):
  {==}

def elem_member(+x: U32, xs: +List<U32>) -> {M.elem(x, xs) == Laws.spec_member(x, xs) : Bool}:
  match xs:
    case Nil{}:
      {==}
    case Con{+h, +t}:
      %elem_member(x, t) : {Bool.or(U32.is_eq(x, h), M.elem(x, t)) == Bool.or(U32.is_eq(x, h), _) : Bool}
      {==}

def subset_within(xs: +List<U32>, +ys: +List<U32>) -> {M.subset(xs, ys) == Laws.spec_within(xs, ys) : Bool}:
  match xs:
    case Nil{}:
      {==}
    case Con{+h, +t}:
      %elem_member(h, ys) : {Bool.and(M.elem(h, ys), M.subset(t, ys)) == Bool.and(_, Laws.spec_within(t, ys)) : Bool}
      %subset_within(t, ys) : {Bool.and(M.elem(h, ys), M.subset(t, ys)) == Bool.and(M.elem(h, ys), _) : Bool}
      {==}

def verdict_spec(b: Bool) -> {M.verdict(b) == Laws.spec_clear(b) : M.Verdict}:
  match b:
    case True{}:
      {==}
    case False{}:
      {==}

def Laws.guard_rungs_within_the_ladder(authored, rungs, ladder, declared):
  %subset_within(rungs, ladder) : {M.verdict(Bool.and(M.subset(rungs, ladder), declared)) == Laws.spec_clear(Bool.and(_, declared)) : M.Verdict}
  verdict_spec(Bool.and(M.subset(rungs, ladder), declared))

def Laws.unread_guard_rungs_refused(ladder, declared, rungs):
  {==}

def any_some(ps: +List<Bool>) -> {M.any(ps) == Laws.spec_some(ps) : Bool}:
  match ps:
    case Nil{}:
      {==}
    case Con{+h, +t}:
      %any_some(t) : {Bool.or(h, M.any(t)) == Bool.or(h, _) : Bool}
      {==}

def all_every(ps: +List<Bool>) -> {M.all(ps) == Laws.spec_every(ps) : Bool}:
  match ps:
    case Nil{}:
      {==}
    case Con{+h, +t}:
      %all_every(t) : {Bool.and(h, M.all(t)) == Bool.and(h, _) : Bool}
      {==}

def stamp_spec(a: Bool, b: Bool) -> {M.stamp(a, b) == Laws.spec_stamp(a, b) : M.Stamp}:
  match a:
    case True{}:
      match b:
        case True{}:
          {==}
        case False{}:
          {==}
    case False{}:
      {==}

def Laws.zf_mean_needs_every_rung(complete, ps):
  %any_some(ps) : {M.stamp(M.any(ps), Bool.and(complete, M.all(ps))) == Laws.spec_stamp(_, Bool.and(complete, Laws.spec_every(ps))) : M.Stamp}
  %all_every(ps) : {M.stamp(M.any(ps), Bool.and(complete, M.all(ps))) == Laws.spec_stamp(M.any(ps), Bool.and(complete, _)) : M.Stamp}
  stamp_spec(M.any(ps), Bool.and(complete, M.all(ps)))

def and_comm(a: Bool, b: Bool) -> {Bool.and(a, b) == Bool.and(b, a) : Bool}:
  match a:
    case True{}:
      match b:
        case True{}:
          {==}
        case False{}:
          {==}
    case False{}:
      match b:
        case True{}:
          {==}
        case False{}:
          {==}

def Laws.accel_mean_needs_every_rung(complete, ps):
  %any_some(ps) : {M.stamp(M.any(ps), Bool.and(M.all(ps), complete)) == Laws.spec_stamp(_, Bool.and(complete, Laws.spec_every(ps))) : M.Stamp}
  %all_every(ps) : {M.stamp(M.any(ps), Bool.and(M.all(ps), complete)) == Laws.spec_stamp(M.any(ps), Bool.and(complete, _)) : M.Stamp}
  %and_comm(complete, M.all(ps)) : {M.stamp(M.any(ps), _) == Laws.spec_stamp(M.any(ps), Bool.and(complete, M.all(ps))) : M.Stamp}
  stamp_spec(M.any(ps), Bool.and(complete, M.all(ps)))
