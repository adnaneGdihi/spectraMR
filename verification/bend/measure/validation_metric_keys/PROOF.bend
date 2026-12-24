import Base
import ./LAWS.bend as Laws
import ./model.bend as M

# Emission: the model's bare keys and ladder against the spec's, by induction.
def bare_spec(+p: Bool, ds: +List<U32>) -> {M.bare(p, ds) == Laws.keys_bare(p, ds) : +List<M.Name>}:
  match ds:
    case Nil{}:
      {==}
    case Con{+h, +t}:
      %bare_spec(p, t) : {M.Name{p, h, M.Bare{}} <> M.bare(p, t) == M.Name{p, h, M.Bare{}} <> _ : +List<M.Name>}
      {==}

def rungs_spec(+p: Bool, +m: U32, ls: +List<U32>, +rest: +List<M.Name>) -> {M.rungs_then(p, m, ls, rest) == Laws.rung_keys(p, m, ls, rest) : +List<M.Name>}:
  match ls:
    case Nil{}:
      {==}
    case Con{+h, +t}:
      %rungs_spec(p, m, t, rest) : {M.Name{p, m, M.Rung{h}} <> M.rungs_then(p, m, t, rest) == M.Name{p, m, M.Rung{h}} <> _ : +List<M.Name>}
      {==}

def per_metric_spec(+p: Bool, +m: U32, ls: +List<U32>, +rest: +List<M.Name>) -> {M.per_metric(p, m, ls, rest) == Laws.metric_ladder(p, m, ls, rest) : +List<M.Name>}:
  match ls:
    case Nil{}:
      {==}
    case Con{+h, +t}:
      rungs_spec(p, m, h <> t, M.Name{p, m, M.Mean{}} <> rest)

def ladder_spec(+p: Bool, ds: +List<U32>, +ls: +List<U32>) -> {M.ladder(p, ds, ls) == Laws.keys_ladder(p, ds, ls) : +List<M.Name>}:
  match ds:
    case Nil{}:
      {==}
    case Con{+h, +t}:
      %ladder_spec(p, t, ls) : {M.per_metric(p, h, ls, M.ladder(p, t, ls)) == Laws.metric_ladder(p, h, ls, _) : +List<M.Name>}
      per_metric_spec(p, h, ls, M.ladder(p, t, ls))

def Laws.model_is_spec(ds, rungs, p, ls):
  match rungs:
    case False{}:
      bare_spec(p, ds)
    case True{}:
      ladder_spec(p, ds, ls)

def Laws.no_rungs_emits_each_declared_metric_bare(ds, p, ls):
  bare_spec(p, ds)

def Laws.rungs_emit_the_declared_ladder_only(ds, p, ls):
  ladder_spec(p, ds, ls)

# Resolution: the model's equality and membership against the spec's.
def bool_same(a: Bool, b: Bool) -> {M.bool_eq(a, b) == Laws.same_bool(a, b) : Bool}:
  match a:
    case True{}:
      {==}
    case False{}:
      {==}

def form_same(a: M.Form, b: M.Form) -> {M.form_eq(a, b) == Laws.same_form(a, b) : Bool}:
  match a:
    case M.Bare{}:
      match b:
        case M.Bare{}:
          {==}
        case M.Rung{+s}:
          {==}
        case M.Mean{}:
          {==}
    case M.Rung{+r}:
      match b:
        case M.Bare{}:
          {==}
        case M.Rung{+s}:
          {==}
        case M.Mean{}:
          {==}
    case M.Mean{}:
      match b:
        case M.Bare{}:
          {==}
        case M.Rung{+s}:
          {==}
        case M.Mean{}:
          {==}

def name_same(a: M.Name, b: M.Name) -> {M.name_eq(a, b) == Laws.same_name(a, b) : Bool}:
  match a:
    case M.Name{+p, +m, +f}:
      match b:
        case M.Name{+q, +n, +g}:
          %bool_same(p, q) : {Bool.and(M.bool_eq(p, q), Bool.and(U32.is_eq(m, n), M.form_eq(f, g))) == Bool.and(_, Bool.and(U32.is_eq(m, n), Laws.same_form(f, g))) : Bool}
          %form_same(f, g) : {Bool.and(M.bool_eq(p, q), Bool.and(U32.is_eq(m, n), M.form_eq(f, g))) == Bool.and(M.bool_eq(p, q), Bool.and(U32.is_eq(m, n), _)) : Bool}
          {==}

def has_emitted(+n: M.Name, es: +List<M.Name>) -> {M.has(n, es) == Laws.emitted(n, es) : Bool}:
  match es:
    case Nil{}:
      {==}
    case Con{+h, +t}:
      %name_same(n, h) : {Bool.or(M.name_eq(n, h), M.has(n, t)) == Bool.or(_, Laws.emitted(n, t)) : Bool}
      %has_emitted(n, t) : {Bool.or(M.name_eq(n, h), M.has(n, t)) == Bool.or(M.name_eq(n, h), _) : Bool}
      {==}

# A first hit taken on a bare name is never a rung.
def pick_bare(b: Bool, +q: Bool, +m: U32, +rest: M.Hit, hr: {Laws.reads_rung(rest) == False{} : Bool}) -> {Laws.reads_rung(M.pick(b, M.Name{q, m, M.Bare{}}, rest)) == False{} : Bool}:
  match b:
    case True{}:
      {==}
    case False{}:
      hr

def Laws.bare_monitor_never_reads_a_rung(p, m, es):
  match p:
    case True{}:
      pick_bare(M.has(M.Name{True{}, m, M.Bare{}}, es), True{}, m, M.pick(M.has(M.Name{False{}, m, M.Bare{}}, es), M.Name{False{}, m, M.Bare{}}, M.Missing{}), pick_bare(M.has(M.Name{False{}, m, M.Bare{}}, es), False{}, m, M.Missing{}, {==}))
    case False{}:
      pick_bare(M.has(M.Name{False{}, m, M.Bare{}}, es), False{}, m, M.pick(M.has(M.Name{True{}, m, M.Bare{}}, es), M.Name{True{}, m, M.Bare{}}, M.Missing{}), pick_bare(M.has(M.Name{True{}, m, M.Bare{}}, es), True{}, m, M.Missing{}, {==}))

# A candidate the spec says is emitted is the hit.
def pick_hit(+n: M.Name, +es: +List<M.Name>, +rest: M.Hit, he: {Laws.emitted(n, es) == True{} : Bool}) -> {M.pick(M.has(n, es), n, rest) == M.Found{n} : M.Hit}:
  %Equal.sym(Bool, M.has(n, es), Laws.emitted(n, es), has_emitted(n, es)) : {M.pick(_, n, rest) == M.Found{n} : M.Hit}
  %Equal.sym(Bool, Laws.emitted(n, es), True{}, he) : {M.pick(_, n, rest) == M.Found{n} : M.Hit}
  {==}

# A candidate the spec says is not emitted is passed over.
def pick_miss(+n: M.Name, +es: +List<M.Name>, +rest: M.Hit, he: {Laws.emitted(n, es) == False{} : Bool}) -> {M.pick(M.has(n, es), n, rest) == rest : M.Hit}:
  %Equal.sym(Bool, M.has(n, es), Laws.emitted(n, es), has_emitted(n, es)) : {M.pick(_, n, rest) == rest : M.Hit}
  %Equal.sym(Bool, Laws.emitted(n, es), False{}, he) : {M.pick(_, n, rest) == rest : M.Hit}
  {==}

def Laws.emitted_monitor_reads_itself(mon, es, he):
  match mon:
    case M.Name{+p, +m, +f}:
      pick_hit(M.Name{p, m, f}, es, M.first(M.unprefixed(p, m, f, []), es), he)

def Laws.val_prefix_is_a_namespace(m, f, es, hp, hu):
  %Equal.sym(M.Hit, M.pick(M.has(M.Name{True{}, m, f}, es), M.Name{True{}, m, f}, M.pick(M.has(M.Name{False{}, m, f}, es), M.Name{False{}, m, f}, M.first([], es))), M.pick(M.has(M.Name{False{}, m, f}, es), M.Name{False{}, m, f}, M.first([], es)), pick_miss(M.Name{True{}, m, f}, es, M.pick(M.has(M.Name{False{}, m, f}, es), M.Name{False{}, m, f}, M.first([], es)), hp)) : {_ == M.Found{M.Name{False{}, m, f}} : M.Hit}
  pick_hit(M.Name{False{}, m, f}, es, M.first([], es), hu)

# A key equals itself: U32 equality and form equality are reflexive.
def bool_cmp_refl(b: Bool) -> {Bool.cmp(b, b) == EQ{} : Cmp}:
  match b:
    case True{}:
      {==}
    case False{}:
      {==}

def word_cmp_refl(n: Nat, +w: Word(n)) -> {Word.cmp(n, w, w) == EQ{} : Cmp}:
  match n:
    case 0n:
      {==}
    case 1n+p:
      match w:
        case WCon{+b, +t}:
          %Equal.sym(Cmp, Word.cmp(p, t, t), EQ{}, word_cmp_refl(p, t)) : {Word.cmp.fin(b, b, _) == EQ{} : Cmp}
          bool_cmp_refl(b)

def u32_eq_refl(+x: U32) -> {U32.is_eq(x, x) == True{} : Bool}:
  match x:
    case U32{+w}:
      %Equal.sym(Cmp, Word.cmp(32n, w, w), EQ{}, word_cmp_refl(32n, w)) : {Cmp.is_eq(_) == True{} : Bool}
      {==}

def form_refl(+f: M.Form) -> {Laws.same_form(f, f) == True{} : Bool}:
  match f:
    case M.Bare{}:
      {==}
    case M.Rung{+r}:
      u32_eq_refl(r)
    case M.Mean{}:
      {==}

def key_refl(+q: Bool, +m: U32, +f: M.Form) -> {Laws.same_key(m, f, M.Name{q, m, f}) == True{} : Bool}:
  %Equal.sym(Bool, U32.is_eq(m, m), True{}, u32_eq_refl(m)) : {Bool.and(_, Laws.same_form(f, f)) == True{} : Bool}
  form_refl(f)

# A hit taken on either spelling of (m, f) reads (m, f).
def pick_reads_only(b: Bool, +q: Bool, +m: U32, +f: M.Form, +rest: M.Hit, hr: {Laws.reads_only(m, f, rest) == True{} : Bool}) -> {Laws.reads_only(m, f, M.pick(b, M.Name{q, m, f}, rest)) == True{} : Bool}:
  match b:
    case True{}:
      key_refl(q, m, f)
    case False{}:
      hr

def Laws.monitor_reads_only_its_own_key(p, m, f, es):
  match p:
    case True{}:
      pick_reads_only(M.has(M.Name{True{}, m, f}, es), True{}, m, f, M.pick(M.has(M.Name{False{}, m, f}, es), M.Name{False{}, m, f}, M.Missing{}), pick_reads_only(M.has(M.Name{False{}, m, f}, es), False{}, m, f, M.Missing{}, {==}))
    case False{}:
      pick_reads_only(M.has(M.Name{False{}, m, f}, es), False{}, m, f, M.pick(M.has(M.Name{True{}, m, f}, es), M.Name{True{}, m, f}, M.Missing{}), pick_reads_only(M.has(M.Name{True{}, m, f}, es), True{}, m, f, M.Missing{}, {==}))

# The key is emitted exactly when one of its two spellings is.
def or_assoc(x: Bool, y: Bool, z: Bool) -> {Bool.or(Bool.or(x, y), z) == Bool.or(x, Bool.or(y, z)) : Bool}:
  match x:
    case True{}:
      {==}
    case False{}:
      {==}

def or_swap(x: Bool, y: Bool, z: Bool) -> {Bool.or(y, Bool.or(x, z)) == Bool.or(x, Bool.or(y, z)) : Bool}:
  match x:
    case True{}:
      match y:
        case True{}:
          {==}
        case False{}:
          {==}
    case False{}:
      {==}

def key_step(+m: U32, +f: M.Form, +h: M.Name, a: Bool, c: Bool) -> {Bool.or(Bool.or(Laws.same_name(M.Name{True{}, m, f}, h), a), Bool.or(Laws.same_name(M.Name{False{}, m, f}, h), c)) == Bool.or(Laws.same_key(m, f, h), Bool.or(a, c)) : Bool}:
  match h:
    case M.Name{+q, +k, +g}:
      match q:
        case True{}:
          or_assoc(Bool.and(U32.is_eq(m, k), Laws.same_form(f, g)), a, c)
        case False{}:
          or_swap(Bool.and(U32.is_eq(m, k), Laws.same_form(f, g)), a, c)

def key_split(+m: U32, +f: M.Form, es: +List<M.Name>) -> {Bool.or(Laws.emitted(M.Name{True{}, m, f}, es), Laws.emitted(M.Name{False{}, m, f}, es)) == Laws.key_emitted(m, f, es) : Bool}:
  match es:
    case Nil{}:
      {==}
    case Con{+h, +t}:
      %key_split(m, f, t) : {Bool.or(Bool.or(Laws.same_name(M.Name{True{}, m, f}, h), Laws.emitted(M.Name{True{}, m, f}, t)), Bool.or(Laws.same_name(M.Name{False{}, m, f}, h), Laws.emitted(M.Name{False{}, m, f}, t))) == Bool.or(Laws.same_key(m, f, h), _) : Bool}
      key_step(m, f, h, Laws.emitted(M.Name{True{}, m, f}, t), Laws.emitted(M.Name{False{}, m, f}, t))

# The first hit over two candidates is found exactly when either is emitted.
def found_or(b: Bool, c: Bool, +n1: M.Name, +n2: M.Name) -> {Laws.found(M.pick(b, n1, M.pick(c, n2, M.Missing{}))) == Bool.or(b, c) : Bool}:
  match b:
    case True{}:
      {==}
    case False{}:
      match c:
        case True{}:
          {==}
        case False{}:
          {==}

def found_ro(b: Bool, c: Bool, +n1: M.Name, +n2: M.Name) -> {Laws.found(M.pick(b, n1, M.pick(c, n2, M.Missing{}))) == Bool.or(c, b) : Bool}:
  match b:
    case True{}:
      match c:
        case True{}:
          {==}
        case False{}:
          {==}
    case False{}:
      match c:
        case True{}:
          {==}
        case False{}:
          {==}

def Laws.monitor_resolves_iff_its_key_is_emitted(p, m, f, es):
  match p:
    case True{}:
      %key_split(m, f, es) : {Laws.found(M.resolve(M.Name{True{}, m, f}, es)) == _ : Bool}
      %Equal.sym(Bool, M.has(M.Name{True{}, m, f}, es), Laws.emitted(M.Name{True{}, m, f}, es), has_emitted(M.Name{True{}, m, f}, es)) : {Laws.found(M.pick(_, M.Name{True{}, m, f}, M.pick(M.has(M.Name{False{}, m, f}, es), M.Name{False{}, m, f}, M.Missing{}))) == Bool.or(Laws.emitted(M.Name{True{}, m, f}, es), Laws.emitted(M.Name{False{}, m, f}, es)) : Bool}
      %Equal.sym(Bool, M.has(M.Name{False{}, m, f}, es), Laws.emitted(M.Name{False{}, m, f}, es), has_emitted(M.Name{False{}, m, f}, es)) : {Laws.found(M.pick(Laws.emitted(M.Name{True{}, m, f}, es), M.Name{True{}, m, f}, M.pick(_, M.Name{False{}, m, f}, M.Missing{}))) == Bool.or(Laws.emitted(M.Name{True{}, m, f}, es), Laws.emitted(M.Name{False{}, m, f}, es)) : Bool}
      found_or(Laws.emitted(M.Name{True{}, m, f}, es), Laws.emitted(M.Name{False{}, m, f}, es), M.Name{True{}, m, f}, M.Name{False{}, m, f})
    case False{}:
      %key_split(m, f, es) : {Laws.found(M.resolve(M.Name{False{}, m, f}, es)) == _ : Bool}
      %Equal.sym(Bool, M.has(M.Name{False{}, m, f}, es), Laws.emitted(M.Name{False{}, m, f}, es), has_emitted(M.Name{False{}, m, f}, es)) : {Laws.found(M.pick(_, M.Name{False{}, m, f}, M.pick(M.has(M.Name{True{}, m, f}, es), M.Name{True{}, m, f}, M.Missing{}))) == Bool.or(Laws.emitted(M.Name{True{}, m, f}, es), Laws.emitted(M.Name{False{}, m, f}, es)) : Bool}
      %Equal.sym(Bool, M.has(M.Name{True{}, m, f}, es), Laws.emitted(M.Name{True{}, m, f}, es), has_emitted(M.Name{True{}, m, f}, es)) : {Laws.found(M.pick(Laws.emitted(M.Name{False{}, m, f}, es), M.Name{False{}, m, f}, M.pick(_, M.Name{True{}, m, f}, M.Missing{}))) == Bool.or(Laws.emitted(M.Name{True{}, m, f}, es), Laws.emitted(M.Name{False{}, m, f}, es)) : Bool}
      found_ro(Laws.emitted(M.Name{False{}, m, f}, es), Laws.emitted(M.Name{True{}, m, f}, es), M.Name{False{}, m, f}, M.Name{True{}, m, f})
