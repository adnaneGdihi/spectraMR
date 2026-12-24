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

# A spec membership fact, as a fact about the model's elem: lets each route law be
# proven against the model directly, without model_is_spec.
def elem_is(+x: U32, xs: +List<U32>, b: Bool, h: {Laws.member(x, xs) == b : Bool}) -> {M.elem(x, xs) == b : Bool}:
  %Equal.sym(Bool, M.elem(x, xs), Laws.member(x, xs), elem_member(x, xs)) : {_ == b : Bool}
  h

def hit_when(b: Bool, +k: U32) -> {M.hit(b, k) == Laws.when(b, M.Picked{k}, M.Absent{}) : M.Read}:
  match b:
    case True{}:
      {==}
    case False{}:
      {==}

def prefer_when(b: Bool, +k: U32, +r: M.Read) -> {M.prefer(b, k, r) == Laws.when(b, M.Picked{k}, r) : M.Read}:
  match b:
    case True{}:
      {==}
    case False{}:
      {==}

def lookup_spec(+d: U32, +ps: +List<U32>) -> {M.lookup(d, ps) == Laws.spec_lookup(d, ps) : M.Read}:
  %elem_member(d, ps) : {M.hit(M.elem(d, ps), d) == Laws.when(_, M.Picked{d}, M.Absent{}) : M.Read}
  hit_when(M.elem(d, ps), d)

def pref_spec(fam: +List<U32>, +ps: +List<U32>) -> {M.first_present(fam, ps) == Laws.spec_preferred(fam, ps) : M.Read}:
  match fam:
    case Nil{}:
      {==}
    case Con{+h, +t}:
      %pref_spec(t, ps) : {M.prefer(M.elem(h, ps), h, M.first_present(t, ps)) == Laws.when(Laws.member(h, ps), M.Picked{h}, _) : M.Read}
      %elem_member(h, ps) : {M.prefer(M.elem(h, ps), h, M.first_present(t, ps)) == Laws.when(_, M.Picked{h}, M.first_present(t, ps)) : M.Read}
      prefer_when(M.elem(h, ps), h, M.first_present(t, ps))

def bound_spec(b: Bool, +d: U32, +ps: +List<U32>, +fam: +List<U32>) -> {M.bound(b, d, ps, fam) == Laws.when(b, Laws.spec_preferred(fam, ps), Laws.spec_lookup(d, ps)) : M.Read}:
  match b:
    case True{}:
      pref_spec(fam, ps)
    case False{}:
      lookup_spec(d, ps)

def resolved_spec(ok: Bool, +fam: +List<U32>, +ps: +List<U32>) -> {M.resolved(ok, fam, ps) == Laws.when(ok, Laws.spec_preferred(fam, ps), M.Refused{}) : M.Read}:
  match ok:
    case True{}:
      pref_spec(fam, ps)
    case False{}:
      {==}

def checked_spec(ok: Bool, +d: U32, +ps: +List<U32>) -> {M.checked(ok, d, ps) == Laws.when(ok, Laws.spec_lookup(d, ps), M.Refused{}) : M.Read}:
  match ok:
    case True{}:
      lookup_spec(d, ps)
    case False{}:
      {==}

def dict_read_spec(b: Bool, +d: U32, +ps: +List<U32>, +fam: +List<U32>, ok: Bool) -> {M.dict_read(b, d, ps, fam, ok) == Laws.when(ok, Laws.when(b, Laws.spec_preferred(fam, ps), Laws.spec_lookup(d, ps)), M.Refused{}) : M.Read}:
  match b:
    case True{}:
      resolved_spec(ok, fam, ps)
    case False{}:
      checked_spec(ok, d, ps)

# A mapping resolve_coil_maps refuses answers no field, coil spelling or not.
def dict_refused(b: Bool, +d: U32, +ps: +List<U32>, +fam: +List<U32>) -> {M.dict_read(b, d, ps, fam, False{}) == M.Refused{} : M.Read}:
  match b:
    case True{}:
      {==}
    case False{}:
      {==}

def Laws.model_is_spec(box, d, ps, fam, ok):
  match box:
    case M.Mapping{}:
      %elem_member(d, fam) : {M.dict_read(M.elem(d, fam), d, ps, fam, ok) == Laws.when(ok, Laws.when(_, Laws.spec_preferred(fam, ps), Laws.spec_lookup(d, ps)), M.Refused{}) : M.Read}
      dict_read_spec(M.elem(d, fam), d, ps, fam, ok)
    case M.Batch{}:
      match ok:
        case True{}:
          %elem_member(d, fam) : {M.bound(M.elem(d, fam), d, ps, fam) == Laws.when(_, Laws.spec_preferred(fam, ps), Laws.spec_lookup(d, ps)) : M.Read}
          bound_spec(M.elem(d, fam), d, ps, fam)
        case False{}:
          {==}

# The route laws below are proven against the model directly (no model_is_spec), so
# each rejects the bug it names on its own.

def Laws.mapping_picks_the_declared_field(d, ps, fam, hp, hf):
  %Equal.sym(Bool, M.elem(d, fam), False{}, elem_is(d, fam, False{}, hf)) : {M.dict_read(_, d, ps, fam, True{}) == M.Picked{d} : M.Read}
  %Equal.sym(Bool, M.elem(d, ps), True{}, elem_is(d, ps, True{}, hp)) : {M.hit(_, d) == M.Picked{d} : M.Read}
  {==}

def Laws.mapping_absent_field_is_absent(d, ps, fam, hp, hf):
  %Equal.sym(Bool, M.elem(d, fam), False{}, elem_is(d, fam, False{}, hf)) : {M.dict_read(_, d, ps, fam, True{}) == M.Absent{} : M.Read}
  %Equal.sym(Bool, M.elem(d, ps), False{}, elem_is(d, ps, False{}, hp)) : {M.hit(_, d) == M.Absent{} : M.Read}
  {==}

def Laws.batch_picks_the_declared_field(d, ps, fam, hp, hf):
  %Equal.sym(Bool, M.elem(d, fam), False{}, elem_is(d, fam, False{}, hf)) : {M.bound(_, d, ps, fam) == M.Picked{d} : M.Read}
  %Equal.sym(Bool, M.elem(d, ps), True{}, elem_is(d, ps, True{}, hp)) : {M.hit(_, d) == M.Picked{d} : M.Read}
  {==}

def Laws.batch_absent_field_is_absent(d, ps, fam, hp, hf):
  %Equal.sym(Bool, M.elem(d, fam), False{}, elem_is(d, fam, False{}, hf)) : {M.bound(_, d, ps, fam) == M.Absent{} : M.Read}
  %Equal.sym(Bool, M.elem(d, ps), False{}, elem_is(d, ps, False{}, hp)) : {M.hit(_, d) == M.Absent{} : M.Read}
  {==}

def Laws.coil_spelling_reads_the_bound_alias(d, ps, fam, hf):
  %Equal.sym(Bool, M.elem(d, fam), True{}, elem_is(d, fam, True{}, hf)) : {M.bound(_, d, ps, fam) == Laws.spec_preferred(fam, ps) : M.Read}
  pref_spec(fam, ps)

def Laws.absent_coil_maps_are_absent(d, ps, fam, hf, hn):
  %Equal.sym(Bool, M.elem(d, fam), True{}, elem_is(d, fam, True{}, hf)) : {M.bound(_, d, ps, fam) == M.Absent{} : M.Read}
  %Equal.sym(M.Read, M.first_present(fam, ps), Laws.spec_preferred(fam, ps), pref_spec(fam, ps)) : {_ == M.Absent{} : M.Read}
  hn

def Laws.refused_batch_is_never_read(box, d, ps, fam):
  match box:
    case M.Mapping{}:
      dict_refused(M.elem(d, fam), d, ps, fam)
    case M.Batch{}:
      {==}

def Laws.batch_agrees_with_its_mapping(d, ps, fam, hf):
  %Equal.sym(Bool, M.elem(d, fam), False{}, elem_is(d, fam, False{}, hf)) : {M.dict_read(_, d, ps, fam, True{}) == M.bound(_, d, ps, fam) : M.Read}
  {==}

def Laws.coil_spelling_agrees_across_containers(d, ps, fam, hf):
  %Equal.sym(Bool, M.elem(d, fam), True{}, elem_is(d, fam, True{}, hf)) : {M.dict_read(_, d, ps, fam, True{}) == M.bound(_, d, ps, fam) : M.Read}
  {==}
