import Base
import ./LAWS.bend as Laws
import ./model.bend as M

# Each path of the model equals its spec, by case on the inputs it reads.
def accel_l(+rn: +Maybe<U32>, +al: +Maybe<U32>, +rt: +Maybe<U32>) -> {Laws.spec_accel(rn, al, rt) == M.accel(rn, al, rt) : +Maybe<U32>}:
  match rn al:
    case Some{+c} _:
      {==}
    case None{} None{}:
      {==}
    case None{} Some{+t}:
      {==}

def static_l(+n: U32, nn: Bool, +rn: +Maybe<U32>, +al: +Maybe<U32>, +an: +Maybe<U32>, +at: +Maybe<U32>) -> {Laws.spec_static(n, nn, rn, al, an, at) == M.static(n, nn, rn, al, an, at) : +Maybe<U32>}:
  match nn rn al:
    case True{} _ _:
      {==}
    case False{} Some{+c} _:
      {==}
    case False{} None{} None{}:
      {==}
    case False{} None{} Some{+t}:
      {==}

def render_l(+n: U32, nn: Bool, +rn: +Maybe<U32>, +al: +Maybe<U32>, nt: Bool, +an: +Maybe<U32>, +at: +Maybe<U32>) -> {Laws.spec_render(n, nn, rn, al, nt, an, at) == M.render(n, nn, rn, al, nt, an, at) : +Maybe<U32>}:
  match nn rn al nt:
    case True{} Some{+c} _ _:
      {==}
    case False{} Some{+c} _ _:
      {==}
    case _ None{} None{} _:
      {==}
    case _ None{} Some{+t} True{}:
      {==}
    case _ None{} Some{+t} False{}:
      {==}

def same_l(+r: +Maybe<U32>, +m: U32) -> {M.same(r, m) == Laws.spec_same(r, m) : Bool}:
  match r:
    case None{}:
      {==}
    case Some{+x}:
      {==}

def judge_l(b: Bool, +c: U32, +m: U32) -> {M.agree(b, c, m) == Laws.spec_judge(b, c, m) : M.Out}:
  match b:
    case True{}:
      {==}
    case False{}:
      {==}

def both_l(+a: +Maybe<U32>, +s: +Maybe<U32>, +r: +Maybe<U32>) -> {M.both(a, s, r) == Laws.spec_combine(a, s, r) : M.Out}:
  match a s:
    case None{} None{}:
      {==}
    case None{} Some{+m}:
      {==}
    case Some{+c} None{}:
      {==}
    case Some{+c} Some{+m}:
      %Equal.sym(Bool, M.same(r, m), Laws.spec_same(r, m), same_l(r, m)) : {M.agree(_, c, m) == Laws.spec_judge(Laws.spec_same(r, m), c, m) : M.Out}
      judge_l(Laws.spec_same(r, m), c, m)

def Laws.model_is_spec(n, nn, nt, rn, al, rt, an, at):
  %accel_l(rn, al, rt) : {M.both(_, M.static(n, nn, rn, al, an, at), M.render(n, nn, rn, al, nt, an, at)) == Laws.spec_family(n, nn, nt, rn, al, rt, an, at) : M.Out}
  %static_l(n, nn, rn, al, an, at) : {M.both(Laws.spec_accel(rn, al, rt), _, M.render(n, nn, rn, al, nt, an, at)) == Laws.spec_family(n, nn, nt, rn, al, rt, an, at) : M.Out}
  %render_l(n, nn, rn, al, nt, an, at) : {M.both(Laws.spec_accel(rn, al, rt), Laws.spec_static(n, nn, rn, al, an, at), _) == Laws.spec_family(n, nn, nt, rn, al, rt, an, at) : M.Out}
  both_l(Laws.spec_accel(rn, al, rt), Laws.spec_static(n, nn, rn, al, an, at), Laws.spec_render(n, nn, rn, al, nt, an, at))

def Laws.registered_name_builds_its_class(c, al, rt):
  {==}

def Laws.alias_builds_its_targets_class(t, rt):
  {==}

def Laws.unknown_name_builds_nothing(rt):
  {==}

def Laws.mask_name_renders_itself(n, rn, al, an, at):
  {==}

def Laws.registered_name_renders_its_twin(n, c, al, an, at):
  {==}

def Laws.alias_renders_its_targets_twin(n, t, an, at):
  {==}

def Laws.unknown_name_renders_nothing(n, an, at):
  {==}

def Laws.canonical_twin_is_its_own_render(n, nn, c, al, nt, an, at):
  match nn:
    case True{}:
      {==}
    case False{}:
      {==}

def Laws.alias_twin_is_its_targets_render(n, nn, t, nt, an, at):
  match nt:
    case True{}:
      {==}
    case False{}:
      {==}

def Laws.refused_on_both_paths(r):
  {==}

def Laws.accelerator_only(c, r):
  {==}

def Laws.static_only(m, r):
  {==}

def Laws.one_name_one_family(c, m, r, h):
  %Equal.sym(Bool, M.same(r, m), Laws.spec_same(r, m), same_l(r, m)) : {M.agree(_, c, m) == M.Both{c, m} : M.Out}
  %Equal.sym(Bool, Laws.spec_same(r, m), True{}, h) : {M.agree(_, c, m) == M.Both{c, m} : M.Out}
  {==}

def Laws.two_families_are_split(c, m, r, h):
  %Equal.sym(Bool, M.same(r, m), Laws.spec_same(r, m), same_l(r, m)) : {M.agree(_, c, m) == M.Split{c, m} : M.Out}
  %Equal.sym(Bool, Laws.spec_same(r, m), False{}, h) : {M.agree(_, c, m) == M.Split{c, m} : M.Out}
  {==}
