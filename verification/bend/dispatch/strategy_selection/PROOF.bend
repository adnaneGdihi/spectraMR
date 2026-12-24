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

# A spec membership fact, as a fact about the model's elem: lets each law be proven
# against the model directly, without model_is_spec.
def elem_is(+x: U32, xs: +List<U32>, b: Bool, h: {Laws.member(x, xs) == b : Bool}) -> {M.elem(x, xs) == b : Bool}:
  %Equal.sym(Bool, M.elem(x, xs), Laws.member(x, xs), elem_member(x, xs)) : {_ == b : Bool}
  h

# or_else and when agree for every flag, given agreeing branches.
def ow2(b: Bool, +p: M.Pick, +p2: M.Pick, +q: M.Pick, +r: M.Pick, hp: {p == p2 : M.Pick}, hq: {q == r : M.Pick}) -> {M.or_else(b, p, q) == Laws.when(b, p2, r) : M.Pick}:
  match b:
    case True{}:
      hp
    case False{}:
      hq

def hit_spec(+s: U32, +ok: +List<U32>) -> {M.table_hit(s, ok) == Laws.spec_table_hit(s, ok) : M.Pick}:
  %elem_member(s, ok) : {M.or_else(M.elem(s, ok), M.ByTable{s}, M.Refused{}) == Laws.when(_, M.ByTable{s}, M.Refused{}) : M.Pick}
  ow2(M.elem(s, ok), M.ByTable{s}, M.ByTable{s}, M.Refused{}, M.Refused{}, {==}, {==})

def plugin_spec(+s: U32, +pok: +List<U32>) -> {M.plugin_hit(s, pok) == Laws.when(Laws.member(s, pok), M.ByPlugin{s}, M.Refused{}) : M.Pick}:
  %elem_member(s, pok) : {M.or_else(M.elem(s, pok), M.ByPlugin{s}, M.Refused{}) == Laws.when(_, M.ByPlugin{s}, M.Refused{}) : M.Pick}
  ow2(M.elem(s, pok), M.ByPlugin{s}, M.ByPlugin{s}, M.Refused{}, M.Refused{}, {==}, {==})

def load_spec(+s: U32, +tbl: +List<U32>, +ok: +List<U32>, +plug: +List<U32>, +pok: +List<U32>, +imp: +List<U32>) -> {M.load(s, tbl, ok, plug, pok, imp) == Laws.spec_load(s, tbl, ok, plug, pok, imp) : M.Pick}:
  %elem_member(s, tbl) : {M.load(s, tbl, ok, plug, pok, imp) == Laws.when(_, Laws.spec_table_hit(s, ok), Laws.when(Laws.member(s, plug), Laws.when(Laws.member(s, pok), M.ByPlugin{s}, M.Refused{}), Laws.when(Laws.member(s, imp), M.ByPath{s}, M.Refused{}))) : M.Pick}
  %elem_member(s, plug) : {M.load(s, tbl, ok, plug, pok, imp) == Laws.when(M.elem(s, tbl), Laws.spec_table_hit(s, ok), Laws.when(_, Laws.when(Laws.member(s, pok), M.ByPlugin{s}, M.Refused{}), Laws.when(Laws.member(s, imp), M.ByPath{s}, M.Refused{}))) : M.Pick}
  %elem_member(s, imp) : {M.load(s, tbl, ok, plug, pok, imp) == Laws.when(M.elem(s, tbl), Laws.spec_table_hit(s, ok), Laws.when(M.elem(s, plug), Laws.when(Laws.member(s, pok), M.ByPlugin{s}, M.Refused{}), Laws.when(_, M.ByPath{s}, M.Refused{}))) : M.Pick}
  ow2(M.elem(s, tbl), M.table_hit(s, ok), Laws.spec_table_hit(s, ok), M.or_else(M.elem(s, plug), M.plugin_hit(s, pok), M.or_else(M.elem(s, imp), M.ByPath{s}, M.Refused{})), Laws.when(M.elem(s, plug), Laws.when(Laws.member(s, pok), M.ByPlugin{s}, M.Refused{}), Laws.when(M.elem(s, imp), M.ByPath{s}, M.Refused{})), hit_spec(s, ok), ow2(M.elem(s, plug), M.plugin_hit(s, pok), Laws.when(Laws.member(s, pok), M.ByPlugin{s}, M.Refused{}), M.or_else(M.elem(s, imp), M.ByPath{s}, M.Refused{}), Laws.when(M.elem(s, imp), M.ByPath{s}, M.Refused{}), plugin_spec(s, pok), ow2(M.elem(s, imp), M.ByPath{s}, M.ByPath{s}, M.Refused{}, M.Refused{}, {==}, {==})))

def beside_spec(tm: +Maybe<U32>, agree: Bool, +p: M.Pick, +p2: M.Pick, hp: {p == p2 : M.Pick}) -> {M.beside(tm, agree, p) == Laws.spec_explicit(tm, agree, p2) : M.Pick}:
  match tm:
    case None{}:
      hp
    case Some{+m}:
      ow2(agree, p, p2, M.Refused{}, M.Refused{}, hp, {==})

def Laws.model_is_spec(sc, tm, agree, tbl, ok, plug, pok, imp):
  match sc:
    case Some{+s}:
      beside_spec(tm, agree, M.load(s, tbl, ok, plug, pok, imp), Laws.spec_load(s, tbl, ok, plug, pok, imp), load_spec(s, tbl, ok, plug, pok, imp))
    case None{}:
      match tm:
        case None{}:
          {==}
        case Some{+m}:
          %elem_member(m, tbl) : {M.or_else(M.elem(m, tbl), M.table_hit(m, ok), M.Refused{}) == Laws.when(_, Laws.spec_table_hit(m, ok), M.Refused{}) : M.Pick}
          ow2(M.elem(m, tbl), M.table_hit(m, ok), Laws.spec_table_hit(m, ok), M.Refused{}, M.Refused{}, hit_spec(m, ok), {==})

# The laws below are proven against the model directly (no model_is_spec), so each
# rejects the bug it names on its own.

# An agreeing training_mode leaves the explicit pick as it is.
def beside_agree(tm: +Maybe<U32>, +p: M.Pick) -> {M.beside(tm, True{}, p) == p : M.Pick}:
  match tm:
    case None{}:
      {==}
    case Some{+m}:
      {==}

def beside_none(tm: +Maybe<U32>, agree: Bool) -> {M.beside(tm, agree, M.Refused{}) == M.Refused{} : M.Pick}:
  match tm:
    case None{}:
      {==}
    case Some{+m}:
      match agree:
        case True{}:
          {==}
        case False{}:
          {==}

# A refused load stays refused whatever training_mode sits beside it.
def beside_refused(tm: +Maybe<U32>, agree: Bool, +p: M.Pick, hp: {p == M.Refused{} : M.Pick}) -> {M.beside(tm, agree, p) == M.Refused{} : M.Pick}:
  %Equal.sym(M.Pick, p, M.Refused{}, hp) : {M.beside(tm, agree, _) == M.Refused{} : M.Pick}
  beside_none(tm, agree)

def Laws.explicit_wins(s, tm, tbl, ok, plug, pok, imp):
  beside_agree(tm, M.load(s, tbl, ok, plug, pok, imp))

def Laws.conflicting_mode_refuses(s, m, tbl, ok, plug, pok, imp):
  {==}

def load_table_hit(+s: U32, +tbl: +List<U32>, +ok: +List<U32>, +plug: +List<U32>, +pok: +List<U32>, +imp: +List<U32>, hr: {Laws.member(s, tbl) == True{} : Bool}, hk: {Laws.member(s, ok) == True{} : Bool}) -> {M.load(s, tbl, ok, plug, pok, imp) == M.ByTable{s} : M.Pick}:
  %Equal.sym(Bool, M.elem(s, tbl), True{}, elem_is(s, tbl, True{}, hr)) : {M.or_else(_, M.table_hit(s, ok), M.or_else(M.elem(s, plug), M.plugin_hit(s, pok), M.or_else(M.elem(s, imp), M.ByPath{s}, M.Refused{}))) == M.ByTable{s} : M.Pick}
  %Equal.sym(Bool, M.elem(s, ok), True{}, elem_is(s, ok, True{}, hk)) : {M.or_else(_, M.ByTable{s}, M.Refused{}) == M.ByTable{s} : M.Pick}
  {==}

def Laws.table_outranks_plugin(s, tm, tbl, ok, plug, pok, imp, hr, hk):
  %Equal.sym(M.Pick, M.beside(tm, True{}, M.load(s, tbl, ok, plug, pok, imp)), M.load(s, tbl, ok, plug, pok, imp), beside_agree(tm, M.load(s, tbl, ok, plug, pok, imp))) : {_ == M.ByTable{s} : M.Pick}
  load_table_hit(s, tbl, ok, plug, pok, imp, hr, hk)

def load_table_broken(+s: U32, +tbl: +List<U32>, +ok: +List<U32>, +plug: +List<U32>, +pok: +List<U32>, +imp: +List<U32>, hr: {Laws.member(s, tbl) == True{} : Bool}, hk: {Laws.member(s, ok) == False{} : Bool}) -> {M.load(s, tbl, ok, plug, pok, imp) == M.Refused{} : M.Pick}:
  %Equal.sym(Bool, M.elem(s, tbl), True{}, elem_is(s, tbl, True{}, hr)) : {M.or_else(_, M.table_hit(s, ok), M.or_else(M.elem(s, plug), M.plugin_hit(s, pok), M.or_else(M.elem(s, imp), M.ByPath{s}, M.Refused{}))) == M.Refused{} : M.Pick}
  %Equal.sym(Bool, M.elem(s, ok), False{}, elem_is(s, ok, False{}, hk)) : {M.or_else(_, M.ByTable{s}, M.Refused{}) == M.Refused{} : M.Pick}
  {==}

def Laws.table_key_never_falls_through(s, tm, agree, tbl, ok, plug, pok, imp, hr, hk):
  beside_refused(tm, agree, M.load(s, tbl, ok, plug, pok, imp), load_table_broken(s, tbl, ok, plug, pok, imp, hr, hk))

def load_plugin_broken(+s: U32, +tbl: +List<U32>, +ok: +List<U32>, +plug: +List<U32>, +pok: +List<U32>, +imp: +List<U32>, ht: {Laws.member(s, tbl) == False{} : Bool}, hp: {Laws.member(s, plug) == True{} : Bool}, hk: {Laws.member(s, pok) == False{} : Bool}) -> {M.load(s, tbl, ok, plug, pok, imp) == M.Refused{} : M.Pick}:
  %Equal.sym(Bool, M.elem(s, tbl), False{}, elem_is(s, tbl, False{}, ht)) : {M.or_else(_, M.table_hit(s, ok), M.or_else(M.elem(s, plug), M.plugin_hit(s, pok), M.or_else(M.elem(s, imp), M.ByPath{s}, M.Refused{}))) == M.Refused{} : M.Pick}
  %Equal.sym(Bool, M.elem(s, plug), True{}, elem_is(s, plug, True{}, hp)) : {M.or_else(_, M.plugin_hit(s, pok), M.or_else(M.elem(s, imp), M.ByPath{s}, M.Refused{})) == M.Refused{} : M.Pick}
  %Equal.sym(Bool, M.elem(s, pok), False{}, elem_is(s, pok, False{}, hk)) : {M.or_else(_, M.ByPlugin{s}, M.Refused{}) == M.Refused{} : M.Pick}
  {==}

def Laws.plugin_needs_import(s, tm, agree, tbl, ok, plug, pok, imp, ht, hp, hk):
  beside_refused(tm, agree, M.load(s, tbl, ok, plug, pok, imp), load_plugin_broken(s, tbl, ok, plug, pok, imp, ht, hp, hk))

def Laws.mode_uses_static_table_only(tm, agree, tbl, ok, plug, pok, imp):
  {==}

def Laws.nothing_declared_refuses(agree, tbl, ok, plug, pok, imp):
  {==}

def load_unknown(+s: U32, +tbl: +List<U32>, +ok: +List<U32>, +plug: +List<U32>, +pok: +List<U32>, +imp: +List<U32>, ht: {Laws.member(s, tbl) == False{} : Bool}, hp: {Laws.member(s, plug) == False{} : Bool}, hi: {Laws.member(s, imp) == False{} : Bool}) -> {M.load(s, tbl, ok, plug, pok, imp) == M.Refused{} : M.Pick}:
  %Equal.sym(Bool, M.elem(s, tbl), False{}, elem_is(s, tbl, False{}, ht)) : {M.or_else(_, M.table_hit(s, ok), M.or_else(M.elem(s, plug), M.plugin_hit(s, pok), M.or_else(M.elem(s, imp), M.ByPath{s}, M.Refused{}))) == M.Refused{} : M.Pick}
  %Equal.sym(Bool, M.elem(s, plug), False{}, elem_is(s, plug, False{}, hp)) : {M.or_else(_, M.plugin_hit(s, pok), M.or_else(M.elem(s, imp), M.ByPath{s}, M.Refused{})) == M.Refused{} : M.Pick}
  %Equal.sym(Bool, M.elem(s, imp), False{}, elem_is(s, imp, False{}, hi)) : {M.or_else(_, M.ByPath{s}, M.Refused{}) == M.Refused{} : M.Pick}
  {==}

def Laws.unknown_strategy_class_refuses(s, tm, agree, tbl, ok, plug, pok, imp, ht, hp, hi):
  beside_refused(tm, agree, M.load(s, tbl, ok, plug, pok, imp), load_unknown(s, tbl, ok, plug, pok, imp, ht, hp, hi))

def Laws.unknown_training_mode_refuses(m, agree, tbl, ok, plug, pok, imp, ht):
  %Equal.sym(Bool, M.elem(m, tbl), False{}, elem_is(m, tbl, False{}, ht)) : {M.or_else(_, M.table_hit(m, ok), M.Refused{}) == M.Refused{} : M.Pick}
  {==}
