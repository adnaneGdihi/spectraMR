import Base
import ./model.bend as M

# Intent for strategy dispatch, stated independently of model.bend. What an arm's
# YAML declares is what runs (owner directive 1): an explicit strategy_class is the
# user's word, and training_mode can never replace it. A training_mode written beside
# it must name the same class, or the run refuses: two declarations that disagree are
# never both accepted with one silently dropped (non-negotiable 3). A name that cannot
# be loaded refuses rather than falling back to the next rung, the mode or a default:
# a strategy-table key and a plugin entry point are both final once matched. Owned by
# a human; changes owner-authorised 2026-11-19, for review.
#
# Scope: proved of get_strategy_class's three strategy_class rungs (table, plugin,
# dotted path), each with its import check, the training_mode rung, and the
# agreement check between the two declarations. Class agreement and importability are
# facts Python supplies; the differential test recomputes them from the live table.

def member(+x: U32, xs: +List<U32>) -> Bool:
  match xs:
    case Nil{}:
      False{}
    case Con{h, t}:
      Bool.or(U32.is_eq(x, h), member(x, t))

def when(b: Bool, +p: M.Pick, +q: M.Pick) -> M.Pick:
  match b:
    case True{}:
      p
    case False{}:
      q

def spec_table_hit(+s: U32, +ok: +List<U32>) -> M.Pick:
  when(member(s, ok), M.ByTable{s}, M.Refused{})

def spec_load(+s: U32, +tbl: +List<U32>, +ok: +List<U32>, +plug: +List<U32>, +pok: +List<U32>, +imp: +List<U32>) -> M.Pick:
  when(member(s, tbl), spec_table_hit(s, ok), when(member(s, plug), when(member(s, pok), M.ByPlugin{s}, M.Refused{}), when(member(s, imp), M.ByPath{s}, M.Refused{})))

def spec_explicit(tm: +Maybe<U32>, agree: Bool, +p: M.Pick) -> M.Pick:
  match tm:
    case None{}:
      p
    case Some{+m}:
      when(agree, p, M.Refused{})

def spec_mode(tm: +Maybe<U32>, +tbl: +List<U32>, +ok: +List<U32>) -> M.Pick:
  match tm:
    case None{}:
      M.Refused{}
    case Some{+m}:
      when(member(m, tbl), spec_table_hit(m, ok), M.Refused{})

def spec_select(sc: +Maybe<U32>, tm: +Maybe<U32>, agree: Bool, +tbl: +List<U32>, +ok: +List<U32>, +plug: +List<U32>, +pok: +List<U32>, +imp: +List<U32>) -> M.Pick:
  match sc:
    case Some{+s}:
      spec_explicit(tm, agree, spec_load(s, tbl, ok, plug, pok, imp))
    case None{}:
      spec_mode(tm, tbl, ok)

# The model selects exactly what the intent says, for every declaration.
law model_is_spec:
  for +sc: +Maybe<U32>
  for +tm: +Maybe<U32>
  for agree: Bool
  for +tbl: +List<U32>
  for +ok: +List<U32>
  for +plug: +List<U32>
  for +pok: +List<U32>
  for +imp: +List<U32>
  {M.select(sc, tm, agree, tbl, ok, plug, pok, imp) == spec_select(sc, tm, agree, tbl, ok, plug, pok, imp) : M.Pick}

# The class that runs is the declared strategy_class: a training_mode that names the
# same class changes nothing, whether or not the class loads.
law explicit_wins:
  for +s: U32
  for +tm: +Maybe<U32>
  for +tbl: +List<U32>
  for +ok: +List<U32>
  for +plug: +List<U32>
  for +pok: +List<U32>
  for +imp: +List<U32>
  {M.select(Some{s}, tm, True{}, tbl, ok, plug, pok, imp) == M.select(Some{s}, None{}, False{}, tbl, ok, plug, pok, imp) : M.Pick}

# A training_mode beside a strategy_class that names another class (or none) refuses:
# the two declarations are never both accepted with one of them silently dropped.
law conflicting_mode_refuses:
  for +s: U32
  for +m: U32
  for +tbl: +List<U32>
  for +ok: +List<U32>
  for +plug: +List<U32>
  for +pok: +List<U32>
  for +imp: +List<U32>
  {M.select(Some{s}, Some{m}, False{}, tbl, ok, plug, pok, imp) == M.Refused{} : M.Pick}

# A plugin never shadows a static-table name whose class imports.
law table_outranks_plugin:
  for +s: U32
  for +tm: +Maybe<U32>
  for +tbl: +List<U32>
  for +ok: +List<U32>
  for +plug: +List<U32>
  for +pok: +List<U32>
  for +imp: +List<U32>
  for hr: {member(s, tbl) == True{} : Bool}
  for hk: {member(s, ok) == True{} : Bool}
  {M.select(Some{s}, tm, True{}, tbl, ok, plug, pok, imp) == M.ByTable{s} : M.Pick}

# A table key whose class does not import refuses: it never falls through to a
# plugin or a dotted path of the same name.
law table_key_never_falls_through:
  for +s: U32
  for +tm: +Maybe<U32>
  for agree: Bool
  for +tbl: +List<U32>
  for +ok: +List<U32>
  for +plug: +List<U32>
  for +pok: +List<U32>
  for +imp: +List<U32>
  for hr: {member(s, tbl) == True{} : Bool}
  for hk: {member(s, ok) == False{} : Bool}
  {M.select(Some{s}, tm, agree, tbl, ok, plug, pok, imp) == M.Refused{} : M.Pick}

# A plugin name whose entry-point path does not import refuses: it never falls
# through to a dotted path of the same name or to a default.
law plugin_needs_import:
  for +s: U32
  for +tm: +Maybe<U32>
  for agree: Bool
  for +tbl: +List<U32>
  for +ok: +List<U32>
  for +plug: +List<U32>
  for +pok: +List<U32>
  for +imp: +List<U32>
  for ht: {member(s, tbl) == False{} : Bool}
  for hp: {member(s, plug) == True{} : Bool}
  for hk: {member(s, pok) == False{} : Bool}
  {M.select(Some{s}, tm, agree, tbl, ok, plug, pok, imp) == M.Refused{} : M.Pick}

# training_mode alone resolves through the static table only: plugins and import
# paths play no part in it.
law mode_uses_static_table_only:
  for +tm: +Maybe<U32>
  for agree: Bool
  for +tbl: +List<U32>
  for +ok: +List<U32>
  for +plug: +List<U32>
  for +pok: +List<U32>
  for +imp: +List<U32>
  {M.select(None{}, tm, agree, tbl, ok, plug, pok, imp) == M.select(None{}, tm, False{}, tbl, ok, [], [], []) : M.Pick}

# Declaring nothing refuses; there is no default strategy.
law nothing_declared_refuses:
  for agree: Bool
  for +tbl: +List<U32>
  for +ok: +List<U32>
  for +plug: +List<U32>
  for +pok: +List<U32>
  for +imp: +List<U32>
  {M.select(None{}, None{}, agree, tbl, ok, plug, pok, imp) == M.Refused{} : M.Pick}

# A strategy_class that is no table key, no plugin and no importable path refuses:
# an unknown name never gets a default class (non-negotiable 3).
law unknown_strategy_class_refuses:
  for +s: U32
  for +tm: +Maybe<U32>
  for agree: Bool
  for +tbl: +List<U32>
  for +ok: +List<U32>
  for +plug: +List<U32>
  for +pok: +List<U32>
  for +imp: +List<U32>
  for ht: {member(s, tbl) == False{} : Bool}
  for hp: {member(s, plug) == False{} : Bool}
  for hi: {member(s, imp) == False{} : Bool}
  {M.select(Some{s}, tm, agree, tbl, ok, plug, pok, imp) == M.Refused{} : M.Pick}

# A training_mode that is no table key refuses.
law unknown_training_mode_refuses:
  for +m: U32
  for agree: Bool
  for +tbl: +List<U32>
  for +ok: +List<U32>
  for +plug: +List<U32>
  for +pok: +List<U32>
  for +imp: +List<U32>
  for ht: {member(m, tbl) == False{} : Bool}
  {M.select(None{}, Some{m}, agree, tbl, ok, plug, pok, imp) == M.Refused{} : M.Pick}
