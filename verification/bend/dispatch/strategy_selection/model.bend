import Base

# TrainingStrategyFactory.get_strategy_class as a decision. `training.strategy_class`
# (sc) is tried first: the static short-name table, then plugin entry-points, then
# an importable dotted path. Otherwise `training.training_mode` (tm) resolves through
# the static table only. A table key is final: if its class does not import (it is
# not in `ok`) the factory refuses rather than trying the next rung; a plugin name is
# final in the same way (`pok`: the plugin names whose path imports). A training_mode
# beside a strategy_class is admitted only when it names the same class (`agree`).
# Importability and class agreement are facts Python supplies.

type Pick is Data:
  ByTable{name: U32}
  ByPlugin{name: U32}
  ByPath{name: U32}
  Refused{}

def elem(+x: U32, xs: +List<U32>) -> Bool:
  match xs:
    case Nil{}:
      False{}
    case Con{+h, +t}:
      U32.is_eq(x, h) || elem(x, t)

def or_else(b: Bool, +p: Pick, +q: Pick) -> Pick:
  match b:
    case True{}:
      p
    case False{}:
      q

def table_hit(+s: U32, +ok: +List<U32>) -> Pick:
  or_else(elem(s, ok), ByTable{s}, Refused{})

def plugin_hit(+s: U32, +pok: +List<U32>) -> Pick:
  or_else(elem(s, pok), ByPlugin{s}, Refused{})

def load(+s: U32, +tbl: +List<U32>, +ok: +List<U32>, +plug: +List<U32>, +pok: +List<U32>, +imp: +List<U32>) -> Pick:
  or_else(elem(s, tbl), table_hit(s, ok), or_else(elem(s, plug), plugin_hit(s, pok), or_else(elem(s, imp), ByPath{s}, Refused{})))

def beside(tm: +Maybe<U32>, agree: Bool, +p: Pick) -> Pick:
  match tm:
    case None{}:
      p
    case Some{+m}:
      or_else(agree, p, Refused{})

def by_mode(tm: +Maybe<U32>, +tbl: +List<U32>, +ok: +List<U32>) -> Pick:
  match tm:
    case None{}:
      Refused{}
    case Some{+m}:
      or_else(elem(m, tbl), table_hit(m, ok), Refused{})

def select(sc: +Maybe<U32>, +tm: +Maybe<U32>, agree: Bool, +tbl: +List<U32>, +ok: +List<U32>, +plug: +List<U32>, +pok: +List<U32>, +imp: +List<U32>) -> Pick:
  match sc:
    case Some{+s}:
      beside(tm, agree, load(s, tbl, ok, plug, pok, imp))
    case None{}:
      by_mode(tm, tbl, ok)
