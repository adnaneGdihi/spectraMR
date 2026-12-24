import Base

# BaseTrainingStrategy._live_or_static_weight (strategies/base.py) as a decision: the
# weight a strategy applies to a term it computes inline when the term can be declared
# on two surfaces, `losses.*` (the weight table) and the strategy's own training block.
# Python supplies each weight as a value id (equal ids, equal weights): the table's
# declared value or none, the block's static value, and the live weight
# `_live_loss_weight` resolves for the term (schedule over warm-up over declared).

type Decl is Data:
  Undeclared{}
  Declared{v: U32}

type Applied is Data:
  Refused{}
  Applies{w: U32}

def when(b: Bool, +p: Applied, +q: Applied) -> Applied:
  match b:
    case True{}:
      p
    case False{}:
      q

def weigh(d: Decl, +s: U32, +live: U32) -> Applied:
  match d:
    case Undeclared{}:
      Applies{s}
    case Declared{+v}:
      when(U32.is_eq(v, s), Applies{live}, Refused{})
