import Base

# Weight-decay exclusion (infrastructure/training/weight_decay_exclusion.py) as decisions:
# - visit: one (module, parameter) visit of classify_parameters, from the facts Python
#   supplies: requires_grad, in attention_gammas, numel == 1, the production _tokens of
#   the leaf name and the leaf itself (as character codes), the module is a torch norm
#   layer, ndim == 1, the module class's weight_decay_category, and which of the four
#   categories (gamma, position, bias, norm) the knob declares;
# - collect: the visits in model.modules() order folded into id -> label, a parameter
#   keeping the label of its first classifying visit;
# - verdict: apply_weight_decay_exclusion refuses when nothing matched;
# - split: one optimizer group split into its decayed part and a weight_decay = 0 sibling.

type Cat is Data:
  Gamma{}
  Position{}
  Bias{}
  Norm{}

type Decl is Data:
  Undeclared{}
  Declares{c: Cat}
  Invalid{}

type Label is Data:
  LGamma{}
  LPosition{}
  LBias{}
  LNormLayer{}
  LOneDim{}
  Unclassified{}
  Refused{}

def str_eq(a: +List<U32>, b: +List<U32>) -> Bool:
  match a:
    case Nil{}:
      match b:
        case Nil{}:
          True{}
        case Con{+h2, +t2}:
          False{}
    case Con{+h, +t}:
      match b:
        case Nil{}:
          False{}
        case Con{+h2, +t2}:
          Bool.and(U32.is_eq(h, h2), str_eq(t, t2))

def has(toks: +List<+List<U32>>, +w: +List<U32>) -> Bool:
  match toks:
    case Nil{}:
      False{}
    case Con{+h, +t}:
      Bool.or(str_eq(h, w), has(t, w))

def word_pos() -> +List<U32>:
  [112, 111, 115]

def word_position() -> +List<U32>:
  [112, 111, 115, 105, 116, 105, 111, 110]

def word_bias() -> +List<U32>:
  [98, 105, 97, 115]

def word_mask_token() -> +List<U32>:
  [109, 97, 115, 107, 95, 116, 111, 107, 101, 110]

# A pos or position token, or the leaf mask_token.
def pos_fit(+toks: +List<+List<U32>>, leaf: +List<U32>) -> Bool:
  Bool.or(has(toks, word_pos()), Bool.or(has(toks, word_position()), str_eq(leaf, word_mask_token())))

def bias_fit(toks: +List<+List<U32>>) -> Bool:
  has(toks, word_bias())

def is_cat(d: Decl, c: Cat) -> Bool:
  match d:
    case Undeclared{}:
      False{}
    case Invalid{}:
      False{}
    case Declares{e}:
      match e c:
        case Gamma{} Gamma{}:
          True{}
        case Position{} Position{}:
          True{}
        case Bias{} Bias{}:
          True{}
        case Norm{} Norm{}:
          True{}
        case _ _:
          False{}

# The first declared category that fits, in precedence order; a declared class category
# fits its own parameters.
def decide(+gfit: Bool, +pfit: Bool, +bfit: Bool, +isn: Bool, +nd1: Bool, +d: Decl, +cg: Bool, +cp: Bool, +cb: Bool, +cn: Bool) -> Label:
  Bool.pick(Label, Bool.and(cg, Bool.or(gfit, is_cat(d, Gamma{}))), LGamma{}, Bool.pick(Label, Bool.and(cp, Bool.or(pfit, is_cat(d, Position{}))), LPosition{}, Bool.pick(Label, Bool.and(cb, Bool.or(bfit, is_cat(d, Bias{}))), LBias{}, Bool.pick(Label, Bool.and(cn, Bool.or(Bool.or(isn, Bool.and(nd1, Bool.not(bfit))), is_cat(d, Norm{}))), Bool.pick(Label, isn, LNormLayer{}, LOneDim{}), Unclassified{}))))

def invalid(d: Decl) -> Bool:
  match d:
    case Invalid{}:
      True{}
    case Undeclared{}:
      False{}
    case Declares{c}:
      False{}

def visit(+req: Bool, +gid: Bool, +one: Bool, +toks: +List<+List<U32>>, leaf: +List<U32>, +isn: Bool, +nd1: Bool, +d: Decl, +cg: Bool, +cp: Bool, +cb: Bool, +cn: Bool) -> Label:
  Bool.pick(Label, invalid(d), Refused{}, Bool.pick(Label, req, decide(Bool.or(gid, one), pos_fit(toks, leaf), bias_fit(toks), isn, nd1, d, cg, cp, cb, cn), Unclassified{}))

# --- collecting the visits --------------------------------------------------------------

type Tagged is Data:
  Tagged{pid: Nat, l: Label}

type Out is Data:
  Entries{es: +List<Tagged>}
  Raised{}

def mem(+x: Nat, xs: +List<Nat>) -> Bool:
  match xs:
    case Nil{}:
      False{}
    case Con{+h, +t}:
      Bool.or(Nat.is_eq(x, h), mem(x, t))

def cons(+e: Tagged, o: Out) -> Out:
  match o:
    case Entries{es}:
      Entries{Con{e, es}}
    case Raised{}:
      Raised{}

def classifies(l: Label) -> Bool:
  match l:
    case Unclassified{}:
      False{}
    case Refused{}:
      False{}
    case LGamma{}:
      True{}
    case LPosition{}:
      True{}
    case LBias{}:
      True{}
    case LNormLayer{}:
      True{}
    case LOneDim{}:
      True{}

def refuses(l: Label) -> Bool:
  match l:
    case Refused{}:
      True{}
    case Unclassified{}:
      False{}
    case LGamma{}:
      False{}
    case LPosition{}:
      False{}
    case LBias{}:
      False{}
    case LNormLayer{}:
      False{}
    case LOneDim{}:
      False{}

def stop(b: Bool, +o: Out) -> Out:
  match b:
    case True{}:
      Raised{}
    case False{}:
      o

# A Refused visit raises; a classifying visit of a parameter not yet found is kept.
def collect(ts: +List<Tagged>, +found: +List<Nat>) -> Out:
  match ts:
    case Nil{}:
      Entries{[]}
    case Con{+h, +t}:
      match h:
        case Tagged{+p, +l}:
          stop(refuses(l), Bool.pick(Out, Bool.and(classifies(l), Bool.not(mem(p, found))), cons(Tagged{p, l}, collect(t, Con{p, found})), collect(t, found)))

type Verdict is Data:
  Applied{}
  Rejected{}

def verdict(o: Out) -> Verdict:
  match o:
    case Raised{}:
      Rejected{}
    case Entries{es}:
      match es:
        case Nil{}:
          Rejected{}
        case Con{h, t}:
          Applied{}

# --- splitting a group --------------------------------------------------------------------

type P is Data:
  P{id: Nat, ex: Bool}

# Whether the group's weight_decay is kept or set to 0 on the sibling.
type WD is Data:
  Kept{}
  Zeroed{}

type Group is Data:
  Group{keys: +List<U32>, wd: WD, ps: +List<Nat>}

def ids(ps: +List<P>) -> +List<Nat>:
  match ps:
    case Nil{}:
      []
    case Con{+h, +t}:
      match h:
        case P{+i, +e}:
          Con{i, ids(t)}

def pick(b: Bool, +i: Nat, +rest: +List<Nat>) -> +List<Nat>:
  match b:
    case True{}:
      Con{i, rest}
    case False{}:
      rest

def decayed(ps: +List<P>) -> +List<Nat>:
  match ps:
    case Nil{}:
      []
    case Con{+h, +t}:
      match h:
        case P{+i, +e}:
          pick(Bool.not(e), i, decayed(t))

def excluded(ps: +List<P>) -> +List<Nat>:
  match ps:
    case Nil{}:
      []
    case Con{+h, +t}:
      match h:
        case P{+i, +e}:
          pick(e, i, excluded(t))

def arrange(wd0: Bool, ex: +List<Nat>, dec: +List<Nat>, +keys: +List<U32>, +every: +List<Nat>) -> +List<Group>:
  match wd0:
    case True{}:
      [Group{keys, Kept{}, every}]
    case False{}:
      match ex:
        case Nil{}:
          [Group{keys, Kept{}, every}]
        case Con{+h, +t}:
          match dec:
            case Nil{}:
              [Group{keys, Zeroed{}, Con{h, t}}]
            case Con{+h2, +t2}:
              [Group{keys, Kept{}, Con{h2, t2}}, Group{keys, Zeroed{}, Con{h, t}}]

# wd0: the group's weight_decay (or the default) is already 0.
def split(+wd0: Bool, +keys: +List<U32>, +ps: +List<P>) -> +List<Group>:
  arrange(wd0, excluded(ps), decayed(ps), keys, ids(ps))
