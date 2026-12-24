import Base

# builders/model_kwarg_relocations.judge_model_kwargs (authored YAML) and
# builders/model_kwarg_snapshot_lift.relocate_snapshot_model_kwargs (a run snapshot) as one
# decision over one declared model_kwargs key, or one child-node param. Python supplies the
# facts from the code that survives kwargs step 5: whether the key is a top-level key or a
# child param (Scope); the relocation record that binds it under its model_type, by
# record_for (Rec; a renamed and a child record are both Respelled); whether an owner
# outside the constructor takes it, by resolve_generator_kwargs and the channel sweep
# (Claimed), or an explicit model.<key> contradicts it (Contradicted) (Claim); how the
# parent's and the child's constructor schemas read the param name, from
# model_constructor_schema, the ParameterMapper and the slot's forced params (Decl); and,
# for a snapshot, whether the record's target already holds another value (conflict).
# An authored key is Accepted, Unverified (a **kwargs constructor takes it without naming
# it, with one warning) or Refused, naming the new home, the owner, the target schema or
# the parent's slot. A snapshot key is Kept, Lifted (warned or not), Dropped (warned or
# not) or Raised.

type Src is Data:
  Authored{}
  Snapshot{}

type Scope is Data:
  TopKey{}
  ChildParam{}

type Rec is Data:
  NoRecord{}
  SsotCopy{}
  MovedRec{}
  RespelledRec{}
  UnbuiltRec{}

type Claim is Data:
  Unclaimed{}
  Claimed{}
  Contradicted{}

type Decl is Data:
  DeclaredParam{}
  SwallowedParam{}
  UndeclaredParam{}
  ForcedParam{}

type Who is Data:
  NewHome{}
  OwnerBlock{}
  TargetSchema{}
  ParentSlot{}

type Out is Data:
  Accepted{}
  Unverified{}
  Refused{w: Who}
  Kept{}
  Lifted{warned: Bool}
  Dropped{warned: Bool}
  Raised{}

type Facts is Data:
  Facts{src: Src, scope: Scope, rec: Rec, claim: Claim, parent: Decl, child: Decl, conflict: Bool}

# The target schema's reading of one param name.
def schema(+d: Decl) -> Out:
  match d:
    case DeclaredParam{}:
      Accepted{}
    case SwallowedParam{}:
      Unverified{}
    case UndeclaredParam{}:
      Refused{TargetSchema{}}
    case ForcedParam{}:
      Refused{ParentSlot{}}

# An owner outside the constructor takes the key before the schema reads it.
def owned(+cl: Claim, +p: Decl) -> Out:
  match cl:
    case Claimed{}:
      Refused{OwnerBlock{}}
    case Contradicted{}:
      Refused{OwnerBlock{}}
    case Unclaimed{}:
      schema(p)

# A relocation record that moves or respells the key outranks a claim and the schema.
def relocated(+rec: Rec, +cl: Claim, +p: Decl) -> Out:
  match rec:
    case NoRecord{}:
      owned(cl, p)
    case SsotCopy{}:
      owned(cl, p)
    case MovedRec{}:
      Refused{NewHome{}}
    case RespelledRec{}:
      Refused{NewHome{}}
    case UnbuiltRec{}:
      Refused{NewHome{}}

# An explicit model.<key> that contradicts the key outranks even a relocation record.
def judge_top(+rec: Rec, +cl: Claim, +p: Decl) -> Out:
  match cl:
    case Contradicted{}:
      Refused{OwnerBlock{}}
    case Unclaimed{}:
      relocated(rec, Unclaimed{}, p)
    case Claimed{}:
      relocated(rec, Claimed{}, p)

# A top-level key is judged by the model's schema; a child param by the child's.
def judge(+sc: Scope, +rec: Rec, +cl: Claim, +p: Decl, +c: Decl) -> Out:
  match sc:
    case TopKey{}:
      judge_top(rec, cl, p)
    case ChildParam{}:
      schema(c)

# A snapshot keeps what the build accepts and drops, with a warning, a key the
# constructor does not declare and no record names.
def snap_schema(+d: Decl) -> Out:
  match d:
    case DeclaredParam{}:
      Kept{}
    case SwallowedParam{}:
      Kept{}
    case UndeclaredParam{}:
      Dropped{True{}}
    case ForcedParam{}:
      Raised{}

# A claimed key with no record: the snapshot cannot say where it goes.
def snap_owned(+cl: Claim, +p: Decl) -> Out:
  match cl:
    case Claimed{}:
      Raised{}
    case Contradicted{}:
      Raised{}
    case Unclaimed{}:
      snap_schema(p)

# A misplaced SSOT copy is dropped quietly when it equals its owner.
def snap_copy(+x: Bool) -> Out:
  match x:
    case True{}:
      Raised{}
    case False{}:
      Dropped{False{}}

def snap_copy_schema(+d: Decl, +x: Bool) -> Out:
  match d:
    case DeclaredParam{}:
      Kept{}
    case SwallowedParam{}:
      Kept{}
    case UndeclaredParam{}:
      snap_copy(x)
    case ForcedParam{}:
      snap_copy(x)

def snap_copy_owned(+cl: Claim, +p: Decl, +x: Bool) -> Out:
  match cl:
    case Claimed{}:
      snap_copy(x)
    case Contradicted{}:
      snap_copy(x)
    case Unclaimed{}:
      snap_copy_schema(p, x)

def lift_moved(+x: Bool) -> Out:
  match x:
    case True{}:
      Raised{}
    case False{}:
      Lifted{True{}}

def lift_respelled(+x: Bool) -> Out:
  match x:
    case True{}:
      Raised{}
    case False{}:
      Lifted{True{}}

def snap_top(+rec: Rec, +cl: Claim, +p: Decl, +x: Bool) -> Out:
  match rec:
    case NoRecord{}:
      snap_owned(cl, p)
    case SsotCopy{}:
      snap_copy_owned(cl, p, x)
    case MovedRec{}:
      lift_moved(x)
    case RespelledRec{}:
      lift_respelled(x)
    case UnbuiltRec{}:
      Raised{}

# A child param is never dropped: a snapshot whose node the child refuses raises.
def snap_child(+c: Decl) -> Out:
  match c:
    case DeclaredParam{}:
      Kept{}
    case SwallowedParam{}:
      Kept{}
    case UndeclaredParam{}:
      Raised{}
    case ForcedParam{}:
      Raised{}

def snap(+sc: Scope, +rec: Rec, +cl: Claim, +p: Decl, +c: Decl, +x: Bool) -> Out:
  match sc:
    case TopKey{}:
      snap_top(rec, cl, p, x)
    case ChildParam{}:
      snap_child(c)

def decide(+f: Facts) -> Out:
  match f:
    case Facts{+src, +sc, +rec, +cl, +p, +c, +x}:
      match src:
        case Authored{}:
          judge(sc, rec, cl, p, c)
        case Snapshot{}:
          snap(sc, rec, cl, p, c, x)
