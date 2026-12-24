import Base
import ./model.bend as M

# Intent: model_kwargs go to the constructor only (constitution Article 8.3;
# non-negotiables 3, 8 and 17). A declared model_kwargs key, or a param of a declared child
# node, is accepted iff the schema of its target declares it, after relocation; otherwise
# it is refused, and the refusal names its new home, the owner that takes it, the target
# schema or the parent slot that sets it. An explicit model.<key> whose value contradicts
# the key (#4236, judge_model_field_contradictions) outranks everything, because both
# declarations set one constructor argument; then a relocation record that respells, moves
# or retires the key outranks every other owner and the schema; then an owner outside the
# constructor (an SSOT block resolve_generator_kwargs sets the value from, or
# model.in_channels/out_channels, which the factory passes itself) outranks the schema. A
# child param is judged by the child's schema, never the parent's. A key a **kwargs
# constructor takes without naming it is not declared: it is accepted unverified, with one
# warning per class, never in silence (Article 5), and the route empties as the swallowers
# go. The one carve-out (the owner's step-5 ruling of 2026-11-23): in a run snapshot, never
# in authored YAML, a top-level key the constructor does not declare and no record names is
# dropped with a warning, because the run was built without it; a moved or respelled key is
# lifted with a warning; an SSOT copy equal to its owner is dropped quietly, because
# nothing is lost; any conflict, a retired key, a claimed or contradicted key with no
# record and a refused child param raise. Supersedes construct/model_kwarg_fate (C9), which
# retires with the fate machinery in kwargs step 5 (Article 9). Owned by a human.
#
# Scope: proved of judge_model_kwargs with _classify, judge_model_field_contradictions and
# judge_child_nodes (infrastructure/builders/model_kwarg_relocations.py,
# model_field_judge.py, child_node_judge.py) on authored keys, and of
# relocate_snapshot_model_kwargs (infrastructure/builders/model_kwarg_snapshot_lift.py) on
# snapshot keys. The differential test (test_bend_model_kwarg_acceptance.py) supplies each
# fact from live code: the record from record_for, the claim from the resolver half of
# settings_kwarg_facts (resolve_generator_kwargs's owners and survivors, the channel sweep)
# and, for a contradiction, from model.model_fields_set less SKIP_MODEL_FIELDS and the
# channels, the declaration from model_constructor_schema with ParameterMapper and, for a
# child param, the child registry's schema and the slot's forced params; and the conflict
# from the snapshot's own values. It runs named cases on registered model types through
# both entry points, and every top-level key and child param of every loadable
# experiments/inprogress arm on the authored side. NOT covered: kspace_cold_diffusion and
# its alias, whose readership rows, legacy fold and refusal hook decide until kwargs step
# 4c-3 lands; the discriminator's kwargs; node-level child defects (an unknown or
# unadmitted type, a missing required param, a malformed node); a target with no owned
# __init__ (none is registered); an unregistered model_type; the text of each message
# beyond the new home a relocation refusal names; the warning warn_swallowed_model_kwargs
# emits.

# The target schema's reading of one param name.
def spec_schema(+d: M.Decl) -> M.Out:
  match d:
    case M.DeclaredParam{}:
      M.Accepted{}
    case M.SwallowedParam{}:
      M.Unverified{}
    case M.UndeclaredParam{}:
      M.Refused{M.TargetSchema{}}
    case M.ForcedParam{}:
      M.Refused{M.ParentSlot{}}

# An owner outside the constructor takes the key before the schema reads it.
def spec_owned(+cl: M.Claim, +p: M.Decl) -> M.Out:
  match cl:
    case M.Claimed{}:
      M.Refused{M.OwnerBlock{}}
    case M.Contradicted{}:
      M.Refused{M.OwnerBlock{}}
    case M.Unclaimed{}:
      spec_schema(p)

# A record that moves, respells or retires the key names its new home.
def spec_relocated(+rec: M.Rec, +cl: M.Claim, +p: M.Decl) -> M.Out:
  match rec:
    case M.NoRecord{}:
      spec_owned(cl, p)
    case M.SsotCopy{}:
      spec_owned(cl, p)
    case M.MovedRec{}:
      M.Refused{M.NewHome{}}
    case M.RespelledRec{}:
      M.Refused{M.NewHome{}}
    case M.UnbuiltRec{}:
      M.Refused{M.NewHome{}}

# A contradicting model.<key> is refused naming that field, whatever the record says.
def spec_top(+rec: M.Rec, +cl: M.Claim, +p: M.Decl) -> M.Out:
  match cl:
    case M.Contradicted{}:
      M.Refused{M.OwnerBlock{}}
    case M.Unclaimed{}:
      spec_relocated(rec, M.Unclaimed{}, p)
    case M.Claimed{}:
      spec_relocated(rec, M.Claimed{}, p)

def spec_judge(+sc: M.Scope, +rec: M.Rec, +cl: M.Claim, +p: M.Decl, +c: M.Decl) -> M.Out:
  match sc:
    case M.TopKey{}:
      spec_top(rec, cl, p)
    case M.ChildParam{}:
      spec_schema(c)

# The snapshot carve-out: an undeclared, unrecorded top-level key is dropped, warned.
def spec_snap_schema(+d: M.Decl) -> M.Out:
  match d:
    case M.DeclaredParam{}:
      M.Kept{}
    case M.SwallowedParam{}:
      M.Kept{}
    case M.UndeclaredParam{}:
      M.Dropped{True{}}
    case M.ForcedParam{}:
      M.Raised{}

def spec_snap_owned(+cl: M.Claim, +p: M.Decl) -> M.Out:
  match cl:
    case M.Claimed{}:
      M.Raised{}
    case M.Contradicted{}:
      M.Raised{}
    case M.Unclaimed{}:
      spec_snap_schema(p)

# An SSOT copy equal to its owner is dropped quietly; one that differs raises.
def spec_snap_copy(+x: Bool) -> M.Out:
  match x:
    case True{}:
      M.Raised{}
    case False{}:
      M.Dropped{False{}}

def spec_snap_copy_schema(+d: M.Decl, +x: Bool) -> M.Out:
  match d:
    case M.DeclaredParam{}:
      M.Kept{}
    case M.SwallowedParam{}:
      M.Kept{}
    case M.UndeclaredParam{}:
      spec_snap_copy(x)
    case M.ForcedParam{}:
      spec_snap_copy(x)

def spec_snap_copy_owned(+cl: M.Claim, +p: M.Decl, +x: Bool) -> M.Out:
  match cl:
    case M.Claimed{}:
      spec_snap_copy(x)
    case M.Contradicted{}:
      spec_snap_copy(x)
    case M.Unclaimed{}:
      spec_snap_copy_schema(p, x)

# A moved or respelled key is lifted with a warning, unless its target holds another value.
def spec_lift(+x: Bool) -> M.Out:
  match x:
    case True{}:
      M.Raised{}
    case False{}:
      M.Lifted{True{}}

def spec_snap_top(+rec: M.Rec, +cl: M.Claim, +p: M.Decl, +x: Bool) -> M.Out:
  match rec:
    case M.NoRecord{}:
      spec_snap_owned(cl, p)
    case M.SsotCopy{}:
      spec_snap_copy_owned(cl, p, x)
    case M.MovedRec{}:
      spec_lift(x)
    case M.RespelledRec{}:
      spec_lift(x)
    case M.UnbuiltRec{}:
      M.Raised{}

# A child param is never dropped.
def spec_snap_child(+c: M.Decl) -> M.Out:
  match c:
    case M.DeclaredParam{}:
      M.Kept{}
    case M.SwallowedParam{}:
      M.Kept{}
    case M.UndeclaredParam{}:
      M.Raised{}
    case M.ForcedParam{}:
      M.Raised{}

def spec_snap(+sc: M.Scope, +rec: M.Rec, +cl: M.Claim, +p: M.Decl, +c: M.Decl, +x: Bool) -> M.Out:
  match sc:
    case M.TopKey{}:
      spec_snap_top(rec, cl, p, x)
    case M.ChildParam{}:
      spec_snap_child(c)

def spec_decide(+f: M.Facts) -> M.Out:
  match f:
    case M.Facts{+src, +sc, +rec, +cl, +p, +c, +x}:
      match src:
        case M.Authored{}:
          spec_judge(sc, rec, cl, p, c)
        case M.Snapshot{}:
          spec_snap(sc, rec, cl, p, c, x)

# The model is the policy, on every input.
law model_is_spec:
  for +f: M.Facts
  {M.decide(f) == spec_decide(f) : M.Out}

# A key or child param nothing relocates or claims is accepted when its target's schema
# declares it and refused naming that schema when it does not, whatever the other side's
# schema says.
law accepted_iff_declared:
  for +p: M.Decl
  for +c: M.Decl
  for +x: Bool
  {[M.decide(M.Facts{M.Authored{}, M.TopKey{}, M.NoRecord{}, M.Unclaimed{}, M.DeclaredParam{}, c, x}), M.decide(M.Facts{M.Authored{}, M.ChildParam{}, M.NoRecord{}, M.Unclaimed{}, p, M.DeclaredParam{}, x}), M.decide(M.Facts{M.Authored{}, M.TopKey{}, M.NoRecord{}, M.Unclaimed{}, M.UndeclaredParam{}, c, x}), M.decide(M.Facts{M.Authored{}, M.ChildParam{}, M.NoRecord{}, M.Unclaimed{}, p, M.UndeclaredParam{}, x})] == [M.Accepted{}, M.Accepted{}, M.Refused{M.TargetSchema{}}, M.Refused{M.TargetSchema{}}] : List<M.Out>}

# A key a **kwargs constructor takes without naming it is accepted unverified, never as
# declared, at the top level and in a child node.
law swallowed_is_unverified:
  for +p: M.Decl
  for +c: M.Decl
  for +x: Bool
  {[M.decide(M.Facts{M.Authored{}, M.TopKey{}, M.NoRecord{}, M.Unclaimed{}, M.SwallowedParam{}, c, x}), M.decide(M.Facts{M.Authored{}, M.ChildParam{}, M.NoRecord{}, M.Unclaimed{}, p, M.SwallowedParam{}, x})] == [M.Unverified{}, M.Unverified{}] : List<M.Out>}

# A child param is judged by the child's schema alone: whatever the parent's schema, the
# record and the claim say.
law child_judged_by_its_own_schema:
  for +rec: M.Rec
  for +cl: M.Claim
  for +p: M.Decl
  for +c: M.Decl
  for +x: Bool
  {M.decide(M.Facts{M.Authored{}, M.ChildParam{}, rec, cl, p, c, x}) == spec_schema(c) : M.Out}

# A param the parent sets for its child (forced) is refused naming the parent's slot.
law forced_param_names_the_slot:
  for +p: M.Decl
  for +x: Bool
  {M.decide(M.Facts{M.Authored{}, M.ChildParam{}, M.NoRecord{}, M.Unclaimed{}, p, M.ForcedParam{}, x}) == M.Refused{M.ParentSlot{}} : M.Out}

# A moved, respelled or retired key is refused naming its new home, whether or not an
# owner claims it and whatever the schema declares.
law relocation_names_the_new_home:
  for +p: M.Decl
  for +c: M.Decl
  for +x: Bool
  {[M.decide(M.Facts{M.Authored{}, M.TopKey{}, M.MovedRec{}, M.Unclaimed{}, p, c, x}), M.decide(M.Facts{M.Authored{}, M.TopKey{}, M.RespelledRec{}, M.Unclaimed{}, p, c, x}), M.decide(M.Facts{M.Authored{}, M.TopKey{}, M.UnbuiltRec{}, M.Unclaimed{}, p, c, x}), M.decide(M.Facts{M.Authored{}, M.TopKey{}, M.MovedRec{}, M.Claimed{}, p, c, x}), M.decide(M.Facts{M.Authored{}, M.TopKey{}, M.RespelledRec{}, M.Claimed{}, p, c, x}), M.decide(M.Facts{M.Authored{}, M.TopKey{}, M.UnbuiltRec{}, M.Claimed{}, p, c, x})] == [M.Refused{M.NewHome{}}, M.Refused{M.NewHome{}}, M.Refused{M.NewHome{}}, M.Refused{M.NewHome{}}, M.Refused{M.NewHome{}}, M.Refused{M.NewHome{}}] : List<M.Out>}

# An explicit model.<key> that contradicts the key is refused naming that field, whatever
# record binds the key and whatever the schema declares, even when the schema declares it.
law contradiction_names_the_field:
  for +rec: M.Rec
  for +p: M.Decl
  for +c: M.Decl
  for +x: Bool
  {[M.decide(M.Facts{M.Authored{}, M.TopKey{}, rec, M.Contradicted{}, p, c, x}), M.decide(M.Facts{M.Authored{}, M.TopKey{}, M.NoRecord{}, M.Contradicted{}, M.DeclaredParam{}, c, x}), M.decide(M.Facts{M.Authored{}, M.TopKey{}, M.MovedRec{}, M.Contradicted{}, p, c, x})] == [M.Refused{M.OwnerBlock{}}, M.Refused{M.OwnerBlock{}}, M.Refused{M.OwnerBlock{}}] : List<M.Out>}

# A key an owner outside the constructor takes is refused naming that owner, even when the
# schema declares it; an SSOT-copy record alone refuses nothing.
law owner_claims_before_the_schema:
  for +p: M.Decl
  for +c: M.Decl
  for +x: Bool
  {[M.decide(M.Facts{M.Authored{}, M.TopKey{}, M.NoRecord{}, M.Claimed{}, p, c, x}), M.decide(M.Facts{M.Authored{}, M.TopKey{}, M.SsotCopy{}, M.Claimed{}, p, c, x}), M.decide(M.Facts{M.Authored{}, M.TopKey{}, M.NoRecord{}, M.Claimed{}, M.DeclaredParam{}, c, x}), M.decide(M.Facts{M.Authored{}, M.TopKey{}, M.SsotCopy{}, M.Unclaimed{}, M.DeclaredParam{}, c, x})] == [M.Refused{M.OwnerBlock{}}, M.Refused{M.OwnerBlock{}}, M.Refused{M.OwnerBlock{}}, M.Accepted{}] : List<M.Out>}

# The carve-out is the snapshot's alone: authored YAML refuses an undeclared, unrecorded
# key; a snapshot drops it with a warning; a snapshot raises on a child param its child
# refuses and on a claimed or contradicted key no record places.
law carve_out_is_snapshot_only:
  for +p: M.Decl
  for +c: M.Decl
  for +x: Bool
  {[M.decide(M.Facts{M.Authored{}, M.TopKey{}, M.NoRecord{}, M.Unclaimed{}, M.UndeclaredParam{}, c, x}), M.decide(M.Facts{M.Snapshot{}, M.TopKey{}, M.NoRecord{}, M.Unclaimed{}, M.UndeclaredParam{}, c, x}), M.decide(M.Facts{M.Snapshot{}, M.ChildParam{}, M.NoRecord{}, M.Unclaimed{}, p, M.UndeclaredParam{}, x}), M.decide(M.Facts{M.Snapshot{}, M.TopKey{}, M.NoRecord{}, M.Claimed{}, p, c, x}), M.decide(M.Facts{M.Snapshot{}, M.TopKey{}, M.NoRecord{}, M.Contradicted{}, p, c, x})] == [M.Refused{M.TargetSchema{}}, M.Dropped{True{}}, M.Raised{}, M.Raised{}, M.Raised{}] : List<M.Out>}

# A snapshot lifts a moved or respelled key with a warning, raises when the target already
# holds another value, and raises on a retired (unbuilt) key.
law lifts_are_warned:
  for +cl: M.Claim
  for +p: M.Decl
  for +c: M.Decl
  for +x: Bool
  {[M.decide(M.Facts{M.Snapshot{}, M.TopKey{}, M.MovedRec{}, cl, p, c, False{}}), M.decide(M.Facts{M.Snapshot{}, M.TopKey{}, M.RespelledRec{}, cl, p, c, False{}}), M.decide(M.Facts{M.Snapshot{}, M.TopKey{}, M.MovedRec{}, cl, p, c, True{}}), M.decide(M.Facts{M.Snapshot{}, M.TopKey{}, M.RespelledRec{}, cl, p, c, True{}}), M.decide(M.Facts{M.Snapshot{}, M.TopKey{}, M.UnbuiltRec{}, cl, p, c, x})] == [M.Lifted{True{}}, M.Lifted{True{}}, M.Raised{}, M.Raised{}, M.Raised{}] : List<M.Out>}

# A misplaced SSOT copy in a snapshot is dropped quietly when it equals its owner and
# raises when it differs; a copy the build accepts is kept.
law equal_copy_dropped_quietly:
  for +p: M.Decl
  for +c: M.Decl
  for +x: Bool
  {[M.decide(M.Facts{M.Snapshot{}, M.TopKey{}, M.SsotCopy{}, M.Claimed{}, p, c, False{}}), M.decide(M.Facts{M.Snapshot{}, M.TopKey{}, M.SsotCopy{}, M.Claimed{}, p, c, True{}}), M.decide(M.Facts{M.Snapshot{}, M.TopKey{}, M.SsotCopy{}, M.Unclaimed{}, M.DeclaredParam{}, c, x})] == [M.Dropped{False{}}, M.Raised{}, M.Kept{}] : List<M.Out>}

# A snapshot keeps every key and child param the build accepts, declared or swallowed.
law snapshot_keeps_what_the_build_accepts:
  for +p: M.Decl
  for +c: M.Decl
  for +x: Bool
  {[M.decide(M.Facts{M.Snapshot{}, M.TopKey{}, M.NoRecord{}, M.Unclaimed{}, M.DeclaredParam{}, c, x}), M.decide(M.Facts{M.Snapshot{}, M.TopKey{}, M.NoRecord{}, M.Unclaimed{}, M.SwallowedParam{}, c, x}), M.decide(M.Facts{M.Snapshot{}, M.ChildParam{}, M.NoRecord{}, M.Unclaimed{}, p, M.DeclaredParam{}, x}), M.decide(M.Facts{M.Snapshot{}, M.ChildParam{}, M.NoRecord{}, M.Unclaimed{}, p, M.SwallowedParam{}, x})] == [M.Kept{}, M.Kept{}, M.Kept{}, M.Kept{}] : List<M.Out>}
