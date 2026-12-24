import Base
import ./model.bend as M

# Intent: a strategy feeds the model the batch field the arm declares, read through the
# one batch reader, read_batch_field (owner approval 2026-11-21, plan Phase 3 "B3";
# non-negotiable 3; constitution Article 6). A declared field is picked under its own
# key, or, for a quantity the data layer publishes under several spellings (the coil
# sensitivity maps, COIL_MAP_ALIASES), under the one spelling the batch binds, the first
# it carries in the table's preference order. A different quantity is never picked in
# its place, and an absent field is never filled with a default: the reader answers
# absent and the call site raises. A producer that disagrees with itself (two coil
# spellings with different maps) is never read: a TrainingBatch, like one lacking input
# or target, and a collated mapping alike refuse every field (owner decision 2026-11-22).
# A TrainingBatch and the collated mapping it was built from answer alike, coil spellings
# included (owner decision 2026-11-22, cleanup C-alpha). Owned by a human.
#
# Scope: proved of read_batch_field, resolve_coil_maps and BatchAdapter.from_dict
# (data/batch_types.py), called with one field name and the reader's default None, on a
# collated dict and on the TrainingBatch from_dict builds from it; from_dict's
# ValueError, and read_batch_field's on a dict (raised by resolve_coil_maps whatever
# field is read), is the refusal. The differential test
# draws field names from the canonical core keys, every COIL_MAP_ALIASES spelling (from
# the live table) and metadata keys, gives each key a distinct sentinel tensor and reads
# the picked key off the returned object by identity; admission (from_dict for a batch,
# resolve_coil_maps for a dict) is observed, not recomputed. NOT covered: a call with
# several names (a fallback chain is the caller's, and is reported, not modelled); a call
# passing default=; read_batch_field's getattr leg for objects that are neither a dict
# nor a TrainingBatch; the per-strategy choice of which field is declared.

def member(+x: U32, xs: +List<U32>) -> Bool:
  match xs:
    case Nil{}:
      False{}
    case Con{+h, +t}:
      Bool.or(U32.is_eq(x, h), member(x, t))

def when(b: Bool, +p: M.Read, +q: M.Read) -> M.Read:
  match b:
    case True{}:
      p
    case False{}:
      q

# A field read by its own key: picked when carried, absent otherwise.
def spec_lookup(+d: U32, +ps: +List<U32>) -> M.Read:
  when(member(d, ps), M.Picked{d}, M.Absent{})

# The coil spelling a batch binds: the first it carries, in preference order.
def spec_preferred(fam: +List<U32>, +ps: +List<U32>) -> M.Read:
  match fam:
    case Nil{}:
      M.Absent{}
    case Con{+h, +t}:
      when(member(h, ps), M.Picked{h}, spec_preferred(t, ps))

def spec_batch(+d: U32, +ps: +List<U32>, +fam: +List<U32>) -> M.Read:
  when(member(d, fam), spec_preferred(fam, ps), spec_lookup(d, ps))

# On a mapping, `ok` is "its coil spellings carry one map"; on a batch, "from_dict
# admitted the mapping". Either container answers alike: refused, or read as a batch.
def spec_select(box: M.Box, +d: U32, +ps: +List<U32>, +fam: +List<U32>, ok: Bool) -> M.Read:
  when(ok, spec_batch(d, ps, fam), M.Refused{})

# The reader picks exactly what the intent describes, on either container.
law model_is_spec:
  for box: M.Box
  for +d: U32
  for +ps: +List<U32>
  for +fam: +List<U32>
  for ok: Bool
  {M.select(box, d, ps, fam, ok) == spec_select(box, d, ps, fam, ok) : M.Read}

# (a) A mapping carrying a declared field outside the coil family answers that field,
# never another key.
law mapping_picks_the_declared_field:
  for +d: U32
  for +ps: +List<U32>
  for +fam: +List<U32>
  for hp: {member(d, ps) == True{} : Bool}
  for hf: {member(d, fam) == False{} : Bool}
  {M.select(M.Mapping{}, d, ps, fam, True{}) == M.Picked{d} : M.Read}

# (b) A mapping without a declared field outside the coil family answers absent: no
# other key, no default.
law mapping_absent_field_is_absent:
  for +d: U32
  for +ps: +List<U32>
  for +fam: +List<U32>
  for hp: {member(d, ps) == False{} : Bool}
  for hf: {member(d, fam) == False{} : Bool}
  {M.select(M.Mapping{}, d, ps, fam, True{}) == M.Absent{} : M.Read}

# (a) A TrainingBatch carrying a declared field outside the coil family answers it,
# metadata included (the dict-only gate is the bug this names).
law batch_picks_the_declared_field:
  for +d: U32
  for +ps: +List<U32>
  for +fam: +List<U32>
  for hp: {member(d, ps) == True{} : Bool}
  for hf: {member(d, fam) == False{} : Bool}
  {M.select(M.Batch{}, d, ps, fam, True{}) == M.Picked{d} : M.Read}

# (b) A TrainingBatch without a declared field outside the coil family answers absent.
law batch_absent_field_is_absent:
  for +d: U32
  for +ps: +List<U32>
  for +fam: +List<U32>
  for hp: {member(d, ps) == False{} : Bool}
  for hf: {member(d, fam) == False{} : Bool}
  {M.select(M.Batch{}, d, ps, fam, True{}) == M.Absent{} : M.Read}

# (a) Any coil spelling reads the one spelling the batch binds: an alias of the same
# quantity, the first carried in preference order.
law coil_spelling_reads_the_bound_alias:
  for +d: U32
  for +ps: +List<U32>
  for +fam: +List<U32>
  for hf: {member(d, fam) == True{} : Bool}
  {M.select(M.Batch{}, d, ps, fam, True{}) == spec_preferred(fam, ps) : M.Read}

# (b) A batch carrying no coil spelling answers absent to every one of them.
law absent_coil_maps_are_absent:
  for +d: U32
  for +ps: +List<U32>
  for +fam: +List<U32>
  for hf: {member(d, fam) == True{} : Bool}
  for hn: {spec_preferred(fam, ps) == M.Absent{} : M.Read}
  {M.select(M.Batch{}, d, ps, fam, True{}) == M.Absent{} : M.Read}

# A refused batch is never read, whatever field is asked for: a TrainingBatch the
# adapter refuses (missing input or target, conflicting coil spellings), and a mapping
# whose coil spellings carry different maps.
law refused_batch_is_never_read:
  for box: M.Box
  for +d: U32
  for +ps: +List<U32>
  for +fam: +List<U32>
  {M.select(box, d, ps, fam, False{}) == M.Refused{} : M.Read}

# (c) Outside the coil family, a TrainingBatch and the mapping it was built from answer
# the same field.
law batch_agrees_with_its_mapping:
  for +d: U32
  for +ps: +List<U32>
  for +fam: +List<U32>
  for hf: {member(d, fam) == False{} : Bool}
  {M.select(M.Mapping{}, d, ps, fam, True{}) == M.select(M.Batch{}, d, ps, fam, True{}) : M.Read}

# (c) Inside the coil family too: a mapping answers a coil spelling with the spelling
# its TrainingBatch binds (owner decision 2026-11-22).
law coil_spelling_agrees_across_containers:
  for +d: U32
  for +ps: +List<U32>
  for +fam: +List<U32>
  for hf: {member(d, fam) == True{} : Bool}
  {M.select(M.Mapping{}, d, ps, fam, True{}) == M.select(M.Batch{}, d, ps, fam, True{}) : M.Read}
