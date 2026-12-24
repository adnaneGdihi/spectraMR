import Base

# read_batch_field(batch, d) for one declared field d, on a collated mapping or on the
# TrainingBatch that BatchAdapter.from_dict builds from it. Keys are ids Python assigns:
# `ps` holds the keys the mapping carries with a non-None value, `fam` is
# COIL_MAP_ALIASES in its preference order, and `ok` says from_dict admitted the mapping
# (it raises on a missing input or target, and on two coil spellings carrying different
# maps). On a Mapping, `ok` says resolve_coil_maps admits it: its coil spellings carry
# one map, and read_batch_field refuses every field of a mapping it does not admit.
# Absent is the reader returning its default None; the call site owns the raise.

type Box is Data:
  Mapping{}
  Batch{}

type Read is Data:
  Picked{k: U32}
  Absent{}
  Refused{}

def elem(+x: U32, xs: +List<U32>) -> Bool:
  match xs:
    case Nil{}:
      False{}
    case Con{+h, +t}:
      Bool.or(U32.is_eq(x, h), elem(x, t))

def hit(b: Bool, +k: U32) -> Read:
  match b:
    case True{}:
      Picked{k}
    case False{}:
      Absent{}

def prefer(b: Bool, +k: U32, +rest: Read) -> Read:
  match b:
    case True{}:
      Picked{k}
    case False{}:
      rest

# A mapping, and a TrainingBatch's input, target, mask and metadata, is read by its key.
def lookup(+d: U32, +ps: +List<U32>) -> Read:
  hit(elem(d, ps), d)

# from_dict binds the first coil spelling it carries, in COIL_MAP_ALIASES order, to
# TrainingBatch.coil_maps, and every spelling reads that field.
def first_present(fam: +List<U32>, +ps: +List<U32>) -> Read:
  match fam:
    case Nil{}:
      Absent{}
    case Con{+h, +t}:
      prefer(elem(h, ps), h, first_present(t, ps))

def bound(b: Bool, +d: U32, +ps: +List<U32>, +fam: +List<U32>) -> Read:
  match b:
    case True{}:
      first_present(fam, ps)
    case False{}:
      lookup(d, ps)

# A plain mapping reads a coil spelling through resolve_coil_maps, the owner from_dict
# also uses: the spelling the batch would bind, or a refusal when two spellings disagree.
def resolved(ok: Bool, +al: +List<U32>, +ps: +List<U32>) -> Read:
  match ok:
    case True{}:
      first_present(al, ps)
    case False{}:
      Refused{}

# Any other key of a mapping is read by that key alone, once resolve_coil_maps admits it.
def checked(ok: Bool, +k: U32, +ps: +List<U32>) -> Read:
  match ok:
    case True{}:
      lookup(k, ps)
    case False{}:
      Refused{}

# A mapping reads a coil spelling through `resolved`, and any other key through `checked`.
def dict_read(c: Bool, +k: U32, +ps: +List<U32>, +al: +List<U32>, ok: Bool) -> Read:
  match c:
    case True{}:
      resolved(ok, al, ps)
    case False{}:
      checked(ok, k, ps)

def select(box: Box, +d: U32, +ps: +List<U32>, +fam: +List<U32>, ok: Bool) -> Read:
  match box:
    case Mapping{}:
      dict_read(elem(d, fam), d, ps, fam, ok)
    case Batch{}:
      match ok:
        case True{}:
          bound(elem(d, fam), d, ps, fam)
        case False{}:
          Refused{}
