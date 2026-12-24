import Base

# The clip_reference a run applies and the one its provenance records, as Bend sees them.
#
# apply mirrors KSpaceColdDiffusionGenerator.__init__ (kspace_cold_diffusion_generator.py):
# kwargs.get("output_kspace_clip_reference", <default>), refused unless the value is in
# VALID_CLIP_REFERENCES. stamp mirrors the cold_diffusion block of collect_run_provenance
# (logging/provenance.py): model_kwargs.get(<same key>, <default>), unvalidated, written
# only when training.diffusion is set. passed mirrors a reader that takes the value
# handed to it, else its own default: the generator's getattr in _sampler_kwargs and the
# clip_reference parameter of ColdMRISampler and PhysicsInformedColdDiffusion.
#
# Values are ids. Python supplies the declared value (None: undeclared), whether it and
# the reader's default are in VALID_CLIP_REFERENCES, each reader's default, and whether
# training.diffusion is set.

type Applied is Data:
  Applied{v: U32}
  Refused{}

type Stamp is Data:
  Stamped{v: U32}
  Unstamped{}

type Run is Data:
  Run{a: Applied, s: Stamp}

def checked(ok: Bool, +v: U32) -> Applied:
  match ok:
    case True{}:
      Applied{v}
    case False{}:
      Refused{}

def apply(decl: +Maybe<U32>, vd: Bool, vdef: Bool, +d: U32) -> Applied:
  match decl:
    case None{}:
      checked(vdef, d)
    case Some{+v}:
      checked(vd, v)

def recorded(decl: +Maybe<U32>, +d: U32) -> Stamp:
  match decl:
    case None{}:
      Stamped{d}
    case Some{+v}:
      Stamped{v}

def stamp(+decl: +Maybe<U32>, +d: U32, diffusion: Bool) -> Stamp:
  match diffusion:
    case True{}:
      recorded(decl, d)
    case False{}:
      Unstamped{}

def run(+decl: +Maybe<U32>, vd: Bool, vdef: Bool, +da: U32, +ds: U32, diffusion: Bool) -> Run:
  Run{apply(decl, vd, vdef, da), stamp(decl, ds, diffusion)}

def passed(got: +Maybe<U32>, +d: U32) -> U32:
  match got:
    case None{}:
      d
    case Some{+v}:
      v
