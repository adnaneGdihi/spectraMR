import Base
import ./model.bend as M

# Intent. The k-space clip_reference a cold-diffusion run applies is the one it declares
# (model_kwargs.output_kspace_clip_reference); a default fires only when nothing is
# declared, and it is one value with one owner that every reader reads (Article 6;
# non-negotiable 17; owner plan 2026-11-23, PR 2a). An unknown value refuses, never
# falls back to the default (non-negotiable 3). Provenance records the value the run
# applied, so a run's numbers can be compared only with runs that applied the same one
# (pitfall 15c, issue #536). Owned by a human.
#
# Scope: proved of the generator's read and validation in
# KSpaceColdDiffusionGenerator.__init__, the cold_diffusion block of
# collect_run_provenance, and the pass-through readers (the generator's getattr in
# _sampler_kwargs, and the clip_reference parameters of ColdMRISampler and
# PhysicsInformedColdDiffusion). The default is a parameter, never a literal here. The
# differential runs the generator's and provenance's own statements (located by ast,
# executed without building a model) and binds the two constructors' real signatures;
# it supplies VALID_CLIP_REFERENCES and each reader's live default, and asserts that the
# five defaults are one value. Single ownership (one DEFAULT_CLIP_REFERENCE that every
# reader reads) is a strict xfail until PR 2a. Not covered: the stamp when
# training.diffusion is unset (today the applied value is unstamped there; a finding,
# not intent), PhysicsInformedColdDiffusion's own validation, and band_local's effect.

def spec_value(ok: Bool, +v: U32) -> M.Applied:
  match ok:
    case True{}:
      M.Applied{v}
    case False{}:
      M.Refused{}

# Declared wins; silence takes the default; either refuses when it is not a valid value.
def spec_apply(decl: +Maybe<U32>, vd: Bool, vdef: Bool, +d: U32) -> M.Applied:
  match decl:
    case Some{+v}:
      spec_value(vd, v)
    case None{}:
      spec_value(vdef, d)

def spec_record(decl: +Maybe<U32>, +d: U32) -> M.Stamp:
  match decl:
    case Some{+v}:
      M.Stamped{v}
    case None{}:
      M.Stamped{d}

def spec_stamp(+decl: +Maybe<U32>, +d: U32, diffusion: Bool) -> M.Stamp:
  match diffusion:
    case False{}:
      M.Unstamped{}
    case True{}:
      spec_record(decl, d)

def spec_run(+decl: +Maybe<U32>, vd: Bool, vdef: Bool, +da: U32, +ds: U32, diffusion: Bool) -> M.Run:
  M.Run{spec_apply(decl, vd, vdef, da), spec_stamp(decl, ds, diffusion)}

def spec_applied(a: M.Applied) -> +Maybe<U32>:
  match a:
    case M.Applied{+v}:
      Some{v}
    case M.Refused{}:
      None{}

# What the stamp says about an applied value: its record when the run applied one.
def spec_stamped_if_applied(a: M.Applied, s: M.Stamp) -> +Maybe<U32>:
  match a s:
    case M.Refused{} _:
      None{}
    case M.Applied{+v} M.Stamped{+w}:
      Some{w}
    case M.Applied{+v} M.Unstamped{}:
      None{}

# The model decides exactly what the intent says.
law model_is_spec:
  for +decl: +Maybe<U32>
  for vd: Bool
  for vdef: Bool
  for +da: U32
  for +ds: U32
  for diffusion: Bool
  {M.run(decl, vd, vdef, da, ds, diffusion) == spec_run(decl, vd, vdef, da, ds, diffusion) : M.Run}

# A declared valid value is applied; the default never overrides it.
law declared_value_is_applied:
  for +v: U32
  for vdef: Bool
  for +d: U32
  {M.apply(Some{v}, True{}, vdef, d) == M.Applied{v} : M.Applied}

# A declared unknown value refuses; it never falls back to the default.
law unknown_value_is_refused:
  for +v: U32
  for vdef: Bool
  for +d: U32
  {M.apply(Some{v}, False{}, vdef, d) == M.Refused{} : M.Applied}

# Silence applies the reader's default, the one value the owner names.
law silence_applies_the_default:
  for vd: Bool
  for +d: U32
  {M.apply(None{}, vd, True{}, d) == M.Applied{d} : M.Applied}

# A default that is not a valid value refuses too.
law an_invalid_default_is_refused:
  for vd: Bool
  for +d: U32
  {M.apply(None{}, vd, False{}, d) == M.Refused{} : M.Applied}

# Provenance records the declared value.
law stamp_records_the_declared_value:
  for +v: U32
  for +d: U32
  {M.stamp(Some{v}, d, True{}) == M.Stamped{v} : M.Stamp}

# Provenance records the default when nothing is declared.
law stamp_records_the_default_when_silent:
  for +d: U32
  {M.stamp(None{}, d, True{}) == M.Stamped{d} : M.Stamp}

# With one default for both readers, the stamp equals the applied value.
law applied_is_stamped:
  for +decl: +Maybe<U32>
  for vd: Bool
  for vdef: Bool
  for +d: U32
  {spec_stamped_if_applied(M.apply(decl, vd, vdef, d), M.stamp(decl, d, True{})) == spec_applied(M.apply(decl, vd, vdef, d)) : +Maybe<U32>}

# A reader handed a value uses it; its own default never overrides it.
law a_passed_value_reaches_the_reader:
  for +v: U32
  for +d: U32
  {M.passed(Some{v}, d) == v : U32}

# A reader handed nothing uses its own default.
law silence_takes_the_readers_default:
  for +d: U32
  {M.passed(None{}, d) == d : U32}
