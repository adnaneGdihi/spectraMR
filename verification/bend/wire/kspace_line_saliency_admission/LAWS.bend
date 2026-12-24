import Base
import ./model.bend as M

# Intent: the k-space line saliency perturbs one phase-encode line of the measurement and
# its mask bit, reconstructs and scores. It runs only where that measures the line's
# effect on the held-out test score: one rank, a declared test set scored in this pass, a
# strategy that declares its (k-space, mask) -> reconstruction seam (for a sampler, the
# cold-diffusion k-space branch, one member, the input's own coil reference, a rung on
# the validation ladder), a loader that serves k-space, a declared phase-encode axis of
# -1 or -2 with the mask's lines along it, and nothing between the loader and the scorer
# that changes per copy. A test slice runs only with its mask, its fully sampled k-space,
# one shared layout, a line mask, a usable rung and a deterministic reconstruction; add-one
# runs only when that k-space is the measurement's own acquisition, and drop-one still
# runs when it is not. Anything else refuses with its own reason; nothing falls back to a
# default (non-negotiable 3). Owned by a human.
#
# Scope: proved of `kspace_line_saliency_admissibility` and
# `kspace_line_saliency_batch_admissibility`
# (infrastructure/training/kspace_line_saliency_admission.py), with `model_is_spec` and
# `batch_is_spec` equating the model to the spec on every classified input.
# tests/verification/bend/test_bend_kspace_line_saliency_admission.py compares the Python
# with the model on layered products of the launch facts (world size 0, 1, 2; every
# forward kind plus an unknown one; phase_encode_axis None, -1, -2, 0 and True;
# mask_line_dim None, -1, -2) and on every batch case, and runs the adapter
# `kspace_line_saliency_admission` (kspace_line_saliency_settings.py) with its fact
# helpers stubbed per case and the mask direction given as the raw x/y spelling. Not
# covered: the phase/readout spellings of mask_direction (proved by physics/line_axis);
# whether the strategy's declared forward kind and seam are true; what the reverse
# sampler does with a dropped line at run time.

def ok_of(a: M.Adm) -> Bool:
  match a:
    case M.Adm{+o, +w}:
      o

def why_of(a: M.Adm) -> M.Why:
  match a:
    case M.Adm{+o, +w}:
      w

def is_clear(w: M.Why) -> Bool:
  match w:
    case M.Clear{}:
      True{}
    case M.WorldSize{}:
      False{}
    case M.SanityCheck{}:
      False{}
    case M.NoTestSet{}:
      False{}
    case M.TestPassInfer{}:
      False{}
    case M.MultiRank{}:
      False{}
    case M.ForwardUnknown{}:
      False{}
    case M.StrategyUndeclared{}:
      False{}
    case M.SamplerSeamAbsent{}:
      False{}
    case M.Ensemble{}:
      False{}
    case M.FullCoilReference{}:
      False{}
    case M.CascadeRungOffLadder{}:
      False{}
    case M.InputNotKspace{}:
      False{}
    case M.AxisUndeclared{}:
      False{}
    case M.AxisInvalid{}:
      False{}
    case M.MaskDirectionUndeclared{}:
      False{}
    case M.MaskNotOnPeAxis{}:
      False{}
    case M.Multislice{}:
      False{}
    case M.Adapters{}:
      False{}
    case M.RecorruptedInference{}:
      False{}
    case M.CoilManifoldProjection{}:
      False{}
    case M.Compile{}:
      False{}

def first(b: Bool, +x: M.Why, +y: M.Why) -> M.Why:
  match b:
    case True{}:
      x
    case False{}:
      y

def one_rank(w: M.World) -> Bool:
  match w:
    case M.WZero{}:
      False{}
    case M.WOne{}:
      True{}
    case M.WMany{}:
      False{}

# The axis is declared, is -1 or -2, and the mask's lines run along it.
def axis_agrees(axis: M.Axis, +line: M.LineDim) -> Bool:
  match axis:
    case M.ANone{}:
      False{}
    case M.AM1{}:
      match line:
        case M.LNone{}:
          False{}
        case M.LM1{}:
          True{}
        case M.LM2{}:
          False{}
    case M.AM2{}:
      match line:
        case M.LNone{}:
          False{}
        case M.LM1{}:
          False{}
        case M.LM2{}:
          True{}
    case M.AxisOther{}:
      False{}

# The strategy's seam: a single forward, or a sampler whose four sampler facts hold.
def seam_ok(fwd: M.Fwd, +seam: Bool, +ens: Bool, +fcr: Bool, +rung: Bool) -> Bool:
  match fwd:
    case M.Undeclared{}:
      False{}
    case M.Single{}:
      True{}
    case M.Sampler{}:
      Bool.and(seam, Bool.and(Bool.not(ens), Bool.and(Bool.not(fcr), rung)))
    case M.FwdOther{}:
      False{}

def spec_admissible(+w: M.World, +sanity: Bool, +test: Bool, +tpi: Bool, +vo: Bool, +fwd: M.Fwd, +seam: Bool, +ens: Bool, +fcr: Bool, +rung: Bool, +ks: Bool, +axis: M.Axis, +line: M.LineDim, +ms: Bool, +ad: Bool, +rec: Bool, +cmp: Bool, +comp: Bool) -> Bool:
  Bool.and(one_rank(w), Bool.and(Bool.not(sanity), Bool.and(test, Bool.and(Bool.not(Bool.and(tpi, Bool.not(vo))), Bool.and(seam_ok(fwd, seam, ens, fcr, rung), Bool.and(ks, Bool.and(axis_agrees(axis, line), Bool.not(Bool.or(ms, Bool.or(ad, Bool.or(rec, Bool.or(cmp, comp))))))))))))

def forward_why(fwd: M.Fwd, +seam: Bool, +ens: Bool, +fcr: Bool, +rung: Bool, +rest: M.Why) -> M.Why:
  match fwd:
    case M.Undeclared{}:
      M.StrategyUndeclared{}
    case M.Single{}:
      rest
    case M.Sampler{}:
      first(Bool.not(seam), M.SamplerSeamAbsent{}, first(ens, M.Ensemble{}, first(fcr, M.FullCoilReference{}, first(Bool.not(rung), M.CascadeRungOffLadder{}, rest))))
    case M.FwdOther{}:
      M.ForwardUnknown{}

def axis_why(axis: M.Axis, +line: M.LineDim, +rest: M.Why) -> M.Why:
  match axis:
    case M.ANone{}:
      M.AxisUndeclared{}
    case M.AM1{}:
      match line:
        case M.LNone{}:
          M.MaskDirectionUndeclared{}
        case M.LM1{}:
          rest
        case M.LM2{}:
          M.MaskNotOnPeAxis{}
    case M.AM2{}:
      match line:
        case M.LNone{}:
          M.MaskDirectionUndeclared{}
        case M.LM1{}:
          M.MaskNotOnPeAxis{}
        case M.LM2{}:
          rest
    case M.AxisOther{}:
      M.AxisInvalid{}

def many_why(w: M.World, +rest: M.Why) -> M.Why:
  match w:
    case M.WZero{}:
      M.WorldSize{}
    case M.WOne{}:
      rest
    case M.WMany{}:
      M.MultiRank{}

# The documented 16-row order.
def spec_why(w: M.World, +sanity: Bool, +test: Bool, +tpi: Bool, +vo: Bool, +fwd: M.Fwd, +seam: Bool, +ens: Bool, +fcr: Bool, +rung: Bool, +ks: Bool, +axis: M.Axis, +line: M.LineDim, +ms: Bool, +ad: Bool, +rec: Bool, +cmp: Bool, +comp: Bool) -> M.Why:
  match w:
    case M.WZero{}:
      M.WorldSize{}
    case M.WOne{}:
      first(sanity, M.SanityCheck{}, first(Bool.not(test), M.NoTestSet{}, first(Bool.and(tpi, Bool.not(vo)), M.TestPassInfer{}, forward_why(fwd, seam, ens, fcr, rung, first(Bool.not(ks), M.InputNotKspace{}, axis_why(axis, line, first(ms, M.Multislice{}, first(ad, M.Adapters{}, first(rec, M.RecorruptedInference{}, first(cmp, M.CoilManifoldProjection{}, first(comp, M.Compile{}, M.Clear{})))))))))))
    case M.WMany{}:
      first(sanity, M.SanityCheck{}, first(Bool.not(test), M.NoTestSet{}, first(Bool.and(tpi, Bool.not(vo)), M.TestPassInfer{}, M.MultiRank{})))

def is_sampler(fwd: M.Fwd) -> Bool:
  match fwd:
    case M.Undeclared{}:
      False{}
    case M.Single{}:
      False{}
    case M.Sampler{}:
      True{}
    case M.FwdOther{}:
      False{}

# A sampler fact off a sampler decides as its passing value does.
def unless_sampler(fwd: M.Fwd, +b: Bool, +pass: Bool) -> Bool:
  match fwd:
    case M.Undeclared{}:
      pass
    case M.Single{}:
      pass
    case M.Sampler{}:
      b
    case M.FwdOther{}:
      pass

# The batch spec.
def runs_dropone(a: M.BAdm) -> Bool:
  match a:
    case M.Both{}:
      True{}
    case M.DropOnly{}:
      True{}
    case M.BRefused{+w}:
      False{}

def runs_addone(a: M.BAdm) -> Bool:
  match a:
    case M.Both{}:
      True{}
    case M.DropOnly{}:
      False{}
    case M.BRefused{+w}:
      False{}

def slice_ok(+mp: Bool, +fp: Bool, +lay: Bool, +lm: Bool, +ru: Bool, +det: Bool) -> Bool:
  Bool.and(mp, Bool.and(fp, Bool.and(lay, Bool.and(lm, Bool.and(ru, det)))))

def bfirst(b: Bool, +x: M.BAdm, +y: M.BAdm) -> M.BAdm:
  match b:
    case True{}:
      x
    case False{}:
      y

# The batch verdict: the first failing fact refuses, in the documented order; then add-one
# needs the measurement's own reference.
def spec_batch(+mp: Bool, +fp: Bool, +lay: Bool, +lm: Bool, +ru: Bool, +det: Bool, +ref: Bool) -> M.BAdm:
  bfirst(Bool.not(mp), M.BRefused{M.MaskAbsent{}}, bfirst(Bool.not(fp), M.BRefused{M.FullKspaceAbsent{}}, bfirst(Bool.not(lay), M.BRefused{M.LayoutMismatch{}}, bfirst(Bool.not(lm), M.BRefused{M.NotALineMask{}}, bfirst(Bool.not(ru), M.BRefused{M.RungUnusable{}}, bfirst(Bool.not(det), M.BRefused{M.Nondeterministic{}}, bfirst(ref, M.Both{}, M.DropOnly{})))))))

# Admitted at launch exactly when the spec admits.
law admitted_iff_spec:
  for w: M.World
  for sanity: Bool
  for test: Bool
  for tpi: Bool
  for vo: Bool
  for fwd: M.Fwd
  for seam: Bool
  for ens: Bool
  for fcr: Bool
  for rung: Bool
  for ks: Bool
  for axis: M.Axis
  for line: M.LineDim
  for ms: Bool
  for ad: Bool
  for rec: Bool
  for cmp: Bool
  for comp: Bool
  {ok_of(M.decide(w, sanity, test, tpi, vo, fwd, seam, ens, fcr, rung, ks, axis, line, ms, ad, rec, cmp, comp)) == spec_admissible(w, sanity, test, tpi, vo, fwd, seam, ens, fcr, rung, ks, axis, line, ms, ad, rec, cmp, comp) : Bool}

# A launch verdict carries no reason exactly when it admits; a refusal always has one.
law reason_clear_iff_admissible:
  for w: M.World
  for sanity: Bool
  for test: Bool
  for tpi: Bool
  for vo: Bool
  for fwd: M.Fwd
  for seam: Bool
  for ens: Bool
  for fcr: Bool
  for rung: Bool
  for ks: Bool
  for axis: M.Axis
  for line: M.LineDim
  for ms: Bool
  for ad: Bool
  for rec: Bool
  for cmp: Bool
  for comp: Bool
  {is_clear(why_of(M.decide(w, sanity, test, tpi, vo, fwd, seam, ens, fcr, rung, ks, axis, line, ms, ad, rec, cmp, comp))) == spec_admissible(w, sanity, test, tpi, vo, fwd, seam, ens, fcr, rung, ks, axis, line, ms, ad, rec, cmp, comp) : Bool}

# A refusal names the first row that fails, in the documented order.
law reason_is_first_match:
  for w: M.World
  for sanity: Bool
  for test: Bool
  for tpi: Bool
  for vo: Bool
  for fwd: M.Fwd
  for seam: Bool
  for ens: Bool
  for fcr: Bool
  for rung: Bool
  for ks: Bool
  for axis: M.Axis
  for line: M.LineDim
  for ms: Bool
  for ad: Bool
  for rec: Bool
  for cmp: Bool
  for comp: Bool
  {why_of(M.decide(w, sanity, test, tpi, vo, fwd, seam, ens, fcr, rung, ks, axis, line, ms, ad, rec, cmp, comp)) == spec_why(w, sanity, test, tpi, vo, fwd, seam, ens, fcr, rung, ks, axis, line, ms, ad, rec, cmp, comp) : M.Why}

# More than one rank is never admitted.
law multi_rank_never_admitted:
  for sanity: Bool
  for test: Bool
  for tpi: Bool
  for vo: Bool
  for fwd: M.Fwd
  for seam: Bool
  for ens: Bool
  for fcr: Bool
  for rung: Bool
  for ks: Bool
  for axis: M.Axis
  for line: M.LineDim
  for ms: Bool
  for ad: Bool
  for rec: Bool
  for cmp: Bool
  for comp: Bool
  {ok_of(M.decide(M.WMany{}, sanity, test, tpi, vo, fwd, seam, ens, fcr, rung, ks, axis, line, ms, ad, rec, cmp, comp)) == False{} : Bool}

# No admission without a declared test set.
law no_test_set_refuses:
  for w: M.World
  for sanity: Bool
  for tpi: Bool
  for vo: Bool
  for fwd: M.Fwd
  for seam: Bool
  for ens: Bool
  for fcr: Bool
  for rung: Bool
  for ks: Bool
  for axis: M.Axis
  for line: M.LineDim
  for ms: Bool
  for ad: Bool
  for rec: Bool
  for cmp: Bool
  for comp: Bool
  {ok_of(M.decide(w, sanity, False{}, tpi, vo, fwd, seam, ens, fcr, rung, ks, axis, line, ms, ad, rec, cmp, comp)) == False{} : Bool}

# A sanity-check run skips the test pass, so it refuses.
law sanity_check_refuses:
  for w: M.World
  for test: Bool
  for tpi: Bool
  for vo: Bool
  for fwd: M.Fwd
  for seam: Bool
  for ens: Bool
  for fcr: Bool
  for rung: Bool
  for ks: Bool
  for axis: M.Axis
  for line: M.LineDim
  for ms: Bool
  for ad: Bool
  for rec: Bool
  for cmp: Bool
  for comp: Bool
  {ok_of(M.decide(w, True{}, test, tpi, vo, fwd, seam, ens, fcr, rung, ks, axis, line, ms, ad, rec, cmp, comp)) == False{} : Bool}

# test_pass=infer refuses unless this launch is the validate-only test pass.
law deferred_test_pass_refuses:
  for w: M.World
  for sanity: Bool
  for test: Bool
  for fwd: M.Fwd
  for seam: Bool
  for ens: Bool
  for fcr: Bool
  for rung: Bool
  for ks: Bool
  for axis: M.Axis
  for line: M.LineDim
  for ms: Bool
  for ad: Bool
  for rec: Bool
  for cmp: Bool
  for comp: Bool
  {ok_of(M.decide(w, sanity, test, True{}, False{}, fwd, seam, ens, fcr, rung, ks, axis, line, ms, ad, rec, cmp, comp)) == False{} : Bool}

# A strategy without a declared seam refuses.
law undeclared_forward_refuses:
  for w: M.World
  for sanity: Bool
  for test: Bool
  for tpi: Bool
  for vo: Bool
  for seam: Bool
  for ens: Bool
  for fcr: Bool
  for rung: Bool
  for ks: Bool
  for axis: M.Axis
  for line: M.LineDim
  for ms: Bool
  for ad: Bool
  for rec: Bool
  for cmp: Bool
  for comp: Bool
  {ok_of(M.decide(w, sanity, test, tpi, vo, M.Undeclared{}, seam, ens, fcr, rung, ks, axis, line, ms, ad, rec, cmp, comp)) == False{} : Bool}

law unknown_forward_refuses:
  for w: M.World
  for sanity: Bool
  for test: Bool
  for tpi: Bool
  for vo: Bool
  for seam: Bool
  for ens: Bool
  for fcr: Bool
  for rung: Bool
  for ks: Bool
  for axis: M.Axis
  for line: M.LineDim
  for ms: Bool
  for ad: Bool
  for rec: Bool
  for cmp: Bool
  for comp: Bool
  {ok_of(M.decide(w, sanity, test, tpi, vo, M.FwdOther{}, seam, ens, fcr, rung, ks, axis, line, ms, ad, rec, cmp, comp)) == False{} : Bool}

# A sampler runs only through the k-space seam, as one member, against its own coil
# reference, at a rung on the validation ladder.
law sampler_without_seam_refuses:
  for w: M.World
  for sanity: Bool
  for test: Bool
  for tpi: Bool
  for vo: Bool
  for ens: Bool
  for fcr: Bool
  for rung: Bool
  for ks: Bool
  for axis: M.Axis
  for line: M.LineDim
  for ms: Bool
  for ad: Bool
  for rec: Bool
  for cmp: Bool
  for comp: Bool
  {ok_of(M.decide(w, sanity, test, tpi, vo, M.Sampler{}, False{}, ens, fcr, rung, ks, axis, line, ms, ad, rec, cmp, comp)) == False{} : Bool}

law sampler_ensemble_refuses:
  for w: M.World
  for sanity: Bool
  for test: Bool
  for tpi: Bool
  for vo: Bool
  for seam: Bool
  for fcr: Bool
  for rung: Bool
  for ks: Bool
  for axis: M.Axis
  for line: M.LineDim
  for ms: Bool
  for ad: Bool
  for rec: Bool
  for cmp: Bool
  for comp: Bool
  {ok_of(M.decide(w, sanity, test, tpi, vo, M.Sampler{}, seam, True{}, fcr, rung, ks, axis, line, ms, ad, rec, cmp, comp)) == False{} : Bool}

law sampler_full_coil_reference_refuses:
  for w: M.World
  for sanity: Bool
  for test: Bool
  for tpi: Bool
  for vo: Bool
  for seam: Bool
  for ens: Bool
  for rung: Bool
  for ks: Bool
  for axis: M.Axis
  for line: M.LineDim
  for ms: Bool
  for ad: Bool
  for rec: Bool
  for cmp: Bool
  for comp: Bool
  {ok_of(M.decide(w, sanity, test, tpi, vo, M.Sampler{}, seam, ens, True{}, rung, ks, axis, line, ms, ad, rec, cmp, comp)) == False{} : Bool}

law sampler_rung_off_ladder_refuses:
  for w: M.World
  for sanity: Bool
  for test: Bool
  for tpi: Bool
  for vo: Bool
  for seam: Bool
  for ens: Bool
  for fcr: Bool
  for ks: Bool
  for axis: M.Axis
  for line: M.LineDim
  for ms: Bool
  for ad: Bool
  for rec: Bool
  for cmp: Bool
  for comp: Bool
  {ok_of(M.decide(w, sanity, test, tpi, vo, M.Sampler{}, seam, ens, fcr, False{}, ks, axis, line, ms, ad, rec, cmp, comp)) == False{} : Bool}

# The four sampler facts are read only under a sampler: elsewhere any value decides as
# the passing one does.
law sampler_rows_read_only_under_sampler:
  for w: M.World
  for sanity: Bool
  for test: Bool
  for tpi: Bool
  for vo: Bool
  for fwd: M.Fwd
  for seam: Bool
  for ens: Bool
  for fcr: Bool
  for rung: Bool
  for ks: Bool
  for axis: M.Axis
  for line: M.LineDim
  for ms: Bool
  for ad: Bool
  for rec: Bool
  for cmp: Bool
  for comp: Bool
  {M.decide(w, sanity, test, tpi, vo, fwd, seam, ens, fcr, rung, ks, axis, line, ms, ad, rec, cmp, comp) == M.decide(w, sanity, test, tpi, vo, fwd, unless_sampler(fwd, seam, True{}), unless_sampler(fwd, ens, False{}), unless_sampler(fwd, fcr, False{}), unless_sampler(fwd, rung, True{}), ks, axis, line, ms, ad, rec, cmp, comp) : M.Adm}

# The network input must be the measurement perturbed.
law loader_must_serve_kspace:
  for w: M.World
  for sanity: Bool
  for test: Bool
  for tpi: Bool
  for vo: Bool
  for fwd: M.Fwd
  for seam: Bool
  for ens: Bool
  for fcr: Bool
  for rung: Bool
  for axis: M.Axis
  for line: M.LineDim
  for ms: Bool
  for ad: Bool
  for rec: Bool
  for cmp: Bool
  for comp: Bool
  {ok_of(M.decide(w, sanity, test, tpi, vo, fwd, seam, ens, fcr, rung, False{}, axis, line, ms, ad, rec, cmp, comp)) == False{} : Bool}

# An admitted run declares a phase-encode axis of -1 or -2 and its mask's lines run
# along it.
law admitted_axis_agrees_with_mask:
  for w: M.World
  for sanity: Bool
  for test: Bool
  for tpi: Bool
  for vo: Bool
  for fwd: M.Fwd
  for seam: Bool
  for ens: Bool
  for fcr: Bool
  for rung: Bool
  for ks: Bool
  for axis: M.Axis
  for line: M.LineDim
  for ms: Bool
  for ad: Bool
  for rec: Bool
  for cmp: Bool
  for comp: Bool
  {Bool.and(ok_of(M.decide(w, sanity, test, tpi, vo, fwd, seam, ens, fcr, rung, ks, axis, line, ms, ad, rec, cmp, comp)), Bool.not(axis_agrees(axis, line))) == False{} : Bool}

# Anything that changes per copy between loader and scorer refuses.
law multislice_refuses:
  for w: M.World
  for sanity: Bool
  for test: Bool
  for tpi: Bool
  for vo: Bool
  for fwd: M.Fwd
  for seam: Bool
  for ens: Bool
  for fcr: Bool
  for rung: Bool
  for ks: Bool
  for axis: M.Axis
  for line: M.LineDim
  for ad: Bool
  for rec: Bool
  for cmp: Bool
  for comp: Bool
  {ok_of(M.decide(w, sanity, test, tpi, vo, fwd, seam, ens, fcr, rung, ks, axis, line, True{}, ad, rec, cmp, comp)) == False{} : Bool}

law adapters_refuse:
  for w: M.World
  for sanity: Bool
  for test: Bool
  for tpi: Bool
  for vo: Bool
  for fwd: M.Fwd
  for seam: Bool
  for ens: Bool
  for fcr: Bool
  for rung: Bool
  for ks: Bool
  for axis: M.Axis
  for line: M.LineDim
  for ms: Bool
  for rec: Bool
  for cmp: Bool
  for comp: Bool
  {ok_of(M.decide(w, sanity, test, tpi, vo, fwd, seam, ens, fcr, rung, ks, axis, line, ms, True{}, rec, cmp, comp)) == False{} : Bool}

law recorrupted_inference_refuses:
  for w: M.World
  for sanity: Bool
  for test: Bool
  for tpi: Bool
  for vo: Bool
  for fwd: M.Fwd
  for seam: Bool
  for ens: Bool
  for fcr: Bool
  for rung: Bool
  for ks: Bool
  for axis: M.Axis
  for line: M.LineDim
  for ms: Bool
  for ad: Bool
  for cmp: Bool
  for comp: Bool
  {ok_of(M.decide(w, sanity, test, tpi, vo, fwd, seam, ens, fcr, rung, ks, axis, line, ms, ad, True{}, cmp, comp)) == False{} : Bool}

law coil_manifold_projection_refuses:
  for w: M.World
  for sanity: Bool
  for test: Bool
  for tpi: Bool
  for vo: Bool
  for fwd: M.Fwd
  for seam: Bool
  for ens: Bool
  for fcr: Bool
  for rung: Bool
  for ks: Bool
  for axis: M.Axis
  for line: M.LineDim
  for ms: Bool
  for ad: Bool
  for rec: Bool
  for comp: Bool
  {ok_of(M.decide(w, sanity, test, tpi, vo, fwd, seam, ens, fcr, rung, ks, axis, line, ms, ad, rec, True{}, comp)) == False{} : Bool}

law compile_refuses:
  for w: M.World
  for sanity: Bool
  for test: Bool
  for tpi: Bool
  for vo: Bool
  for fwd: M.Fwd
  for seam: Bool
  for ens: Bool
  for fcr: Bool
  for rung: Bool
  for ks: Bool
  for axis: M.Axis
  for line: M.LineDim
  for ms: Bool
  for ad: Bool
  for rec: Bool
  for cmp: Bool
  {ok_of(M.decide(w, sanity, test, tpi, vo, fwd, seam, ens, fcr, rung, ks, axis, line, ms, ad, rec, cmp, True{})) == False{} : Bool}

# The launch model is the policy, on every input.
law model_is_spec:
  for w: M.World
  for sanity: Bool
  for test: Bool
  for tpi: Bool
  for vo: Bool
  for fwd: M.Fwd
  for seam: Bool
  for ens: Bool
  for fcr: Bool
  for rung: Bool
  for ks: Bool
  for axis: M.Axis
  for line: M.LineDim
  for ms: Bool
  for ad: Bool
  for rec: Bool
  for cmp: Bool
  for comp: Bool
  {M.decide(w, sanity, test, tpi, vo, fwd, seam, ens, fcr, rung, ks, axis, line, ms, ad, rec, cmp, comp) == M.Adm{spec_admissible(w, sanity, test, tpi, vo, fwd, seam, ens, fcr, rung, ks, axis, line, ms, ad, rec, cmp, comp), spec_why(w, sanity, test, tpi, vo, fwd, seam, ens, fcr, rung, ks, axis, line, ms, ad, rec, cmp, comp)} : M.Adm}

# Add-one never runs when the fully sampled k-space is not the measurement's own
# acquisition.
law addone_never_with_mismatched_reference:
  for mp: Bool
  for fp: Bool
  for lay: Bool
  for lm: Bool
  for ru: Bool
  for det: Bool
  {runs_addone(M.batch(mp, fp, lay, lm, ru, det, False{})) == False{} : Bool}

# Drop-one runs exactly when the six slice facts hold, whatever the reference: the
# reference mismatch is a partial admission (admitted, drop-one only), not a refusal.
law dropone_runs_iff_slice_admitted:
  for mp: Bool
  for fp: Bool
  for lay: Bool
  for lm: Bool
  for ru: Bool
  for det: Bool
  for ref: Bool
  {runs_dropone(M.batch(mp, fp, lay, lm, ru, det, ref)) == slice_ok(mp, fp, lay, lm, ru, det) : Bool}

law addone_runs_iff_slice_admitted_and_reference_matches:
  for mp: Bool
  for fp: Bool
  for lay: Bool
  for lm: Bool
  for ru: Bool
  for det: Bool
  for ref: Bool
  {runs_addone(M.batch(mp, fp, lay, lm, ru, det, ref)) == Bool.and(slice_ok(mp, fp, lay, lm, ru, det), ref) : Bool}

# The batch model is the policy, on every input: each refusal names the
# first failing fact.
law batch_is_spec:
  for mp: Bool
  for fp: Bool
  for lay: Bool
  for lm: Bool
  for ru: Bool
  for det: Bool
  for ref: Bool
  {M.batch(mp, fp, lay, lm, ru, det, ref) == spec_batch(mp, fp, lay, lm, ru, det, ref) : M.BAdm}
