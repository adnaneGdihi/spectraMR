import Base
import ./model.bend as M

# Intent: an arm is served and scored in one coil basis, the one its noise level
# describes. Data consistency acts in the measurement's noise basis, and its noise level
# belongs to the coils actually served (data contract 2026-11-20, I4); a whitened tensor
# is mapped back to raw coils before it is scored, which only k-space cold diffusion does
# (I9). Hence: whitening and the whitened noise source come together; whitening mixes
# physical coils only; whitening runs only under k-space cold diffusion; dropping coils
# (dropout or eval_keep) needs whitening, physical coils and a coil-agnostic backbone; a
# full-coil eval_keep reference needs the SENSE-adjoint scoring transform; and the data
# block refuses on its own what it can decide alone. Owned by a human.
#
# Scope: proved of `coil_basis_refusals` (config/schemas/coil_basis_rules.py), the one
# decision read by CoilsConfigSchema._coil_subset_keeps_physical_coils and
# DataConfigSchema._coil_whitening_is_backed (schemas/data.py) and by
# TrainingSettings._whitened_noise_source_iff_whitened_coils,
# _coil_whitening_needs_kspace_cold_diffusion, _coil_subset_needs_a_coil_agnostic_backbone
# and _full_coil_reference_needs_the_sense_adjoint (settings.py). The differential
# (tests/verification/bend/test_bend_coil_basis_admissibility.py) checks every route on
# all 256 flag vectors, and on cases built from live schema values through the production
# fact builders `block_facts`, `run_declarations` and `CoilBasisFacts.flags`, with the
# noise source compared against `dc_settings.noise_sigma_source`. NOT covered: the
# predicates `is_kspace_cold_diffusion` and `is_coil_agnostic_backbone` are supplied
# facts, not proven; model_type values come from the experiment corpus, not the model
# registry; which validator raises each route, and the message it raises, are checked
# by tests/unit/config/schemas/test_coil_basis_rules.py, not here; the ensemble_samples,
# log-scaling, committed-source and n2n refusals beside these routes are not modelled.

def implies(a: Bool, b: Bool) -> Bool:
  match a:
    case False{}:
      True{}
    case True{}:
      b

def spec_block(+sub: Bool, +wh: Bool, +pn: Bool) -> Bool:
  Bool.and(implies(sub, pn), implies(wh, pn))

def spec_admit(+sub: Bool, +wh: Bool, +src: Bool, +kcd: Bool, +ag: Bool, +pn: Bool, +ekf: Bool, +sa: Bool) -> Bool:
  Bool.and(implies(src, wh), Bool.and(implies(wh, src), Bool.and(implies(wh, pn), Bool.and(implies(wh, kcd), Bool.and(implies(sub, Bool.and(wh, Bool.and(ag, pn))), implies(ekf, sa))))))

# The model is the policy, on every input.
law model_is_spec:
  for +sub: Bool
  for +wh: Bool
  for +src: Bool
  for +kcd: Bool
  for +ag: Bool
  for +pn: Bool
  for +ekf: Bool
  for +sa: Bool
  {M.admit(sub, wh, src, kcd, ag, pn, ekf, sa) == spec_admit(sub, wh, src, kcd, ag, pn, ekf, sa) : Bool}

# The data block's own decision is its part of the policy.
law block_is_spec:
  for +sub: Bool
  for +wh: Bool
  for +pn: Bool
  {M.block_admit(sub, wh, pn) == spec_block(sub, wh, pn) : Bool}

# The data block alone refuses dropping coils that were combined or compressed first.
law coil_block_refuses_subset_on_combined_coils:
  for +wh: Bool
  {M.block_admit(True{}, wh, False{}) == False{} : Bool}

# Whitening mixes physical coils, so the data block alone refuses it on combined coils.
law whitening_sees_physical_coils:
  for +sub: Bool
  {M.block_admit(sub, True{}, False{}) == False{} : Bool}

# The whitened noise level on raw k-space is refused.
law whitened_source_needs_whitening:
  for +sub: Bool
  for +kcd: Bool
  for +ag: Bool
  for +pn: Bool
  for +ekf: Bool
  for +sa: Bool
  {M.admit(sub, False{}, True{}, kcd, ag, pn, ekf, sa) == False{} : Bool}

# Whitened k-space with a raw-basis noise level is refused.
law whitening_needs_whitened_source:
  for +sub: Bool
  for +kcd: Bool
  for +ag: Bool
  for +pn: Bool
  for +ekf: Bool
  for +sa: Bool
  {M.admit(sub, True{}, False{}, kcd, ag, pn, ekf, sa) == False{} : Bool}

# Only k-space cold diffusion maps whitened k-space back to raw coils before scoring.
law whitening_needs_kspace_cold_diffusion:
  for +sub: Bool
  for +src: Bool
  for +ag: Bool
  for +pn: Bool
  for +ekf: Bool
  for +sa: Bool
  {M.admit(sub, True{}, src, False{}, ag, pn, ekf, sa) == False{} : Bool}

# A coil subset without whitening averages the noise level over the zeroed coils.
law subset_needs_whitening:
  for +src: Bool
  for +kcd: Bool
  for +ag: Bool
  for +pn: Bool
  for +ekf: Bool
  for +sa: Bool
  {M.admit(True{}, False{}, src, kcd, ag, pn, ekf, sa) == False{} : Bool}

# A backbone outside the coil-agnostic set (unknown or absent included) never drops coils.
law unlisted_backbone_refused:
  for +wh: Bool
  for +src: Bool
  for +kcd: Bool
  for +pn: Bool
  for +ekf: Bool
  for +sa: Bool
  {M.admit(True{}, wh, src, kcd, False{}, pn, ekf, sa) == False{} : Bool}

# A full-coil reference without the SENSE-adjoint pairing is refused.
law full_reference_needs_adjoint:
  for +sub: Bool
  for +wh: Bool
  for +src: Bool
  for +kcd: Bool
  for +ag: Bool
  for +pn: Bool
  {M.admit(sub, wh, src, kcd, ag, pn, True{}, False{}) == False{} : Bool}

# Soundness: an admitted coil subset is whitened, with its own noise level, on physical
# coils, on a coil-agnostic backbone.
law subset_admitted_only_when_exact:
  for +wh: Bool
  for +src: Bool
  for +kcd: Bool
  for +ag: Bool
  for +pn: Bool
  for +ekf: Bool
  for +sa: Bool
  {Bool.and(M.admit(True{}, wh, src, kcd, ag, pn, ekf, sa), Bool.not(Bool.and(wh, Bool.and(ag, Bool.and(pn, src))))) == False{} : Bool}

# Every precondition met admits the subset.
law subset_admitted_when_exact:
  for +ekf: Bool
  {M.admit(True{}, True{}, True{}, True{}, True{}, True{}, ekf, True{}) == True{} : Bool}

# Whitened k-space with its own noise level, on physical coils, under k-space cold diffusion, is admitted.
law whitening_admitted_when_exact:
  for +ag: Bool
  for +sa: Bool
  {M.admit(False{}, True{}, True{}, True{}, ag, True{}, False{}, sa) == True{} : Bool}

# An arm declaring none of the coil-basis knobs is never refused by them.
law undeclared_coil_basis_admits:
  for +kcd: Bool
  for +ag: Bool
  for +pn: Bool
  for +sa: Bool
  {M.admit(False{}, False{}, False{}, kcd, ag, pn, False{}, sa) == True{} : Bool}

# Without a coil subset the backbone plays no part.
law backbone_irrelevant_without_subset:
  for +wh: Bool
  for +src: Bool
  for +kcd: Bool
  for +ag: Bool
  for +pn: Bool
  for +ekf: Bool
  for +sa: Bool
  {M.admit(False{}, wh, src, kcd, ag, pn, ekf, sa) == M.admit(False{}, wh, src, kcd, False{}, pn, ekf, sa) : Bool}

# Without whitening the model type plays no part.
law model_type_irrelevant_without_whitening:
  for +sub: Bool
  for +src: Bool
  for +kcd: Bool
  for +ag: Bool
  for +pn: Bool
  for +ekf: Bool
  for +sa: Bool
  {M.admit(sub, False{}, src, kcd, ag, pn, ekf, sa) == M.admit(sub, False{}, src, False{}, ag, pn, ekf, sa) : Bool}
