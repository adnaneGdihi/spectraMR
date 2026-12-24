import Base
import ./model.bend as M

# Intent, stated independently of model.bend. A k-space cold-diffusion arm trains and
# samples the rungs its YAML declares. The backbone receives the diffusion timestep when
# it reads it and never when it does not (non-negotiable 16: a delivered input is one the
# production path consumes), and a backbone that reads neither the timestep nor the rung
# mask cannot tell its rungs apart and is refused (non-negotiable 3). Contrast
# conditioning is built only for two or more contrasts the backbone reads; a declared
# conditioning that would run without its embedding (one contrast, a missing
# `contrast_idx`, a stray `contrast_idx` with no embedding, a chain branch that ignores
# the contrast) refuses rather than dropping it in silence (non-negotiable 3). The step a
# training row is labelled with and the step the sampler draws for that rung are the
# same rung: a post-hoc snap that moved a mask off its rung while the row kept its label
# is #1295, and a declared rung realised at no timestep must raise (#1171). Owned by a
# human.
#
# Scope: proved of `backbone_reads_timestep` (models/generators/backbone_capabilities.py)
# with the rung check of `_conditioning_defects`, of `contrast_conditioning_mode` and
# `contrast_index_route` (models/generators/kspace_cold_diffusion/kwarg_refusals/
# conditioning.py), and of the step schedule behind `rung_for_acceleration`
# (models/diffusion/cold_rung.py; `get_acceleration_factor` and
# `timestep_for_acceleration` in infrastructure/physics/sampling.py), given their inputs.
# The differential supplies each registered and chain backbone's declared capabilities
# and, for the ladder, ladder values as equality-class ids at the schedule's 1e-6. The
# ladder laws are proved on the kspace_filling arm's ladder (35 distinct rungs over
# T = 35) and on a 36-rung variant, not for every ladder length. Not covered: the float
# tolerance itself, the IDENTITY rung status, what a registry trunk that ignores the
# contrast does beyond never embedding it, and any backbone outside the registry.

def spec_time(rt: Bool, rm: Bool) -> M.TRoute:
  match rt:
    case True{}:
      M.Delivered{}
    case False{}:
      match rm:
        case True{}:
          M.Withheld{}
        case False{}:
          M.RungBlind{}

def is_delivered(r: M.TRoute) -> Bool:
  match r:
    case M.Delivered{}:
      True{}
    case M.Withheld{}:
      False{}
    case M.RungBlind{}:
      False{}

def is_two(n: M.Count) -> Bool:
  match n:
    case M.NoContrast{}:
      False{}
    case M.OneContrast{}:
      False{}
    case M.Contrasts{}:
      True{}

def is_embeds(r: M.CRoute) -> Bool:
  match r:
    case M.Off{}:
      False{}
    case M.Embeds{}:
      True{}
    case M.Ignored{}:
      False{}
    case M.TooFew{}:
      False{}
    case M.ChainBlind{}:
      False{}
    case M.NoIndex{}:
      False{}
    case M.StrayIndex{}:
      False{}

def is_chain_refusal(r: M.CRoute) -> Bool:
  match r:
    case M.Off{}:
      False{}
    case M.Embeds{}:
      False{}
    case M.Ignored{}:
      False{}
    case M.TooFew{}:
      False{}
    case M.ChainBlind{}:
      True{}
    case M.NoIndex{}:
      False{}
    case M.StrayIndex{}:
      False{}

# The time route is the intent for every declared capability pair.
law model_is_spec:
  for +rt: Bool
  for +rm: Bool
  {M.time_route(rt, rm) == spec_time(rt, rm) : M.TRoute}

# A backbone that reads the timestep receives it (NN16).
law t_reaches_a_backbone_that_reads_it:
  for +rm: Bool
  {M.time_route(True{}, rm) == M.Delivered{} : M.TRoute}

# A backbone that does not read the timestep never receives it (NN16).
law t_withheld_from_a_backbone_that_does_not_read_it:
  for +rm: Bool
  {is_delivered(M.time_route(False{}, rm)) == False{} : Bool}

# A backbone that reads neither timestep nor rung mask is refused (NN3).
law a_rung_blind_backbone_is_refused:
  {M.time_route(False{}, False{}) == M.RungBlind{} : M.TRoute}

# The contrast embedding is used exactly when two or more contrasts are declared and the
# backbone reads them (NN3, NN16).
law embedding_iff_two_contrasts_read:
  for +n: M.Count
  for +rc: Bool
  for +chain: Bool
  {is_embeds(M.contrast_route(n, rc, chain, True{})) == Bool.and(is_two(n), rc) : Bool}

# With no contrasts declared and no index passed, nothing is conditioned on.
law no_contrast_conditions_on_nothing:
  for +rc: Bool
  for +chain: Bool
  {M.contrast_route(M.NoContrast{}, rc, chain, False{}) == M.Off{} : M.CRoute}

# One contrast cannot be told apart from itself: it refuses (NN3).
law one_contrast_is_refused:
  for +rc: Bool
  for +chain: Bool
  for +has: Bool
  {M.contrast_route(M.OneContrast{}, rc, chain, has) == M.TooFew{} : M.CRoute}

# A built embedding that receives no contrast_idx refuses, never runs unconditioned (NN3).
law missing_contrast_idx_raises:
  for +chain: Bool
  {M.contrast_route(M.Contrasts{}, True{}, chain, False{}) == M.NoIndex{} : M.CRoute}

# A contrast_idx with no embedding to receive it refuses, never is dropped (NN3).
law stray_contrast_idx_raises:
  for +rc: Bool
  for +chain: Bool
  {M.contrast_route(M.NoContrast{}, rc, chain, True{}) == M.StrayIndex{} : M.CRoute}

# A contrast-blind backbone never embeds: a chain branch refuses, a trunk does not embed (NN3).
law a_contrast_blind_backbone_never_embeds:
  for +has: Bool
  {[is_chain_refusal(M.contrast_route(M.Contrasts{}, False{}, True{}, has)), is_embeds(M.contrast_route(M.Contrasts{}, False{}, False{}, has))] == [True{}, False{}] : List<Bool>}

# On the arm's 35-rung ladder over T = 35, training labels step t with rung t: every
# declared rung is trained, one per step (#1295).
law training_labels_each_step_with_its_rung:
  {M.labels([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34], [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34], 34) == [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34] : +List<U32>}

# On that ladder, the sampler draws for each step's rung the very step training labelled
# with it: train equals sample (#1295).
law training_and_sampler_agree_on_the_ladder:
  {M.round_trips([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34], [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34], 34) == [M.At{0}, M.At{1}, M.At{2}, M.At{3}, M.At{4}, M.At{5}, M.At{6}, M.At{7}, M.At{8}, M.At{9}, M.At{10}, M.At{11}, M.At{12}, M.At{13}, M.At{14}, M.At{15}, M.At{16}, M.At{17}, M.At{18}, M.At{19}, M.At{20}, M.At{21}, M.At{22}, M.At{23}, M.At{24}, M.At{25}, M.At{26}, M.At{27}, M.At{28}, M.At{29}, M.At{30}, M.At{31}, M.At{32}, M.At{33}, M.At{34}] : +List<M.Rung>}

# An acceleration outside the declared ladder is never sampled at a default step (NN3).
law an_undeclared_rung_is_not_sampled:
  {M.sampler([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34], 35, 34) == M.NotDeclared{} : M.Rung}

# A declared rung that no step realises (rung 17 of 36 over T = 35) refuses, never snaps
# to a neighbour (#1171).
law an_unrealised_rung_refuses:
  {M.sampler([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35], 17, 34) == M.Unrealised{} : M.Rung}
