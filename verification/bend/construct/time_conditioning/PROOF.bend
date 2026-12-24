import Base
import ./LAWS.bend as Laws
import ./model.bend as M

def Laws.model_is_spec(rt, rm):
  match rt rm:
    case True{} True{}:
      {==}
    case True{} False{}:
      {==}
    case False{} True{}:
      {==}
    case False{} False{}:
      {==}

def Laws.t_reaches_a_backbone_that_reads_it(rm):
  {==}

def Laws.t_withheld_from_a_backbone_that_does_not_read_it(rm):
  match rm:
    case True{}:
      {==}
    case False{}:
      {==}

def Laws.a_rung_blind_backbone_is_refused():
  {==}

def Laws.embedding_iff_two_contrasts_read(n, rc, chain):
  match n rc chain:
    case M.NoContrast{} _ _:
      {==}
    case M.OneContrast{} _ _:
      {==}
    case M.Contrasts{} True{} _:
      {==}
    case M.Contrasts{} False{} True{}:
      {==}
    case M.Contrasts{} False{} False{}:
      {==}

def Laws.no_contrast_conditions_on_nothing(rc, chain):
  {==}

def Laws.one_contrast_is_refused(rc, chain, has):
  {==}

def Laws.missing_contrast_idx_raises(chain):
  {==}

def Laws.stray_contrast_idx_raises(rc, chain):
  {==}

def Laws.a_contrast_blind_backbone_never_embeds(has):
  {==}

def Laws.training_labels_each_step_with_its_rung():
  {==}

def Laws.training_and_sampler_agree_on_the_ladder():
  {==}

def Laws.an_undeclared_rung_is_not_sampled():
  {==}

def Laws.an_unrealised_rung_refuses():
  {==}
