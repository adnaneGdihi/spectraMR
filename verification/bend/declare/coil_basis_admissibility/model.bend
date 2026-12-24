import Base

# coil_basis_refusals (config/schemas/coil_basis_rules.py) as a decision: one Bool per
# refusal route, in ROUTES order. The data block decides its two routes without the run;
# the run routes need the rest. Python supplies the facts (CoilBasisFacts.flags):
#   sub  data.coils dropout or eval_keep declared     wh  data.coils.whitening.enabled
#   src  the resolved DC noise source is whitened     kcd model_type is k-space cold diffusion
#   ag   backbone_type is coil-agnostic (absent: no)  pn  data.coils.processing_mode is none
#   ekf  eval_keep with eval_keep_reference full      sa  scoring output_transform is ifft_sense_adjoint

def block_refusals(+sub: Bool, +wh: Bool, +pn: Bool) -> List<Bool>:
  [Bool.and(sub, Bool.not(pn)), Bool.and(wh, Bool.not(pn))]

def run_refusals(+sub: Bool, +wh: Bool, +src: Bool, +kcd: Bool, +ag: Bool, +ekf: Bool, +sa: Bool) -> List<Bool>:
  [Bool.and(src, Bool.not(wh)), Bool.and(wh, Bool.not(src)), Bool.and(wh, Bool.not(kcd)), Bool.and(sub, Bool.not(wh)), Bool.and(sub, Bool.not(ag)), Bool.and(ekf, Bool.not(sa))]

def any(xs: List<Bool>) -> Bool:
  match xs:
    case Nil{}:
      False{}
    case Con{h, t}:
      Bool.or(h, any(t))

def block_admit(+sub: Bool, +wh: Bool, +pn: Bool) -> Bool:
  Bool.not(any(block_refusals(sub, wh, pn)))

def admit(+sub: Bool, +wh: Bool, +src: Bool, +kcd: Bool, +ag: Bool, +pn: Bool, +ekf: Bool, +sa: Bool) -> Bool:
  Bool.and(block_admit(sub, wh, pn), Bool.not(any(run_refusals(sub, wh, src, kcd, ag, ekf, sa))))
