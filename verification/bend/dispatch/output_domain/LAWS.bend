import Base
import ./model.bend as M

# Intent: the domain a generator emits (k-space or image) is the one the arm declares.
# A declared model.target_domain is built as declared and outranks every other tier; the
# model's own @register_model output_domain decides only when the arm declares nothing;
# a declared value that names no domain refuses, never falls through (non-negotiable 3).
# The loss domain (losses.policy.output_domain) is a different quantity, the domain the
# loss reads the prediction in, and never changes the generator's output domain: the VF
# arms set it to kspace over image backbones on purpose (the domain-owner ruling of
# 2026-11-20, which elected resolve_output_domain the one owner of this question). With
# no declaration and no registration, the legacy tables, the physics flag and the loader
# decide in that order, and the image default fires only when none of them does
# (constitution Article 6). Owned by a human.
#
# Scope: proved of resolve_output_domain (infrastructure/training/utils/
# domain_inference.py). The differential test supplies from live code: model.target_domain
# as the config holds it, registered_output_domain's answer over the populated
# MODEL_REGISTRY (and the raw capability, to tell an absent registration from one naming
# no single domain), membership of KNOWN_KSPACE_OUTPUT_MODELS and
# KNOWN_IMAGE_OUTPUT_MODELS, physics.kspace.enable_kspace_recon, loader_serves_kspace and
# the coil mode against IMAGE_DOMAIN_COIL_MODES. It binds the model to
# resolve_output_domain (domain and tier) on a finite fact space drawn from the live
# registry and on live arms through plan_facts.output_domain. NOT covered: whether
# model.output_type and training.output_domain agree with the decision (the decision
# does not read them; scripts/ci/check_domain_declarations_agree.py owns that, with its
# ratchet baseline); loader_serves_kspace itself (its own owner); which models the legacy
# tables list; and a registration naming several domains (a tuple), which abstains today
# and falls to the tables, although registered_output_domain's docstring says such a
# model needs model.target_domain: an open owner decision this law set does not pick.

def spec_loader(serves: Bool, coil_img: Bool) -> M.Out:
  match serves:
    case True{}:
      M.Decided{M.Kspace{}, M.LoaderServes{}}
    case False{}:
      match coil_img:
        case True{}:
          M.Decided{M.Image{}, M.LoaderServes{}}
        case False{}:
          M.Decided{M.Image{}, M.Default{}}

# With nothing declared or registered: the k-space table, the image table, the physics
# flag, then the loader; the image default only when none of them decides.
def spec_fallback(lk: Bool, li: Bool, recon: Bool, serves: Bool, coil_img: Bool) -> M.Out:
  match lk:
    case True{}:
      M.Decided{M.Kspace{}, M.Listed{}}
    case False{}:
      match li:
        case True{}:
          M.Decided{M.Image{}, M.Listed{}}
        case False{}:
          match recon:
            case True{}:
              M.Decided{M.Kspace{}, M.PhysicsRecon{}}
            case False{}:
              spec_loader(serves, coil_img)

def spec_registered(+r: M.Reg, lk: Bool, li: Bool, recon: Bool, serves: Bool, coil_img: Bool) -> M.Out:
  match r:
    case M.Absent{}:
      spec_fallback(lk, li, recon, serves, coil_img)
    case M.Registers{+d}:
      M.Decided{d, M.Registered{}}
    case M.Ambiguous{}:
      spec_fallback(lk, li, recon, serves, coil_img)

# The whole policy: a declaration decides, else the registration, else the fallback; a
# declaration naming no domain refuses; the loss domain is not an input of the policy.
def spec_decide(+t: M.Decl, +r: M.Reg, lk: Bool, li: Bool, recon: Bool, serves: Bool, coil_img: Bool) -> M.Out:
  match t:
    case M.Undeclared{}:
      spec_registered(r, lk, li, recon, serves, coil_img)
    case M.Says{+d}:
      M.Decided{d, M.Declared{}}
    case M.Unknown{}:
      M.Refused{}

# The model is the policy, on every input.
law model_is_spec:
  for +t: M.Decl
  for +r: M.Reg
  for lk: Bool
  for li: Bool
  for recon: Bool
  for serves: Bool
  for coil_img: Bool
  for +l: M.Loss
  {M.decide(t, r, lk, li, recon, serves, coil_img, l) == spec_decide(t, r, lk, li, recon, serves, coil_img) : M.Out}

# A declared target_domain is built as declared, at the declaration tier, whatever the
# registry, the tables, the physics flag, the loader or the loss domain say.
law declared_output_is_built:
  for +d: M.Dom
  for +r: M.Reg
  for lk: Bool
  for li: Bool
  for recon: Bool
  for serves: Bool
  for coil_img: Bool
  for +l: M.Loss
  {M.decide(M.Says{d}, r, lk, li, recon, serves, coil_img, l) == M.Decided{d, M.Declared{}} : M.Out}

# The registration decides when the arm declares nothing, and a declaration outranks it.
law registry_decides_only_when_undeclared:
  for +d: M.Dom
  for +e: M.Dom
  for lk: Bool
  for li: Bool
  for recon: Bool
  for serves: Bool
  for coil_img: Bool
  for +l: M.Loss
  {[M.decide(M.Undeclared{}, M.Registers{d}, lk, li, recon, serves, coil_img, l), M.decide(M.Says{e}, M.Registers{d}, lk, li, recon, serves, coil_img, l)] == [M.Decided{d, M.Registered{}}, M.Decided{e, M.Declared{}}] : List<M.Out>}

# A declared target_domain that names no domain refuses: no tier below decides for it.
law unknown_domain_refused:
  for +r: M.Reg
  for lk: Bool
  for li: Bool
  for recon: Bool
  for serves: Bool
  for coil_img: Bool
  for +l: M.Loss
  {M.decide(M.Unknown{}, r, lk, li, recon, serves, coil_img, l) == M.Refused{} : M.Out}

# The loss domain never changes the generator's output domain or its tier.
law loss_domain_never_decides:
  for +t: M.Decl
  for +r: M.Reg
  for lk: Bool
  for li: Bool
  for recon: Bool
  for serves: Bool
  for coil_img: Bool
  for +l: M.Loss
  for +m: M.Loss
  {M.decide(t, r, lk, li, recon, serves, coil_img, l) == M.decide(t, r, lk, li, recon, serves, coil_img, m) : M.Out}

# With no declaration and no registration, the tables, the physics flag and the loader
# decide in that order.
law unregistered_model_falls_to_the_tables:
  for lk: Bool
  for li: Bool
  for recon: Bool
  for serves: Bool
  for coil_img: Bool
  for +l: M.Loss
  {M.decide(M.Undeclared{}, M.Absent{}, lk, li, recon, serves, coil_img, l) == spec_fallback(lk, li, recon, serves, coil_img) : M.Out}

# The image default fires when nothing decides, and is stated as the default tier.
law default_only_when_nothing_decides:
  for +l: M.Loss
  {M.decide(M.Undeclared{}, M.Absent{}, False{}, False{}, False{}, False{}, False{}, l) == M.Decided{M.Image{}, M.Default{}} : M.Out}
