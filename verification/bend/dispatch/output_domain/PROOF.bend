import Base
import ./LAWS.bend as Laws
import ./model.bend as M

def loader_spec(serves: Bool, coil_img: Bool) -> {M.loader(serves, coil_img) == Laws.spec_loader(serves, coil_img) : M.Out}:
  match serves:
    case True{}:
      {==}
    case False{}:
      match coil_img:
        case True{}:
          {==}
        case False{}:
          {==}

def fallback_spec(lk: Bool, li: Bool, recon: Bool, serves: Bool, coil_img: Bool) -> {M.fallback(lk, li, recon, serves, coil_img) == Laws.spec_fallback(lk, li, recon, serves, coil_img) : M.Out}:
  match lk:
    case True{}:
      {==}
    case False{}:
      match li:
        case True{}:
          {==}
        case False{}:
          match recon:
            case True{}:
              {==}
            case False{}:
              loader_spec(serves, coil_img)

def Laws.model_is_spec(t, r, lk, li, recon, serves, coil_img, l):
  match t:
    case M.Undeclared{}:
      match r:
        case M.Absent{}:
          fallback_spec(lk, li, recon, serves, coil_img)
        case M.Registers{+d}:
          {==}
        case M.Ambiguous{}:
          fallback_spec(lk, li, recon, serves, coil_img)
    case M.Says{+d}:
      {==}
    case M.Unknown{}:
      {==}

def Laws.declared_output_is_built(d, r, lk, li, recon, serves, coil_img, l):
  {==}

def Laws.registry_decides_only_when_undeclared(d, e, lk, li, recon, serves, coil_img, l):
  {==}

def Laws.unknown_domain_refused(r, lk, li, recon, serves, coil_img, l):
  {==}

def Laws.loss_domain_never_decides(t, r, lk, li, recon, serves, coil_img, l, m):
  match t:
    case M.Undeclared{}:
      {==}
    case M.Says{+d}:
      {==}
    case M.Unknown{}:
      {==}

def Laws.unregistered_model_falls_to_the_tables(lk, li, recon, serves, coil_img, l):
  fallback_spec(lk, li, recon, serves, coil_img)

def Laws.default_only_when_nothing_decides(l):
  {==}
