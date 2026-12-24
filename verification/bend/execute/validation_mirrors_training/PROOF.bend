import Base
import ./LAWS.bend as Laws
import ./model.bend as M

def conv(+m: M.MDom, r: Bool) -> {M.convert(r, m) == Laws.spec_model_domain(r, m) : M.Prep}:
  match m:
    case M.Undeclared{}:
      match r:
        case True{}:
          {==}
        case False{}:
          {==}
    case M.Says{+d}:
      match d:
        case M.Image{}:
          match r:
            case True{}:
              {==}
            case False{}:
              {==}
        case M.Kspace{}:
          match r:
            case True{}:
              {==}
            case False{}:
              {==}
    case M.Other{}:
      {==}

def kind_eq(+k: M.Form, br: Bool, it: Bool, +m: M.MDom) -> {M.prepare(M.Tensor{k}, it, m, br) == Laws.spec_tensor(br, k, it, m) : M.Prep}:
  match k:
    case M.Complex{}:
      match br:
        case True{}:
          {==}
        case False{}:
          conv(m, True{})
    case M.Stacked{}:
      match br:
        case True{}:
          match it:
            case True{}:
              {==}
            case False{}:
              {==}
        case False{}:
          conv(m, it)
    case M.Plain{}:
      match br:
        case True{}:
          {==}
        case False{}:
          conv(m, False{})

def Laws.model_is_spec(d, p, s, it, m, br):
  match d:
    case True{}:
      match p:
        case M.Train{}:
          match s:
            case M.Mapping{}:
              {==}
            case M.Tensor{+k}:
              kind_eq(k, br, it, m)
        case M.Val{}:
          match s:
            case M.Mapping{}:
              {==}
            case M.Tensor{+k}:
              kind_eq(k, br, it, m)
    case False{}:
      match p:
        case M.Train{}:
          {==}
        case M.Val{}:
          {==}

def Laws.validation_mirrors_training(d, s, it, m, br):
  {==}

def Laws.declared_off_never_prepares(p, s, it, m, br):
  match p:
    case M.Train{}:
      {==}
    case M.Val{}:
      {==}

def convert_by_domain(+d: M.Dom, r: Bool) -> {M.convert(r, M.Says{d}) == Laws.spec_convert(d, r) : M.Prep}:
  match d:
    case M.Image{}:
      match r:
        case True{}:
          {==}
        case False{}:
          {==}
    case M.Kspace{}:
      match r:
        case True{}:
          {==}
        case False{}:
          {==}

def converted(+k: M.Form, it: Bool, +d: M.Dom) -> {M.prepare(M.Tensor{k}, it, M.Says{d}, False{}) == Laws.spec_convert(d, Laws.spec_reads_kspace(k, it)) : M.Prep}:
  match k:
    case M.Complex{}:
      convert_by_domain(d, True{})
    case M.Stacked{}:
      convert_by_domain(d, it)
    case M.Plain{}:
      convert_by_domain(d, False{})

def Laws.conversion_follows_the_domains(p, k, it, d):
  match p:
    case M.Train{}:
      converted(k, it, d)
    case M.Val{}:
      converted(k, it, d)

def undeclared(+k: M.Form, br: Bool, it: Bool) -> {M.prepare(M.Tensor{k}, it, M.Undeclared{}, br) == M.prepare(M.Tensor{k}, it, M.Says{M.Image{}}, br) : M.Prep}:
  match k:
    case M.Complex{}:
      match br:
        case True{}:
          {==}
        case False{}:
          {==}
    case M.Stacked{}:
      match br:
        case True{}:
          match it:
            case True{}:
              {==}
            case False{}:
              {==}
        case False{}:
          {==}
    case M.Plain{}:
      match br:
        case True{}:
          {==}
        case False{}:
          {==}

def Laws.undeclared_model_domain_is_image(p, k, it, br):
  match p:
    case M.Train{}:
      undeclared(k, br, it)
    case M.Val{}:
      undeclared(k, br, it)

def bridged(+k: M.Form, it: Bool, +m: M.MDom) -> {M.prepare(M.Tensor{k}, it, m, True{}) == Laws.spec_bridged(Laws.spec_reads_kspace(k, it)) : M.Prep}:
  match k:
    case M.Complex{}:
      {==}
    case M.Stacked{}:
      match it:
        case True{}:
          {==}
        case False{}:
          {==}
    case M.Plain{}:
      {==}

def Laws.bridge_defers_or_refuses(p, k, it, m):
  match p:
    case M.Train{}:
      bridged(k, it, m)
    case M.Val{}:
      bridged(k, it, m)

def unknown(+k: M.Form, it: Bool) -> {M.prepare(M.Tensor{k}, it, M.Other{}, False{}) == M.Refused{} : M.Prep}:
  match k:
    case M.Complex{}:
      {==}
    case M.Stacked{}:
      {==}
    case M.Plain{}:
      {==}

def Laws.unknown_model_domain_refuses(p, k, it):
  match p:
    case M.Train{}:
      unknown(k, it)
    case M.Val{}:
      unknown(k, it)

def Laws.mapping_input_is_picked(p, it, m, br):
  match p:
    case M.Train{}:
      {==}
    case M.Val{}:
      {==}
