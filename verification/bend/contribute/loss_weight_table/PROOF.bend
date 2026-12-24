import Base
import ./LAWS.bend as Laws
import ./model.bend as M

def elem_member(+x: U32, xs: +List<U32>) -> {M.elem(x, xs) == Laws.member(x, xs) : Bool}:
  match xs:
    case Nil{}:
      {==}
    case Con{+h, +t}:
      %elem_member(x, t) : {Bool.or(U32.is_eq(x, h), M.elem(x, t)) == Bool.or(U32.is_eq(x, h), _) : Bool}
      {==}

def agrees_all_eq(+v: U32, ds: +List<M.Decl>) -> {M.agrees(v, ds) == Laws.all_eq(v, ds) : Bool}:
  match ds:
    case Nil{}:
      {==}
    case Con{+h, +t}:
      match h:
        case M.Decl{+w, +o}:
          %agrees_all_eq(v, t) : {Bool.and(U32.is_eq(v, w), M.agrees(v, t)) == Bool.and(U32.is_eq(v, w), _) : Bool}
          {==}

def and_not_or(o: Bool, x: Bool) -> {Bool.and(o, Bool.not(x)) == Bool.not(Bool.or(Bool.not(o), x)) : Bool}:
  match o:
    case True{}:
      match x:
        case True{}:
          {==}
        case False{}:
          {==}
    case False{}:
      match x:
        case True{}:
          {==}
        case False{}:
          {==}

def all_on_any_off(ds: +List<M.Decl>) -> {M.all_on(ds) == Bool.not(Laws.any_off(ds)) : Bool}:
  match ds:
    case Nil{}:
      {==}
    case Con{+h, +t}:
      match h:
        case M.Decl{+w, +o}:
          %Equal.sym(Bool, M.all_on(t), Bool.not(Laws.any_off(t)), all_on_any_off(t)) : {Bool.and(o, _) == Bool.not(Bool.or(Bool.not(o), Laws.any_off(t))) : Bool}
          and_not_or(o, Laws.any_off(t))

# One declaration list, every computed fact lifted to a parameter.
def resolve_step(a: Bool, f: Bool, o: Bool, x: Bool, +v: U32) -> {M.pick(a, M.pick(f, M.Entry{0, False{}, False{}}, M.enabled_entry(Bool.and(o, Bool.not(x)), v)), M.Conflict{}) == Laws.choose(a, Laws.choose(Bool.or(f, Bool.or(Bool.not(o), x)), Laws.off(), M.Entry{v, True{}, Bool.not(U32.is_eq(v, 0))}), M.Conflict{}) : M.Spec}:
  match a:
    case True{}:
      match f:
        case True{}:
          match o:
            case True{}:
              match x:
                case True{}:
                  {==}
                case False{}:
                  {==}
            case False{}:
              match x:
                case True{}:
                  {==}
                case False{}:
                  {==}
        case False{}:
          match o:
            case True{}:
              match x:
                case True{}:
                  {==}
                case False{}:
                  {==}
            case False{}:
              match x:
                case True{}:
                  {==}
                case False{}:
                  {==}
    case False{}:
      match f:
        case True{}:
          match o:
            case True{}:
              match x:
                case True{}:
                  {==}
                case False{}:
                  {==}
            case False{}:
              match x:
                case True{}:
                  {==}
                case False{}:
                  {==}
        case False{}:
          match o:
            case True{}:
              match x:
                case True{}:
                  {==}
                case False{}:
                  {==}
            case False{}:
              match x:
                case True{}:
                  {==}
                case False{}:
                  {==}

def Laws.model_is_spec(ds, f):
  match ds:
    case Nil{}:
      match f:
        case True{}:
          {==}
        case False{}:
          {==}
    case Con{+h, +t}:
      match h:
        case M.Decl{+v, +o}:
          %Equal.sym(Bool, M.agrees(v, t), Laws.all_eq(v, t), agrees_all_eq(v, t)) : {M.pick(_, M.pick(f, M.Entry{0, False{}, False{}}, M.enabled_entry(Bool.and(o, M.all_on(t)), v)), M.Conflict{}) == Laws.spec_resolve(M.Decl{v, o} <> t, f) : M.Spec}
          %Equal.sym(Bool, M.all_on(t), Bool.not(Laws.any_off(t)), all_on_any_off(t)) : {M.pick(Laws.all_eq(v, t), M.pick(f, M.Entry{0, False{}, False{}}, M.enabled_entry(Bool.and(o, _), v)), M.Conflict{}) == Laws.spec_resolve(M.Decl{v, o} <> t, f) : M.Spec}
          resolve_step(Laws.all_eq(v, t), f, o, Laws.any_off(t), v)

def conflict_step(a: Bool, f: Bool, o: Bool, x: Bool, +v: U32) -> {Laws.is_conflict(M.pick(a, M.pick(f, M.Entry{0, False{}, False{}}, M.enabled_entry(Bool.and(o, x), v)), M.Conflict{})) == Bool.not(a) : Bool}:
  match a:
    case True{}:
      match f:
        case True{}:
          match o:
            case True{}:
              match x:
                case True{}:
                  {==}
                case False{}:
                  {==}
            case False{}:
              match x:
                case True{}:
                  {==}
                case False{}:
                  {==}
        case False{}:
          match o:
            case True{}:
              match x:
                case True{}:
                  {==}
                case False{}:
                  {==}
            case False{}:
              match x:
                case True{}:
                  {==}
                case False{}:
                  {==}
    case False{}:
      match f:
        case True{}:
          match o:
            case True{}:
              match x:
                case True{}:
                  {==}
                case False{}:
                  {==}
            case False{}:
              match x:
                case True{}:
                  {==}
                case False{}:
                  {==}
        case False{}:
          match o:
            case True{}:
              match x:
                case True{}:
                  {==}
                case False{}:
                  {==}
            case False{}:
              match x:
                case True{}:
                  {==}
                case False{}:
                  {==}

def Laws.disagreement_refuses(ds, f):
  match ds:
    case Nil{}:
      match f:
        case True{}:
          {==}
        case False{}:
          {==}
    case Con{+h, +t}:
      match h:
        case M.Decl{+v, +o}:
          %Equal.sym(Bool, M.agrees(v, t), Laws.all_eq(v, t), agrees_all_eq(v, t)) : {Laws.is_conflict(M.pick(_, M.pick(f, M.Entry{0, False{}, False{}}, M.enabled_entry(Bool.and(o, M.all_on(t)), v)), M.Conflict{})) == Bool.not(Laws.all_eq(v, t)) : Bool}
          conflict_step(Laws.all_eq(v, t), f, o, M.all_on(t), v)

def inert_step(a: Bool, f: Bool, o: Bool, x: Bool, +v: U32) -> {Bool.or(Bool.not(Bool.or(Bool.not(o), x)), Laws.inert(M.pick(a, M.pick(f, M.Entry{0, False{}, False{}}, M.enabled_entry(Bool.and(o, Bool.not(x)), v)), M.Conflict{}))) == True{} : Bool}:
  match a:
    case True{}:
      match f:
        case True{}:
          match o:
            case True{}:
              match x:
                case True{}:
                  {==}
                case False{}:
                  {==}
            case False{}:
              match x:
                case True{}:
                  {==}
                case False{}:
                  {==}
        case False{}:
          match o:
            case True{}:
              match x:
                case True{}:
                  {==}
                case False{}:
                  {==}
            case False{}:
              match x:
                case True{}:
                  {==}
                case False{}:
                  {==}
    case False{}:
      match f:
        case True{}:
          match o:
            case True{}:
              match x:
                case True{}:
                  {==}
                case False{}:
                  {==}
            case False{}:
              match x:
                case True{}:
                  {==}
                case False{}:
                  {==}
        case False{}:
          match o:
            case True{}:
              match x:
                case True{}:
                  {==}
                case False{}:
                  {==}
            case False{}:
              match x:
                case True{}:
                  {==}
                case False{}:
                  {==}

def Laws.disabled_entry_is_inert(ds, f):
  match ds:
    case Nil{}:
      match f:
        case True{}:
          {==}
        case False{}:
          {==}
    case Con{+h, +t}:
      match h:
        case M.Decl{+v, +o}:
          %Equal.sym(Bool, M.all_on(t), Bool.not(Laws.any_off(t)), all_on_any_off(t)) : {Bool.or(Bool.not(Bool.or(Bool.not(o), Laws.any_off(t))), Laws.inert(M.pick(M.agrees(v, t), M.pick(f, M.Entry{0, False{}, False{}}, M.enabled_entry(Bool.and(o, _), v)), M.Conflict{}))) == True{} : Bool}
          inert_step(M.agrees(v, t), f, o, Laws.any_off(t), v)

def flag_step(a: Bool, +e: M.Spec) -> {Laws.inert(M.pick(a, M.pick(True{}, M.Entry{0, False{}, False{}}, e), M.Conflict{})) == True{} : Bool}:
  match a:
    case True{}:
      {==}
    case False{}:
      {==}

def Laws.disabled_flag_is_inert(ds):
  match ds:
    case Nil{}:
      {==}
    case Con{+h, +t}:
      match h:
        case M.Decl{+v, +o}:
          flag_step(M.agrees(v, t), M.enabled_entry(Bool.and(o, M.all_on(t)), v))

def Laws.default_warmup_iff_absent(d, n):
  elem_member(n, d)

def Laws.written_warmup_replaces_default(l, d, n):
  elem_member(n, l)

def Laws.pre_dc_disjoint(no, kn, em, ro, m, a):
  match no:
    case True{}:
      match kn:
        case True{}:
          match em:
            case True{}:
              match ro:
                case True{}:
                  match m:
                    case True{}:
                      match a:
                        case True{}:
                          {==}
                        case False{}:
                          {==}
                    case False{}:
                      match a:
                        case True{}:
                          {==}
                        case False{}:
                          {==}
                case False{}:
                  match m:
                    case True{}:
                      match a:
                        case True{}:
                          {==}
                        case False{}:
                          {==}
                    case False{}:
                      match a:
                        case True{}:
                          {==}
                        case False{}:
                          {==}
            case False{}:
              match ro:
                case True{}:
                  match m:
                    case True{}:
                      match a:
                        case True{}:
                          {==}
                        case False{}:
                          {==}
                    case False{}:
                      match a:
                        case True{}:
                          {==}
                        case False{}:
                          {==}
                case False{}:
                  match m:
                    case True{}:
                      match a:
                        case True{}:
                          {==}
                        case False{}:
                          {==}
                    case False{}:
                      match a:
                        case True{}:
                          {==}
                        case False{}:
                          {==}
        case False{}:
          match em:
            case True{}:
              match ro:
                case True{}:
                  match m:
                    case True{}:
                      match a:
                        case True{}:
                          {==}
                        case False{}:
                          {==}
                    case False{}:
                      match a:
                        case True{}:
                          {==}
                        case False{}:
                          {==}
                case False{}:
                  match m:
                    case True{}:
                      match a:
                        case True{}:
                          {==}
                        case False{}:
                          {==}
                    case False{}:
                      match a:
                        case True{}:
                          {==}
                        case False{}:
                          {==}
            case False{}:
              match ro:
                case True{}:
                  match m:
                    case True{}:
                      match a:
                        case True{}:
                          {==}
                        case False{}:
                          {==}
                    case False{}:
                      match a:
                        case True{}:
                          {==}
                        case False{}:
                          {==}
                case False{}:
                  match m:
                    case True{}:
                      match a:
                        case True{}:
                          {==}
                        case False{}:
                          {==}
                    case False{}:
                      match a:
                        case True{}:
                          {==}
                        case False{}:
                          {==}
    case False{}:
      match kn:
        case True{}:
          match em:
            case True{}:
              match ro:
                case True{}:
                  match m:
                    case True{}:
                      match a:
                        case True{}:
                          {==}
                        case False{}:
                          {==}
                    case False{}:
                      match a:
                        case True{}:
                          {==}
                        case False{}:
                          {==}
                case False{}:
                  match m:
                    case True{}:
                      match a:
                        case True{}:
                          {==}
                        case False{}:
                          {==}
                    case False{}:
                      match a:
                        case True{}:
                          {==}
                        case False{}:
                          {==}
            case False{}:
              match ro:
                case True{}:
                  match m:
                    case True{}:
                      match a:
                        case True{}:
                          {==}
                        case False{}:
                          {==}
                    case False{}:
                      match a:
                        case True{}:
                          {==}
                        case False{}:
                          {==}
                case False{}:
                  match m:
                    case True{}:
                      match a:
                        case True{}:
                          {==}
                        case False{}:
                          {==}
                    case False{}:
                      match a:
                        case True{}:
                          {==}
                        case False{}:
                          {==}
        case False{}:
          match em:
            case True{}:
              match ro:
                case True{}:
                  match m:
                    case True{}:
                      match a:
                        case True{}:
                          {==}
                        case False{}:
                          {==}
                    case False{}:
                      match a:
                        case True{}:
                          {==}
                        case False{}:
                          {==}
                case False{}:
                  match m:
                    case True{}:
                      match a:
                        case True{}:
                          {==}
                        case False{}:
                          {==}
                    case False{}:
                      match a:
                        case True{}:
                          {==}
                        case False{}:
                          {==}
            case False{}:
              match ro:
                case True{}:
                  match m:
                    case True{}:
                      match a:
                        case True{}:
                          {==}
                        case False{}:
                          {==}
                    case False{}:
                      match a:
                        case True{}:
                          {==}
                        case False{}:
                          {==}
                case False{}:
                  match m:
                    case True{}:
                      match a:
                        case True{}:
                          {==}
                        case False{}:
                          {==}
                    case False{}:
                      match a:
                        case True{}:
                          {==}
                        case False{}:
                          {==}

def Laws.pre_dc_within_acquired(no, kn, em, ro, m):
  match no:
    case True{}:
      match kn:
        case True{}:
          match em:
            case True{}:
              match ro:
                case True{}:
                  match m:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
                case False{}:
                  match m:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
            case False{}:
              match ro:
                case True{}:
                  match m:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
                case False{}:
                  match m:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
        case False{}:
          match em:
            case True{}:
              match ro:
                case True{}:
                  match m:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
                case False{}:
                  match m:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
            case False{}:
              match ro:
                case True{}:
                  match m:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
                case False{}:
                  match m:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
    case False{}:
      match kn:
        case True{}:
          match em:
            case True{}:
              match ro:
                case True{}:
                  match m:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
                case False{}:
                  match m:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
            case False{}:
              match ro:
                case True{}:
                  match m:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
                case False{}:
                  match m:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
        case False{}:
          match em:
            case True{}:
              match ro:
                case True{}:
                  match m:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
                case False{}:
                  match m:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
            case False{}:
              match ro:
                case True{}:
                  match m:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
                case False{}:
                  match m:
                    case True{}:
                      {==}
                    case False{}:
                      {==}

def Laws.pre_dc_off_weighs_nothing(kn, em, m, a):
  match kn:
    case True{}:
      match em:
        case True{}:
          match m:
            case True{}:
              match a:
                case True{}:
                  {==}
                case False{}:
                  {==}
            case False{}:
              match a:
                case True{}:
                  {==}
                case False{}:
                  {==}
        case False{}:
          match m:
            case True{}:
              match a:
                case True{}:
                  {==}
                case False{}:
                  {==}
            case False{}:
              match a:
                case True{}:
                  {==}
                case False{}:
                  {==}
    case False{}:
      match em:
        case True{}:
          match m:
            case True{}:
              match a:
                case True{}:
                  {==}
                case False{}:
                  {==}
            case False{}:
              match a:
                case True{}:
                  {==}
                case False{}:
                  {==}
        case False{}:
          match m:
            case True{}:
              match a:
                case True{}:
                  {==}
                case False{}:
                  {==}
            case False{}:
              match a:
                case True{}:
                  {==}
                case False{}:
                  {==}

def Laws.pre_dc_t0_keeps_the_support(m):
  match m:
    case True{}:
      {==}
    case False{}:
      {==}
