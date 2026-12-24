import Base
import ./LAWS.bend as Laws
import ./model.bend as M

# Every law ranges over finitely many values. Each proof splits its binders in the
# order the law declares them, and only while the goal does not yet reduce: the first
# refusing row closes its branch.

def Laws.admitted_iff_spec(w, sanity, test, tpi, vo, fwd, seam, ens, fcr, rung, ks, axis, line, ms, ad, rec, cmp, comp):
  match w:
    case M.WZero{}:
      {==}
    case M.WOne{}:
      match sanity:
        case True{}:
          {==}
        case False{}:
          match test:
            case True{}:
              match tpi:
                case True{}:
                  match vo:
                    case True{}:
                      match fwd:
                        case M.Undeclared{}:
                          {==}
                        case M.Single{}:
                          match ks:
                            case True{}:
                              match axis:
                                case M.ANone{}:
                                  {==}
                                case M.AM1{}:
                                  match line:
                                    case M.LNone{}:
                                      {==}
                                    case M.LM1{}:
                                      match ms:
                                        case True{}:
                                          {==}
                                        case False{}:
                                          match ad:
                                            case True{}:
                                              {==}
                                            case False{}:
                                              match rec:
                                                case True{}:
                                                  {==}
                                                case False{}:
                                                  match cmp:
                                                    case True{}:
                                                      {==}
                                                    case False{}:
                                                      match comp:
                                                        case True{}:
                                                          {==}
                                                        case False{}:
                                                          {==}
                                    case M.LM2{}:
                                      {==}
                                case M.AM2{}:
                                  match line:
                                    case M.LNone{}:
                                      {==}
                                    case M.LM1{}:
                                      {==}
                                    case M.LM2{}:
                                      match ms:
                                        case True{}:
                                          {==}
                                        case False{}:
                                          match ad:
                                            case True{}:
                                              {==}
                                            case False{}:
                                              match rec:
                                                case True{}:
                                                  {==}
                                                case False{}:
                                                  match cmp:
                                                    case True{}:
                                                      {==}
                                                    case False{}:
                                                      match comp:
                                                        case True{}:
                                                          {==}
                                                        case False{}:
                                                          {==}
                                case M.AxisOther{}:
                                  {==}
                            case False{}:
                              {==}
                        case M.Sampler{}:
                          match seam:
                            case True{}:
                              match ens:
                                case True{}:
                                  {==}
                                case False{}:
                                  match fcr:
                                    case True{}:
                                      {==}
                                    case False{}:
                                      match rung:
                                        case True{}:
                                          match ks:
                                            case True{}:
                                              match axis:
                                                case M.ANone{}:
                                                  {==}
                                                case M.AM1{}:
                                                  match line:
                                                    case M.LNone{}:
                                                      {==}
                                                    case M.LM1{}:
                                                      match ms:
                                                        case True{}:
                                                          {==}
                                                        case False{}:
                                                          match ad:
                                                            case True{}:
                                                              {==}
                                                            case False{}:
                                                              match rec:
                                                                case True{}:
                                                                  {==}
                                                                case False{}:
                                                                  match cmp:
                                                                    case True{}:
                                                                      {==}
                                                                    case False{}:
                                                                      match comp:
                                                                        case True{}:
                                                                          {==}
                                                                        case False{}:
                                                                          {==}
                                                    case M.LM2{}:
                                                      {==}
                                                case M.AM2{}:
                                                  match line:
                                                    case M.LNone{}:
                                                      {==}
                                                    case M.LM1{}:
                                                      {==}
                                                    case M.LM2{}:
                                                      match ms:
                                                        case True{}:
                                                          {==}
                                                        case False{}:
                                                          match ad:
                                                            case True{}:
                                                              {==}
                                                            case False{}:
                                                              match rec:
                                                                case True{}:
                                                                  {==}
                                                                case False{}:
                                                                  match cmp:
                                                                    case True{}:
                                                                      {==}
                                                                    case False{}:
                                                                      match comp:
                                                                        case True{}:
                                                                          {==}
                                                                        case False{}:
                                                                          {==}
                                                case M.AxisOther{}:
                                                  {==}
                                            case False{}:
                                              {==}
                                        case False{}:
                                          {==}
                            case False{}:
                              {==}
                        case M.FwdOther{}:
                          {==}
                    case False{}:
                      {==}
                case False{}:
                  match fwd:
                    case M.Undeclared{}:
                      {==}
                    case M.Single{}:
                      match ks:
                        case True{}:
                          match axis:
                            case M.ANone{}:
                              {==}
                            case M.AM1{}:
                              match line:
                                case M.LNone{}:
                                  {==}
                                case M.LM1{}:
                                  match ms:
                                    case True{}:
                                      {==}
                                    case False{}:
                                      match ad:
                                        case True{}:
                                          {==}
                                        case False{}:
                                          match rec:
                                            case True{}:
                                              {==}
                                            case False{}:
                                              match cmp:
                                                case True{}:
                                                  {==}
                                                case False{}:
                                                  match comp:
                                                    case True{}:
                                                      {==}
                                                    case False{}:
                                                      {==}
                                case M.LM2{}:
                                  {==}
                            case M.AM2{}:
                              match line:
                                case M.LNone{}:
                                  {==}
                                case M.LM1{}:
                                  {==}
                                case M.LM2{}:
                                  match ms:
                                    case True{}:
                                      {==}
                                    case False{}:
                                      match ad:
                                        case True{}:
                                          {==}
                                        case False{}:
                                          match rec:
                                            case True{}:
                                              {==}
                                            case False{}:
                                              match cmp:
                                                case True{}:
                                                  {==}
                                                case False{}:
                                                  match comp:
                                                    case True{}:
                                                      {==}
                                                    case False{}:
                                                      {==}
                            case M.AxisOther{}:
                              {==}
                        case False{}:
                          {==}
                    case M.Sampler{}:
                      match seam:
                        case True{}:
                          match ens:
                            case True{}:
                              {==}
                            case False{}:
                              match fcr:
                                case True{}:
                                  {==}
                                case False{}:
                                  match rung:
                                    case True{}:
                                      match ks:
                                        case True{}:
                                          match axis:
                                            case M.ANone{}:
                                              {==}
                                            case M.AM1{}:
                                              match line:
                                                case M.LNone{}:
                                                  {==}
                                                case M.LM1{}:
                                                  match ms:
                                                    case True{}:
                                                      {==}
                                                    case False{}:
                                                      match ad:
                                                        case True{}:
                                                          {==}
                                                        case False{}:
                                                          match rec:
                                                            case True{}:
                                                              {==}
                                                            case False{}:
                                                              match cmp:
                                                                case True{}:
                                                                  {==}
                                                                case False{}:
                                                                  match comp:
                                                                    case True{}:
                                                                      {==}
                                                                    case False{}:
                                                                      {==}
                                                case M.LM2{}:
                                                  {==}
                                            case M.AM2{}:
                                              match line:
                                                case M.LNone{}:
                                                  {==}
                                                case M.LM1{}:
                                                  {==}
                                                case M.LM2{}:
                                                  match ms:
                                                    case True{}:
                                                      {==}
                                                    case False{}:
                                                      match ad:
                                                        case True{}:
                                                          {==}
                                                        case False{}:
                                                          match rec:
                                                            case True{}:
                                                              {==}
                                                            case False{}:
                                                              match cmp:
                                                                case True{}:
                                                                  {==}
                                                                case False{}:
                                                                  match comp:
                                                                    case True{}:
                                                                      {==}
                                                                    case False{}:
                                                                      {==}
                                            case M.AxisOther{}:
                                              {==}
                                        case False{}:
                                          {==}
                                    case False{}:
                                      {==}
                        case False{}:
                          {==}
                    case M.FwdOther{}:
                      {==}
            case False{}:
              {==}
    case M.WMany{}:
      match sanity:
        case True{}:
          {==}
        case False{}:
          match test:
            case True{}:
              match tpi:
                case True{}:
                  match vo:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
                case False{}:
                  {==}
            case False{}:
              {==}

def Laws.reason_clear_iff_admissible(w, sanity, test, tpi, vo, fwd, seam, ens, fcr, rung, ks, axis, line, ms, ad, rec, cmp, comp):
  match w:
    case M.WZero{}:
      {==}
    case M.WOne{}:
      match sanity:
        case True{}:
          {==}
        case False{}:
          match test:
            case True{}:
              match tpi:
                case True{}:
                  match vo:
                    case True{}:
                      match fwd:
                        case M.Undeclared{}:
                          {==}
                        case M.Single{}:
                          match ks:
                            case True{}:
                              match axis:
                                case M.ANone{}:
                                  {==}
                                case M.AM1{}:
                                  match line:
                                    case M.LNone{}:
                                      {==}
                                    case M.LM1{}:
                                      match ms:
                                        case True{}:
                                          {==}
                                        case False{}:
                                          match ad:
                                            case True{}:
                                              {==}
                                            case False{}:
                                              match rec:
                                                case True{}:
                                                  {==}
                                                case False{}:
                                                  match cmp:
                                                    case True{}:
                                                      {==}
                                                    case False{}:
                                                      match comp:
                                                        case True{}:
                                                          {==}
                                                        case False{}:
                                                          {==}
                                    case M.LM2{}:
                                      {==}
                                case M.AM2{}:
                                  match line:
                                    case M.LNone{}:
                                      {==}
                                    case M.LM1{}:
                                      {==}
                                    case M.LM2{}:
                                      match ms:
                                        case True{}:
                                          {==}
                                        case False{}:
                                          match ad:
                                            case True{}:
                                              {==}
                                            case False{}:
                                              match rec:
                                                case True{}:
                                                  {==}
                                                case False{}:
                                                  match cmp:
                                                    case True{}:
                                                      {==}
                                                    case False{}:
                                                      match comp:
                                                        case True{}:
                                                          {==}
                                                        case False{}:
                                                          {==}
                                case M.AxisOther{}:
                                  {==}
                            case False{}:
                              {==}
                        case M.Sampler{}:
                          match seam:
                            case True{}:
                              match ens:
                                case True{}:
                                  {==}
                                case False{}:
                                  match fcr:
                                    case True{}:
                                      {==}
                                    case False{}:
                                      match rung:
                                        case True{}:
                                          match ks:
                                            case True{}:
                                              match axis:
                                                case M.ANone{}:
                                                  {==}
                                                case M.AM1{}:
                                                  match line:
                                                    case M.LNone{}:
                                                      {==}
                                                    case M.LM1{}:
                                                      match ms:
                                                        case True{}:
                                                          {==}
                                                        case False{}:
                                                          match ad:
                                                            case True{}:
                                                              {==}
                                                            case False{}:
                                                              match rec:
                                                                case True{}:
                                                                  {==}
                                                                case False{}:
                                                                  match cmp:
                                                                    case True{}:
                                                                      {==}
                                                                    case False{}:
                                                                      match comp:
                                                                        case True{}:
                                                                          {==}
                                                                        case False{}:
                                                                          {==}
                                                    case M.LM2{}:
                                                      {==}
                                                case M.AM2{}:
                                                  match line:
                                                    case M.LNone{}:
                                                      {==}
                                                    case M.LM1{}:
                                                      {==}
                                                    case M.LM2{}:
                                                      match ms:
                                                        case True{}:
                                                          {==}
                                                        case False{}:
                                                          match ad:
                                                            case True{}:
                                                              {==}
                                                            case False{}:
                                                              match rec:
                                                                case True{}:
                                                                  {==}
                                                                case False{}:
                                                                  match cmp:
                                                                    case True{}:
                                                                      {==}
                                                                    case False{}:
                                                                      match comp:
                                                                        case True{}:
                                                                          {==}
                                                                        case False{}:
                                                                          {==}
                                                case M.AxisOther{}:
                                                  {==}
                                            case False{}:
                                              {==}
                                        case False{}:
                                          {==}
                            case False{}:
                              {==}
                        case M.FwdOther{}:
                          {==}
                    case False{}:
                      {==}
                case False{}:
                  match fwd:
                    case M.Undeclared{}:
                      {==}
                    case M.Single{}:
                      match ks:
                        case True{}:
                          match axis:
                            case M.ANone{}:
                              {==}
                            case M.AM1{}:
                              match line:
                                case M.LNone{}:
                                  {==}
                                case M.LM1{}:
                                  match ms:
                                    case True{}:
                                      {==}
                                    case False{}:
                                      match ad:
                                        case True{}:
                                          {==}
                                        case False{}:
                                          match rec:
                                            case True{}:
                                              {==}
                                            case False{}:
                                              match cmp:
                                                case True{}:
                                                  {==}
                                                case False{}:
                                                  match comp:
                                                    case True{}:
                                                      {==}
                                                    case False{}:
                                                      {==}
                                case M.LM2{}:
                                  {==}
                            case M.AM2{}:
                              match line:
                                case M.LNone{}:
                                  {==}
                                case M.LM1{}:
                                  {==}
                                case M.LM2{}:
                                  match ms:
                                    case True{}:
                                      {==}
                                    case False{}:
                                      match ad:
                                        case True{}:
                                          {==}
                                        case False{}:
                                          match rec:
                                            case True{}:
                                              {==}
                                            case False{}:
                                              match cmp:
                                                case True{}:
                                                  {==}
                                                case False{}:
                                                  match comp:
                                                    case True{}:
                                                      {==}
                                                    case False{}:
                                                      {==}
                            case M.AxisOther{}:
                              {==}
                        case False{}:
                          {==}
                    case M.Sampler{}:
                      match seam:
                        case True{}:
                          match ens:
                            case True{}:
                              {==}
                            case False{}:
                              match fcr:
                                case True{}:
                                  {==}
                                case False{}:
                                  match rung:
                                    case True{}:
                                      match ks:
                                        case True{}:
                                          match axis:
                                            case M.ANone{}:
                                              {==}
                                            case M.AM1{}:
                                              match line:
                                                case M.LNone{}:
                                                  {==}
                                                case M.LM1{}:
                                                  match ms:
                                                    case True{}:
                                                      {==}
                                                    case False{}:
                                                      match ad:
                                                        case True{}:
                                                          {==}
                                                        case False{}:
                                                          match rec:
                                                            case True{}:
                                                              {==}
                                                            case False{}:
                                                              match cmp:
                                                                case True{}:
                                                                  {==}
                                                                case False{}:
                                                                  match comp:
                                                                    case True{}:
                                                                      {==}
                                                                    case False{}:
                                                                      {==}
                                                case M.LM2{}:
                                                  {==}
                                            case M.AM2{}:
                                              match line:
                                                case M.LNone{}:
                                                  {==}
                                                case M.LM1{}:
                                                  {==}
                                                case M.LM2{}:
                                                  match ms:
                                                    case True{}:
                                                      {==}
                                                    case False{}:
                                                      match ad:
                                                        case True{}:
                                                          {==}
                                                        case False{}:
                                                          match rec:
                                                            case True{}:
                                                              {==}
                                                            case False{}:
                                                              match cmp:
                                                                case True{}:
                                                                  {==}
                                                                case False{}:
                                                                  match comp:
                                                                    case True{}:
                                                                      {==}
                                                                    case False{}:
                                                                      {==}
                                            case M.AxisOther{}:
                                              {==}
                                        case False{}:
                                          {==}
                                    case False{}:
                                      {==}
                        case False{}:
                          {==}
                    case M.FwdOther{}:
                      {==}
            case False{}:
              {==}
    case M.WMany{}:
      match sanity:
        case True{}:
          {==}
        case False{}:
          match test:
            case True{}:
              match tpi:
                case True{}:
                  match vo:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
                case False{}:
                  {==}
            case False{}:
              {==}

def Laws.reason_is_first_match(w, sanity, test, tpi, vo, fwd, seam, ens, fcr, rung, ks, axis, line, ms, ad, rec, cmp, comp):
  match w:
    case M.WZero{}:
      {==}
    case M.WOne{}:
      match sanity:
        case True{}:
          {==}
        case False{}:
          match test:
            case True{}:
              match tpi:
                case True{}:
                  match vo:
                    case True{}:
                      match fwd:
                        case M.Undeclared{}:
                          {==}
                        case M.Single{}:
                          match ks:
                            case True{}:
                              match axis:
                                case M.ANone{}:
                                  {==}
                                case M.AM1{}:
                                  match line:
                                    case M.LNone{}:
                                      {==}
                                    case M.LM1{}:
                                      match ms:
                                        case True{}:
                                          {==}
                                        case False{}:
                                          match ad:
                                            case True{}:
                                              {==}
                                            case False{}:
                                              match rec:
                                                case True{}:
                                                  {==}
                                                case False{}:
                                                  match cmp:
                                                    case True{}:
                                                      {==}
                                                    case False{}:
                                                      match comp:
                                                        case True{}:
                                                          {==}
                                                        case False{}:
                                                          {==}
                                    case M.LM2{}:
                                      {==}
                                case M.AM2{}:
                                  match line:
                                    case M.LNone{}:
                                      {==}
                                    case M.LM1{}:
                                      {==}
                                    case M.LM2{}:
                                      match ms:
                                        case True{}:
                                          {==}
                                        case False{}:
                                          match ad:
                                            case True{}:
                                              {==}
                                            case False{}:
                                              match rec:
                                                case True{}:
                                                  {==}
                                                case False{}:
                                                  match cmp:
                                                    case True{}:
                                                      {==}
                                                    case False{}:
                                                      match comp:
                                                        case True{}:
                                                          {==}
                                                        case False{}:
                                                          {==}
                                case M.AxisOther{}:
                                  {==}
                            case False{}:
                              {==}
                        case M.Sampler{}:
                          match seam:
                            case True{}:
                              match ens:
                                case True{}:
                                  {==}
                                case False{}:
                                  match fcr:
                                    case True{}:
                                      {==}
                                    case False{}:
                                      match rung:
                                        case True{}:
                                          match ks:
                                            case True{}:
                                              match axis:
                                                case M.ANone{}:
                                                  {==}
                                                case M.AM1{}:
                                                  match line:
                                                    case M.LNone{}:
                                                      {==}
                                                    case M.LM1{}:
                                                      match ms:
                                                        case True{}:
                                                          {==}
                                                        case False{}:
                                                          match ad:
                                                            case True{}:
                                                              {==}
                                                            case False{}:
                                                              match rec:
                                                                case True{}:
                                                                  {==}
                                                                case False{}:
                                                                  match cmp:
                                                                    case True{}:
                                                                      {==}
                                                                    case False{}:
                                                                      match comp:
                                                                        case True{}:
                                                                          {==}
                                                                        case False{}:
                                                                          {==}
                                                    case M.LM2{}:
                                                      {==}
                                                case M.AM2{}:
                                                  match line:
                                                    case M.LNone{}:
                                                      {==}
                                                    case M.LM1{}:
                                                      {==}
                                                    case M.LM2{}:
                                                      match ms:
                                                        case True{}:
                                                          {==}
                                                        case False{}:
                                                          match ad:
                                                            case True{}:
                                                              {==}
                                                            case False{}:
                                                              match rec:
                                                                case True{}:
                                                                  {==}
                                                                case False{}:
                                                                  match cmp:
                                                                    case True{}:
                                                                      {==}
                                                                    case False{}:
                                                                      match comp:
                                                                        case True{}:
                                                                          {==}
                                                                        case False{}:
                                                                          {==}
                                                case M.AxisOther{}:
                                                  {==}
                                            case False{}:
                                              {==}
                                        case False{}:
                                          {==}
                            case False{}:
                              {==}
                        case M.FwdOther{}:
                          {==}
                    case False{}:
                      {==}
                case False{}:
                  match fwd:
                    case M.Undeclared{}:
                      {==}
                    case M.Single{}:
                      match ks:
                        case True{}:
                          match axis:
                            case M.ANone{}:
                              {==}
                            case M.AM1{}:
                              match line:
                                case M.LNone{}:
                                  {==}
                                case M.LM1{}:
                                  match ms:
                                    case True{}:
                                      {==}
                                    case False{}:
                                      match ad:
                                        case True{}:
                                          {==}
                                        case False{}:
                                          match rec:
                                            case True{}:
                                              {==}
                                            case False{}:
                                              match cmp:
                                                case True{}:
                                                  {==}
                                                case False{}:
                                                  match comp:
                                                    case True{}:
                                                      {==}
                                                    case False{}:
                                                      {==}
                                case M.LM2{}:
                                  {==}
                            case M.AM2{}:
                              match line:
                                case M.LNone{}:
                                  {==}
                                case M.LM1{}:
                                  {==}
                                case M.LM2{}:
                                  match ms:
                                    case True{}:
                                      {==}
                                    case False{}:
                                      match ad:
                                        case True{}:
                                          {==}
                                        case False{}:
                                          match rec:
                                            case True{}:
                                              {==}
                                            case False{}:
                                              match cmp:
                                                case True{}:
                                                  {==}
                                                case False{}:
                                                  match comp:
                                                    case True{}:
                                                      {==}
                                                    case False{}:
                                                      {==}
                            case M.AxisOther{}:
                              {==}
                        case False{}:
                          {==}
                    case M.Sampler{}:
                      match seam:
                        case True{}:
                          match ens:
                            case True{}:
                              {==}
                            case False{}:
                              match fcr:
                                case True{}:
                                  {==}
                                case False{}:
                                  match rung:
                                    case True{}:
                                      match ks:
                                        case True{}:
                                          match axis:
                                            case M.ANone{}:
                                              {==}
                                            case M.AM1{}:
                                              match line:
                                                case M.LNone{}:
                                                  {==}
                                                case M.LM1{}:
                                                  match ms:
                                                    case True{}:
                                                      {==}
                                                    case False{}:
                                                      match ad:
                                                        case True{}:
                                                          {==}
                                                        case False{}:
                                                          match rec:
                                                            case True{}:
                                                              {==}
                                                            case False{}:
                                                              match cmp:
                                                                case True{}:
                                                                  {==}
                                                                case False{}:
                                                                  match comp:
                                                                    case True{}:
                                                                      {==}
                                                                    case False{}:
                                                                      {==}
                                                case M.LM2{}:
                                                  {==}
                                            case M.AM2{}:
                                              match line:
                                                case M.LNone{}:
                                                  {==}
                                                case M.LM1{}:
                                                  {==}
                                                case M.LM2{}:
                                                  match ms:
                                                    case True{}:
                                                      {==}
                                                    case False{}:
                                                      match ad:
                                                        case True{}:
                                                          {==}
                                                        case False{}:
                                                          match rec:
                                                            case True{}:
                                                              {==}
                                                            case False{}:
                                                              match cmp:
                                                                case True{}:
                                                                  {==}
                                                                case False{}:
                                                                  match comp:
                                                                    case True{}:
                                                                      {==}
                                                                    case False{}:
                                                                      {==}
                                            case M.AxisOther{}:
                                              {==}
                                        case False{}:
                                          {==}
                                    case False{}:
                                      {==}
                        case False{}:
                          {==}
                    case M.FwdOther{}:
                      {==}
            case False{}:
              {==}
    case M.WMany{}:
      match sanity:
        case True{}:
          {==}
        case False{}:
          match test:
            case True{}:
              match tpi:
                case True{}:
                  match vo:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
                case False{}:
                  {==}
            case False{}:
              {==}

def Laws.multi_rank_never_admitted(sanity, test, tpi, vo, fwd, seam, ens, fcr, rung, ks, axis, line, ms, ad, rec, cmp, comp):
  match sanity:
    case True{}:
      {==}
    case False{}:
      match test:
        case True{}:
          match tpi:
            case True{}:
              match vo:
                case True{}:
                  {==}
                case False{}:
                  {==}
            case False{}:
              {==}
        case False{}:
          {==}

def Laws.no_test_set_refuses(w, sanity, tpi, vo, fwd, seam, ens, fcr, rung, ks, axis, line, ms, ad, rec, cmp, comp):
  match w:
    case M.WZero{}:
      {==}
    case M.WOne{}:
      match sanity:
        case True{}:
          {==}
        case False{}:
          {==}
    case M.WMany{}:
      match sanity:
        case True{}:
          {==}
        case False{}:
          {==}

def Laws.sanity_check_refuses(w, test, tpi, vo, fwd, seam, ens, fcr, rung, ks, axis, line, ms, ad, rec, cmp, comp):
  match w:
    case M.WZero{}:
      {==}
    case M.WOne{}:
      {==}
    case M.WMany{}:
      {==}

def Laws.deferred_test_pass_refuses(w, sanity, test, fwd, seam, ens, fcr, rung, ks, axis, line, ms, ad, rec, cmp, comp):
  match w:
    case M.WZero{}:
      {==}
    case M.WOne{}:
      match sanity:
        case True{}:
          {==}
        case False{}:
          match test:
            case True{}:
              {==}
            case False{}:
              {==}
    case M.WMany{}:
      match sanity:
        case True{}:
          {==}
        case False{}:
          match test:
            case True{}:
              {==}
            case False{}:
              {==}

def Laws.undeclared_forward_refuses(w, sanity, test, tpi, vo, seam, ens, fcr, rung, ks, axis, line, ms, ad, rec, cmp, comp):
  match w:
    case M.WZero{}:
      {==}
    case M.WOne{}:
      match sanity:
        case True{}:
          {==}
        case False{}:
          match test:
            case True{}:
              match tpi:
                case True{}:
                  match vo:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
                case False{}:
                  {==}
            case False{}:
              {==}
    case M.WMany{}:
      match sanity:
        case True{}:
          {==}
        case False{}:
          match test:
            case True{}:
              match tpi:
                case True{}:
                  match vo:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
                case False{}:
                  {==}
            case False{}:
              {==}

def Laws.unknown_forward_refuses(w, sanity, test, tpi, vo, seam, ens, fcr, rung, ks, axis, line, ms, ad, rec, cmp, comp):
  match w:
    case M.WZero{}:
      {==}
    case M.WOne{}:
      match sanity:
        case True{}:
          {==}
        case False{}:
          match test:
            case True{}:
              match tpi:
                case True{}:
                  match vo:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
                case False{}:
                  {==}
            case False{}:
              {==}
    case M.WMany{}:
      match sanity:
        case True{}:
          {==}
        case False{}:
          match test:
            case True{}:
              match tpi:
                case True{}:
                  match vo:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
                case False{}:
                  {==}
            case False{}:
              {==}

def Laws.sampler_without_seam_refuses(w, sanity, test, tpi, vo, ens, fcr, rung, ks, axis, line, ms, ad, rec, cmp, comp):
  match w:
    case M.WZero{}:
      {==}
    case M.WOne{}:
      match sanity:
        case True{}:
          {==}
        case False{}:
          match test:
            case True{}:
              match tpi:
                case True{}:
                  match vo:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
                case False{}:
                  {==}
            case False{}:
              {==}
    case M.WMany{}:
      match sanity:
        case True{}:
          {==}
        case False{}:
          match test:
            case True{}:
              match tpi:
                case True{}:
                  match vo:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
                case False{}:
                  {==}
            case False{}:
              {==}

def Laws.sampler_ensemble_refuses(w, sanity, test, tpi, vo, seam, fcr, rung, ks, axis, line, ms, ad, rec, cmp, comp):
  match w:
    case M.WZero{}:
      {==}
    case M.WOne{}:
      match sanity:
        case True{}:
          {==}
        case False{}:
          match test:
            case True{}:
              match tpi:
                case True{}:
                  match vo:
                    case True{}:
                      match seam:
                        case True{}:
                          {==}
                        case False{}:
                          {==}
                    case False{}:
                      {==}
                case False{}:
                  match seam:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
            case False{}:
              {==}
    case M.WMany{}:
      match sanity:
        case True{}:
          {==}
        case False{}:
          match test:
            case True{}:
              match tpi:
                case True{}:
                  match vo:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
                case False{}:
                  {==}
            case False{}:
              {==}

def Laws.sampler_full_coil_reference_refuses(w, sanity, test, tpi, vo, seam, ens, rung, ks, axis, line, ms, ad, rec, cmp, comp):
  match w:
    case M.WZero{}:
      {==}
    case M.WOne{}:
      match sanity:
        case True{}:
          {==}
        case False{}:
          match test:
            case True{}:
              match tpi:
                case True{}:
                  match vo:
                    case True{}:
                      match seam:
                        case True{}:
                          match ens:
                            case True{}:
                              {==}
                            case False{}:
                              {==}
                        case False{}:
                          {==}
                    case False{}:
                      {==}
                case False{}:
                  match seam:
                    case True{}:
                      match ens:
                        case True{}:
                          {==}
                        case False{}:
                          {==}
                    case False{}:
                      {==}
            case False{}:
              {==}
    case M.WMany{}:
      match sanity:
        case True{}:
          {==}
        case False{}:
          match test:
            case True{}:
              match tpi:
                case True{}:
                  match vo:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
                case False{}:
                  {==}
            case False{}:
              {==}

def Laws.sampler_rung_off_ladder_refuses(w, sanity, test, tpi, vo, seam, ens, fcr, ks, axis, line, ms, ad, rec, cmp, comp):
  match w:
    case M.WZero{}:
      {==}
    case M.WOne{}:
      match sanity:
        case True{}:
          {==}
        case False{}:
          match test:
            case True{}:
              match tpi:
                case True{}:
                  match vo:
                    case True{}:
                      match seam:
                        case True{}:
                          match ens:
                            case True{}:
                              {==}
                            case False{}:
                              match fcr:
                                case True{}:
                                  {==}
                                case False{}:
                                  {==}
                        case False{}:
                          {==}
                    case False{}:
                      {==}
                case False{}:
                  match seam:
                    case True{}:
                      match ens:
                        case True{}:
                          {==}
                        case False{}:
                          match fcr:
                            case True{}:
                              {==}
                            case False{}:
                              {==}
                    case False{}:
                      {==}
            case False{}:
              {==}
    case M.WMany{}:
      match sanity:
        case True{}:
          {==}
        case False{}:
          match test:
            case True{}:
              match tpi:
                case True{}:
                  match vo:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
                case False{}:
                  {==}
            case False{}:
              {==}

def Laws.sampler_rows_read_only_under_sampler(w, sanity, test, tpi, vo, fwd, seam, ens, fcr, rung, ks, axis, line, ms, ad, rec, cmp, comp):
  match w:
    case M.WZero{}:
      {==}
    case M.WOne{}:
      match sanity:
        case True{}:
          {==}
        case False{}:
          match test:
            case True{}:
              match tpi:
                case True{}:
                  match vo:
                    case True{}:
                      match fwd:
                        case M.Undeclared{}:
                          {==}
                        case M.Single{}:
                          match ks:
                            case True{}:
                              match axis:
                                case M.ANone{}:
                                  {==}
                                case M.AM1{}:
                                  match line:
                                    case M.LNone{}:
                                      {==}
                                    case M.LM1{}:
                                      match ms:
                                        case True{}:
                                          {==}
                                        case False{}:
                                          match ad:
                                            case True{}:
                                              {==}
                                            case False{}:
                                              match rec:
                                                case True{}:
                                                  {==}
                                                case False{}:
                                                  match cmp:
                                                    case True{}:
                                                      {==}
                                                    case False{}:
                                                      match comp:
                                                        case True{}:
                                                          {==}
                                                        case False{}:
                                                          {==}
                                    case M.LM2{}:
                                      {==}
                                case M.AM2{}:
                                  match line:
                                    case M.LNone{}:
                                      {==}
                                    case M.LM1{}:
                                      {==}
                                    case M.LM2{}:
                                      match ms:
                                        case True{}:
                                          {==}
                                        case False{}:
                                          match ad:
                                            case True{}:
                                              {==}
                                            case False{}:
                                              match rec:
                                                case True{}:
                                                  {==}
                                                case False{}:
                                                  match cmp:
                                                    case True{}:
                                                      {==}
                                                    case False{}:
                                                      match comp:
                                                        case True{}:
                                                          {==}
                                                        case False{}:
                                                          {==}
                                case M.AxisOther{}:
                                  {==}
                            case False{}:
                              {==}
                        case M.Sampler{}:
                          match seam:
                            case True{}:
                              match ens:
                                case True{}:
                                  {==}
                                case False{}:
                                  match fcr:
                                    case True{}:
                                      {==}
                                    case False{}:
                                      match rung:
                                        case True{}:
                                          match ks:
                                            case True{}:
                                              match axis:
                                                case M.ANone{}:
                                                  {==}
                                                case M.AM1{}:
                                                  match line:
                                                    case M.LNone{}:
                                                      {==}
                                                    case M.LM1{}:
                                                      match ms:
                                                        case True{}:
                                                          {==}
                                                        case False{}:
                                                          match ad:
                                                            case True{}:
                                                              {==}
                                                            case False{}:
                                                              match rec:
                                                                case True{}:
                                                                  {==}
                                                                case False{}:
                                                                  match cmp:
                                                                    case True{}:
                                                                      {==}
                                                                    case False{}:
                                                                      match comp:
                                                                        case True{}:
                                                                          {==}
                                                                        case False{}:
                                                                          {==}
                                                    case M.LM2{}:
                                                      {==}
                                                case M.AM2{}:
                                                  match line:
                                                    case M.LNone{}:
                                                      {==}
                                                    case M.LM1{}:
                                                      {==}
                                                    case M.LM2{}:
                                                      match ms:
                                                        case True{}:
                                                          {==}
                                                        case False{}:
                                                          match ad:
                                                            case True{}:
                                                              {==}
                                                            case False{}:
                                                              match rec:
                                                                case True{}:
                                                                  {==}
                                                                case False{}:
                                                                  match cmp:
                                                                    case True{}:
                                                                      {==}
                                                                    case False{}:
                                                                      match comp:
                                                                        case True{}:
                                                                          {==}
                                                                        case False{}:
                                                                          {==}
                                                case M.AxisOther{}:
                                                  {==}
                                            case False{}:
                                              {==}
                                        case False{}:
                                          {==}
                            case False{}:
                              {==}
                        case M.FwdOther{}:
                          {==}
                    case False{}:
                      {==}
                case False{}:
                  match fwd:
                    case M.Undeclared{}:
                      {==}
                    case M.Single{}:
                      match ks:
                        case True{}:
                          match axis:
                            case M.ANone{}:
                              {==}
                            case M.AM1{}:
                              match line:
                                case M.LNone{}:
                                  {==}
                                case M.LM1{}:
                                  match ms:
                                    case True{}:
                                      {==}
                                    case False{}:
                                      match ad:
                                        case True{}:
                                          {==}
                                        case False{}:
                                          match rec:
                                            case True{}:
                                              {==}
                                            case False{}:
                                              match cmp:
                                                case True{}:
                                                  {==}
                                                case False{}:
                                                  match comp:
                                                    case True{}:
                                                      {==}
                                                    case False{}:
                                                      {==}
                                case M.LM2{}:
                                  {==}
                            case M.AM2{}:
                              match line:
                                case M.LNone{}:
                                  {==}
                                case M.LM1{}:
                                  {==}
                                case M.LM2{}:
                                  match ms:
                                    case True{}:
                                      {==}
                                    case False{}:
                                      match ad:
                                        case True{}:
                                          {==}
                                        case False{}:
                                          match rec:
                                            case True{}:
                                              {==}
                                            case False{}:
                                              match cmp:
                                                case True{}:
                                                  {==}
                                                case False{}:
                                                  match comp:
                                                    case True{}:
                                                      {==}
                                                    case False{}:
                                                      {==}
                            case M.AxisOther{}:
                              {==}
                        case False{}:
                          {==}
                    case M.Sampler{}:
                      match seam:
                        case True{}:
                          match ens:
                            case True{}:
                              {==}
                            case False{}:
                              match fcr:
                                case True{}:
                                  {==}
                                case False{}:
                                  match rung:
                                    case True{}:
                                      match ks:
                                        case True{}:
                                          match axis:
                                            case M.ANone{}:
                                              {==}
                                            case M.AM1{}:
                                              match line:
                                                case M.LNone{}:
                                                  {==}
                                                case M.LM1{}:
                                                  match ms:
                                                    case True{}:
                                                      {==}
                                                    case False{}:
                                                      match ad:
                                                        case True{}:
                                                          {==}
                                                        case False{}:
                                                          match rec:
                                                            case True{}:
                                                              {==}
                                                            case False{}:
                                                              match cmp:
                                                                case True{}:
                                                                  {==}
                                                                case False{}:
                                                                  match comp:
                                                                    case True{}:
                                                                      {==}
                                                                    case False{}:
                                                                      {==}
                                                case M.LM2{}:
                                                  {==}
                                            case M.AM2{}:
                                              match line:
                                                case M.LNone{}:
                                                  {==}
                                                case M.LM1{}:
                                                  {==}
                                                case M.LM2{}:
                                                  match ms:
                                                    case True{}:
                                                      {==}
                                                    case False{}:
                                                      match ad:
                                                        case True{}:
                                                          {==}
                                                        case False{}:
                                                          match rec:
                                                            case True{}:
                                                              {==}
                                                            case False{}:
                                                              match cmp:
                                                                case True{}:
                                                                  {==}
                                                                case False{}:
                                                                  match comp:
                                                                    case True{}:
                                                                      {==}
                                                                    case False{}:
                                                                      {==}
                                            case M.AxisOther{}:
                                              {==}
                                        case False{}:
                                          {==}
                                    case False{}:
                                      {==}
                        case False{}:
                          {==}
                    case M.FwdOther{}:
                      {==}
            case False{}:
              {==}
    case M.WMany{}:
      match sanity:
        case True{}:
          {==}
        case False{}:
          match test:
            case True{}:
              match tpi:
                case True{}:
                  match vo:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
                case False{}:
                  {==}
            case False{}:
              {==}

def Laws.loader_must_serve_kspace(w, sanity, test, tpi, vo, fwd, seam, ens, fcr, rung, axis, line, ms, ad, rec, cmp, comp):
  match w:
    case M.WZero{}:
      {==}
    case M.WOne{}:
      match sanity:
        case True{}:
          {==}
        case False{}:
          match test:
            case True{}:
              match tpi:
                case True{}:
                  match vo:
                    case True{}:
                      match fwd:
                        case M.Undeclared{}:
                          {==}
                        case M.Single{}:
                          {==}
                        case M.Sampler{}:
                          match seam:
                            case True{}:
                              match ens:
                                case True{}:
                                  {==}
                                case False{}:
                                  match fcr:
                                    case True{}:
                                      {==}
                                    case False{}:
                                      match rung:
                                        case True{}:
                                          {==}
                                        case False{}:
                                          {==}
                            case False{}:
                              {==}
                        case M.FwdOther{}:
                          {==}
                    case False{}:
                      {==}
                case False{}:
                  match fwd:
                    case M.Undeclared{}:
                      {==}
                    case M.Single{}:
                      {==}
                    case M.Sampler{}:
                      match seam:
                        case True{}:
                          match ens:
                            case True{}:
                              {==}
                            case False{}:
                              match fcr:
                                case True{}:
                                  {==}
                                case False{}:
                                  match rung:
                                    case True{}:
                                      {==}
                                    case False{}:
                                      {==}
                        case False{}:
                          {==}
                    case M.FwdOther{}:
                      {==}
            case False{}:
              {==}
    case M.WMany{}:
      match sanity:
        case True{}:
          {==}
        case False{}:
          match test:
            case True{}:
              match tpi:
                case True{}:
                  match vo:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
                case False{}:
                  {==}
            case False{}:
              {==}

def Laws.admitted_axis_agrees_with_mask(w, sanity, test, tpi, vo, fwd, seam, ens, fcr, rung, ks, axis, line, ms, ad, rec, cmp, comp):
  match w:
    case M.WZero{}:
      {==}
    case M.WOne{}:
      match sanity:
        case True{}:
          {==}
        case False{}:
          match test:
            case True{}:
              match tpi:
                case True{}:
                  match vo:
                    case True{}:
                      match fwd:
                        case M.Undeclared{}:
                          {==}
                        case M.Single{}:
                          match ks:
                            case True{}:
                              match axis:
                                case M.ANone{}:
                                  {==}
                                case M.AM1{}:
                                  match line:
                                    case M.LNone{}:
                                      {==}
                                    case M.LM1{}:
                                      match ms:
                                        case True{}:
                                          {==}
                                        case False{}:
                                          match ad:
                                            case True{}:
                                              {==}
                                            case False{}:
                                              match rec:
                                                case True{}:
                                                  {==}
                                                case False{}:
                                                  match cmp:
                                                    case True{}:
                                                      {==}
                                                    case False{}:
                                                      match comp:
                                                        case True{}:
                                                          {==}
                                                        case False{}:
                                                          {==}
                                    case M.LM2{}:
                                      {==}
                                case M.AM2{}:
                                  match line:
                                    case M.LNone{}:
                                      {==}
                                    case M.LM1{}:
                                      {==}
                                    case M.LM2{}:
                                      match ms:
                                        case True{}:
                                          {==}
                                        case False{}:
                                          match ad:
                                            case True{}:
                                              {==}
                                            case False{}:
                                              match rec:
                                                case True{}:
                                                  {==}
                                                case False{}:
                                                  match cmp:
                                                    case True{}:
                                                      {==}
                                                    case False{}:
                                                      match comp:
                                                        case True{}:
                                                          {==}
                                                        case False{}:
                                                          {==}
                                case M.AxisOther{}:
                                  {==}
                            case False{}:
                              {==}
                        case M.Sampler{}:
                          match seam:
                            case True{}:
                              match ens:
                                case True{}:
                                  {==}
                                case False{}:
                                  match fcr:
                                    case True{}:
                                      {==}
                                    case False{}:
                                      match rung:
                                        case True{}:
                                          match ks:
                                            case True{}:
                                              match axis:
                                                case M.ANone{}:
                                                  {==}
                                                case M.AM1{}:
                                                  match line:
                                                    case M.LNone{}:
                                                      {==}
                                                    case M.LM1{}:
                                                      match ms:
                                                        case True{}:
                                                          {==}
                                                        case False{}:
                                                          match ad:
                                                            case True{}:
                                                              {==}
                                                            case False{}:
                                                              match rec:
                                                                case True{}:
                                                                  {==}
                                                                case False{}:
                                                                  match cmp:
                                                                    case True{}:
                                                                      {==}
                                                                    case False{}:
                                                                      match comp:
                                                                        case True{}:
                                                                          {==}
                                                                        case False{}:
                                                                          {==}
                                                    case M.LM2{}:
                                                      {==}
                                                case M.AM2{}:
                                                  match line:
                                                    case M.LNone{}:
                                                      {==}
                                                    case M.LM1{}:
                                                      {==}
                                                    case M.LM2{}:
                                                      match ms:
                                                        case True{}:
                                                          {==}
                                                        case False{}:
                                                          match ad:
                                                            case True{}:
                                                              {==}
                                                            case False{}:
                                                              match rec:
                                                                case True{}:
                                                                  {==}
                                                                case False{}:
                                                                  match cmp:
                                                                    case True{}:
                                                                      {==}
                                                                    case False{}:
                                                                      match comp:
                                                                        case True{}:
                                                                          {==}
                                                                        case False{}:
                                                                          {==}
                                                case M.AxisOther{}:
                                                  {==}
                                            case False{}:
                                              {==}
                                        case False{}:
                                          {==}
                            case False{}:
                              {==}
                        case M.FwdOther{}:
                          {==}
                    case False{}:
                      {==}
                case False{}:
                  match fwd:
                    case M.Undeclared{}:
                      {==}
                    case M.Single{}:
                      match ks:
                        case True{}:
                          match axis:
                            case M.ANone{}:
                              {==}
                            case M.AM1{}:
                              match line:
                                case M.LNone{}:
                                  {==}
                                case M.LM1{}:
                                  match ms:
                                    case True{}:
                                      {==}
                                    case False{}:
                                      match ad:
                                        case True{}:
                                          {==}
                                        case False{}:
                                          match rec:
                                            case True{}:
                                              {==}
                                            case False{}:
                                              match cmp:
                                                case True{}:
                                                  {==}
                                                case False{}:
                                                  match comp:
                                                    case True{}:
                                                      {==}
                                                    case False{}:
                                                      {==}
                                case M.LM2{}:
                                  {==}
                            case M.AM2{}:
                              match line:
                                case M.LNone{}:
                                  {==}
                                case M.LM1{}:
                                  {==}
                                case M.LM2{}:
                                  match ms:
                                    case True{}:
                                      {==}
                                    case False{}:
                                      match ad:
                                        case True{}:
                                          {==}
                                        case False{}:
                                          match rec:
                                            case True{}:
                                              {==}
                                            case False{}:
                                              match cmp:
                                                case True{}:
                                                  {==}
                                                case False{}:
                                                  match comp:
                                                    case True{}:
                                                      {==}
                                                    case False{}:
                                                      {==}
                            case M.AxisOther{}:
                              {==}
                        case False{}:
                          {==}
                    case M.Sampler{}:
                      match seam:
                        case True{}:
                          match ens:
                            case True{}:
                              {==}
                            case False{}:
                              match fcr:
                                case True{}:
                                  {==}
                                case False{}:
                                  match rung:
                                    case True{}:
                                      match ks:
                                        case True{}:
                                          match axis:
                                            case M.ANone{}:
                                              {==}
                                            case M.AM1{}:
                                              match line:
                                                case M.LNone{}:
                                                  {==}
                                                case M.LM1{}:
                                                  match ms:
                                                    case True{}:
                                                      {==}
                                                    case False{}:
                                                      match ad:
                                                        case True{}:
                                                          {==}
                                                        case False{}:
                                                          match rec:
                                                            case True{}:
                                                              {==}
                                                            case False{}:
                                                              match cmp:
                                                                case True{}:
                                                                  {==}
                                                                case False{}:
                                                                  match comp:
                                                                    case True{}:
                                                                      {==}
                                                                    case False{}:
                                                                      {==}
                                                case M.LM2{}:
                                                  {==}
                                            case M.AM2{}:
                                              match line:
                                                case M.LNone{}:
                                                  {==}
                                                case M.LM1{}:
                                                  {==}
                                                case M.LM2{}:
                                                  match ms:
                                                    case True{}:
                                                      {==}
                                                    case False{}:
                                                      match ad:
                                                        case True{}:
                                                          {==}
                                                        case False{}:
                                                          match rec:
                                                            case True{}:
                                                              {==}
                                                            case False{}:
                                                              match cmp:
                                                                case True{}:
                                                                  {==}
                                                                case False{}:
                                                                  match comp:
                                                                    case True{}:
                                                                      {==}
                                                                    case False{}:
                                                                      {==}
                                            case M.AxisOther{}:
                                              {==}
                                        case False{}:
                                          {==}
                                    case False{}:
                                      {==}
                        case False{}:
                          {==}
                    case M.FwdOther{}:
                      {==}
            case False{}:
              {==}
    case M.WMany{}:
      match sanity:
        case True{}:
          {==}
        case False{}:
          match test:
            case True{}:
              match tpi:
                case True{}:
                  match vo:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
                case False{}:
                  {==}
            case False{}:
              {==}

def Laws.multislice_refuses(w, sanity, test, tpi, vo, fwd, seam, ens, fcr, rung, ks, axis, line, ad, rec, cmp, comp):
  match w:
    case M.WZero{}:
      {==}
    case M.WOne{}:
      match sanity:
        case True{}:
          {==}
        case False{}:
          match test:
            case True{}:
              match tpi:
                case True{}:
                  match vo:
                    case True{}:
                      match fwd:
                        case M.Undeclared{}:
                          {==}
                        case M.Single{}:
                          match ks:
                            case True{}:
                              match axis:
                                case M.ANone{}:
                                  {==}
                                case M.AM1{}:
                                  match line:
                                    case M.LNone{}:
                                      {==}
                                    case M.LM1{}:
                                      {==}
                                    case M.LM2{}:
                                      {==}
                                case M.AM2{}:
                                  match line:
                                    case M.LNone{}:
                                      {==}
                                    case M.LM1{}:
                                      {==}
                                    case M.LM2{}:
                                      {==}
                                case M.AxisOther{}:
                                  {==}
                            case False{}:
                              {==}
                        case M.Sampler{}:
                          match seam:
                            case True{}:
                              match ens:
                                case True{}:
                                  {==}
                                case False{}:
                                  match fcr:
                                    case True{}:
                                      {==}
                                    case False{}:
                                      match rung:
                                        case True{}:
                                          match ks:
                                            case True{}:
                                              match axis:
                                                case M.ANone{}:
                                                  {==}
                                                case M.AM1{}:
                                                  match line:
                                                    case M.LNone{}:
                                                      {==}
                                                    case M.LM1{}:
                                                      {==}
                                                    case M.LM2{}:
                                                      {==}
                                                case M.AM2{}:
                                                  match line:
                                                    case M.LNone{}:
                                                      {==}
                                                    case M.LM1{}:
                                                      {==}
                                                    case M.LM2{}:
                                                      {==}
                                                case M.AxisOther{}:
                                                  {==}
                                            case False{}:
                                              {==}
                                        case False{}:
                                          {==}
                            case False{}:
                              {==}
                        case M.FwdOther{}:
                          {==}
                    case False{}:
                      {==}
                case False{}:
                  match fwd:
                    case M.Undeclared{}:
                      {==}
                    case M.Single{}:
                      match ks:
                        case True{}:
                          match axis:
                            case M.ANone{}:
                              {==}
                            case M.AM1{}:
                              match line:
                                case M.LNone{}:
                                  {==}
                                case M.LM1{}:
                                  {==}
                                case M.LM2{}:
                                  {==}
                            case M.AM2{}:
                              match line:
                                case M.LNone{}:
                                  {==}
                                case M.LM1{}:
                                  {==}
                                case M.LM2{}:
                                  {==}
                            case M.AxisOther{}:
                              {==}
                        case False{}:
                          {==}
                    case M.Sampler{}:
                      match seam:
                        case True{}:
                          match ens:
                            case True{}:
                              {==}
                            case False{}:
                              match fcr:
                                case True{}:
                                  {==}
                                case False{}:
                                  match rung:
                                    case True{}:
                                      match ks:
                                        case True{}:
                                          match axis:
                                            case M.ANone{}:
                                              {==}
                                            case M.AM1{}:
                                              match line:
                                                case M.LNone{}:
                                                  {==}
                                                case M.LM1{}:
                                                  {==}
                                                case M.LM2{}:
                                                  {==}
                                            case M.AM2{}:
                                              match line:
                                                case M.LNone{}:
                                                  {==}
                                                case M.LM1{}:
                                                  {==}
                                                case M.LM2{}:
                                                  {==}
                                            case M.AxisOther{}:
                                              {==}
                                        case False{}:
                                          {==}
                                    case False{}:
                                      {==}
                        case False{}:
                          {==}
                    case M.FwdOther{}:
                      {==}
            case False{}:
              {==}
    case M.WMany{}:
      match sanity:
        case True{}:
          {==}
        case False{}:
          match test:
            case True{}:
              match tpi:
                case True{}:
                  match vo:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
                case False{}:
                  {==}
            case False{}:
              {==}

def Laws.adapters_refuse(w, sanity, test, tpi, vo, fwd, seam, ens, fcr, rung, ks, axis, line, ms, rec, cmp, comp):
  match w:
    case M.WZero{}:
      {==}
    case M.WOne{}:
      match sanity:
        case True{}:
          {==}
        case False{}:
          match test:
            case True{}:
              match tpi:
                case True{}:
                  match vo:
                    case True{}:
                      match fwd:
                        case M.Undeclared{}:
                          {==}
                        case M.Single{}:
                          match ks:
                            case True{}:
                              match axis:
                                case M.ANone{}:
                                  {==}
                                case M.AM1{}:
                                  match line:
                                    case M.LNone{}:
                                      {==}
                                    case M.LM1{}:
                                      match ms:
                                        case True{}:
                                          {==}
                                        case False{}:
                                          {==}
                                    case M.LM2{}:
                                      {==}
                                case M.AM2{}:
                                  match line:
                                    case M.LNone{}:
                                      {==}
                                    case M.LM1{}:
                                      {==}
                                    case M.LM2{}:
                                      match ms:
                                        case True{}:
                                          {==}
                                        case False{}:
                                          {==}
                                case M.AxisOther{}:
                                  {==}
                            case False{}:
                              {==}
                        case M.Sampler{}:
                          match seam:
                            case True{}:
                              match ens:
                                case True{}:
                                  {==}
                                case False{}:
                                  match fcr:
                                    case True{}:
                                      {==}
                                    case False{}:
                                      match rung:
                                        case True{}:
                                          match ks:
                                            case True{}:
                                              match axis:
                                                case M.ANone{}:
                                                  {==}
                                                case M.AM1{}:
                                                  match line:
                                                    case M.LNone{}:
                                                      {==}
                                                    case M.LM1{}:
                                                      match ms:
                                                        case True{}:
                                                          {==}
                                                        case False{}:
                                                          {==}
                                                    case M.LM2{}:
                                                      {==}
                                                case M.AM2{}:
                                                  match line:
                                                    case M.LNone{}:
                                                      {==}
                                                    case M.LM1{}:
                                                      {==}
                                                    case M.LM2{}:
                                                      match ms:
                                                        case True{}:
                                                          {==}
                                                        case False{}:
                                                          {==}
                                                case M.AxisOther{}:
                                                  {==}
                                            case False{}:
                                              {==}
                                        case False{}:
                                          {==}
                            case False{}:
                              {==}
                        case M.FwdOther{}:
                          {==}
                    case False{}:
                      {==}
                case False{}:
                  match fwd:
                    case M.Undeclared{}:
                      {==}
                    case M.Single{}:
                      match ks:
                        case True{}:
                          match axis:
                            case M.ANone{}:
                              {==}
                            case M.AM1{}:
                              match line:
                                case M.LNone{}:
                                  {==}
                                case M.LM1{}:
                                  match ms:
                                    case True{}:
                                      {==}
                                    case False{}:
                                      {==}
                                case M.LM2{}:
                                  {==}
                            case M.AM2{}:
                              match line:
                                case M.LNone{}:
                                  {==}
                                case M.LM1{}:
                                  {==}
                                case M.LM2{}:
                                  match ms:
                                    case True{}:
                                      {==}
                                    case False{}:
                                      {==}
                            case M.AxisOther{}:
                              {==}
                        case False{}:
                          {==}
                    case M.Sampler{}:
                      match seam:
                        case True{}:
                          match ens:
                            case True{}:
                              {==}
                            case False{}:
                              match fcr:
                                case True{}:
                                  {==}
                                case False{}:
                                  match rung:
                                    case True{}:
                                      match ks:
                                        case True{}:
                                          match axis:
                                            case M.ANone{}:
                                              {==}
                                            case M.AM1{}:
                                              match line:
                                                case M.LNone{}:
                                                  {==}
                                                case M.LM1{}:
                                                  match ms:
                                                    case True{}:
                                                      {==}
                                                    case False{}:
                                                      {==}
                                                case M.LM2{}:
                                                  {==}
                                            case M.AM2{}:
                                              match line:
                                                case M.LNone{}:
                                                  {==}
                                                case M.LM1{}:
                                                  {==}
                                                case M.LM2{}:
                                                  match ms:
                                                    case True{}:
                                                      {==}
                                                    case False{}:
                                                      {==}
                                            case M.AxisOther{}:
                                              {==}
                                        case False{}:
                                          {==}
                                    case False{}:
                                      {==}
                        case False{}:
                          {==}
                    case M.FwdOther{}:
                      {==}
            case False{}:
              {==}
    case M.WMany{}:
      match sanity:
        case True{}:
          {==}
        case False{}:
          match test:
            case True{}:
              match tpi:
                case True{}:
                  match vo:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
                case False{}:
                  {==}
            case False{}:
              {==}

def Laws.recorrupted_inference_refuses(w, sanity, test, tpi, vo, fwd, seam, ens, fcr, rung, ks, axis, line, ms, ad, cmp, comp):
  match w:
    case M.WZero{}:
      {==}
    case M.WOne{}:
      match sanity:
        case True{}:
          {==}
        case False{}:
          match test:
            case True{}:
              match tpi:
                case True{}:
                  match vo:
                    case True{}:
                      match fwd:
                        case M.Undeclared{}:
                          {==}
                        case M.Single{}:
                          match ks:
                            case True{}:
                              match axis:
                                case M.ANone{}:
                                  {==}
                                case M.AM1{}:
                                  match line:
                                    case M.LNone{}:
                                      {==}
                                    case M.LM1{}:
                                      match ms:
                                        case True{}:
                                          {==}
                                        case False{}:
                                          match ad:
                                            case True{}:
                                              {==}
                                            case False{}:
                                              {==}
                                    case M.LM2{}:
                                      {==}
                                case M.AM2{}:
                                  match line:
                                    case M.LNone{}:
                                      {==}
                                    case M.LM1{}:
                                      {==}
                                    case M.LM2{}:
                                      match ms:
                                        case True{}:
                                          {==}
                                        case False{}:
                                          match ad:
                                            case True{}:
                                              {==}
                                            case False{}:
                                              {==}
                                case M.AxisOther{}:
                                  {==}
                            case False{}:
                              {==}
                        case M.Sampler{}:
                          match seam:
                            case True{}:
                              match ens:
                                case True{}:
                                  {==}
                                case False{}:
                                  match fcr:
                                    case True{}:
                                      {==}
                                    case False{}:
                                      match rung:
                                        case True{}:
                                          match ks:
                                            case True{}:
                                              match axis:
                                                case M.ANone{}:
                                                  {==}
                                                case M.AM1{}:
                                                  match line:
                                                    case M.LNone{}:
                                                      {==}
                                                    case M.LM1{}:
                                                      match ms:
                                                        case True{}:
                                                          {==}
                                                        case False{}:
                                                          match ad:
                                                            case True{}:
                                                              {==}
                                                            case False{}:
                                                              {==}
                                                    case M.LM2{}:
                                                      {==}
                                                case M.AM2{}:
                                                  match line:
                                                    case M.LNone{}:
                                                      {==}
                                                    case M.LM1{}:
                                                      {==}
                                                    case M.LM2{}:
                                                      match ms:
                                                        case True{}:
                                                          {==}
                                                        case False{}:
                                                          match ad:
                                                            case True{}:
                                                              {==}
                                                            case False{}:
                                                              {==}
                                                case M.AxisOther{}:
                                                  {==}
                                            case False{}:
                                              {==}
                                        case False{}:
                                          {==}
                            case False{}:
                              {==}
                        case M.FwdOther{}:
                          {==}
                    case False{}:
                      {==}
                case False{}:
                  match fwd:
                    case M.Undeclared{}:
                      {==}
                    case M.Single{}:
                      match ks:
                        case True{}:
                          match axis:
                            case M.ANone{}:
                              {==}
                            case M.AM1{}:
                              match line:
                                case M.LNone{}:
                                  {==}
                                case M.LM1{}:
                                  match ms:
                                    case True{}:
                                      {==}
                                    case False{}:
                                      match ad:
                                        case True{}:
                                          {==}
                                        case False{}:
                                          {==}
                                case M.LM2{}:
                                  {==}
                            case M.AM2{}:
                              match line:
                                case M.LNone{}:
                                  {==}
                                case M.LM1{}:
                                  {==}
                                case M.LM2{}:
                                  match ms:
                                    case True{}:
                                      {==}
                                    case False{}:
                                      match ad:
                                        case True{}:
                                          {==}
                                        case False{}:
                                          {==}
                            case M.AxisOther{}:
                              {==}
                        case False{}:
                          {==}
                    case M.Sampler{}:
                      match seam:
                        case True{}:
                          match ens:
                            case True{}:
                              {==}
                            case False{}:
                              match fcr:
                                case True{}:
                                  {==}
                                case False{}:
                                  match rung:
                                    case True{}:
                                      match ks:
                                        case True{}:
                                          match axis:
                                            case M.ANone{}:
                                              {==}
                                            case M.AM1{}:
                                              match line:
                                                case M.LNone{}:
                                                  {==}
                                                case M.LM1{}:
                                                  match ms:
                                                    case True{}:
                                                      {==}
                                                    case False{}:
                                                      match ad:
                                                        case True{}:
                                                          {==}
                                                        case False{}:
                                                          {==}
                                                case M.LM2{}:
                                                  {==}
                                            case M.AM2{}:
                                              match line:
                                                case M.LNone{}:
                                                  {==}
                                                case M.LM1{}:
                                                  {==}
                                                case M.LM2{}:
                                                  match ms:
                                                    case True{}:
                                                      {==}
                                                    case False{}:
                                                      match ad:
                                                        case True{}:
                                                          {==}
                                                        case False{}:
                                                          {==}
                                            case M.AxisOther{}:
                                              {==}
                                        case False{}:
                                          {==}
                                    case False{}:
                                      {==}
                        case False{}:
                          {==}
                    case M.FwdOther{}:
                      {==}
            case False{}:
              {==}
    case M.WMany{}:
      match sanity:
        case True{}:
          {==}
        case False{}:
          match test:
            case True{}:
              match tpi:
                case True{}:
                  match vo:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
                case False{}:
                  {==}
            case False{}:
              {==}

def Laws.coil_manifold_projection_refuses(w, sanity, test, tpi, vo, fwd, seam, ens, fcr, rung, ks, axis, line, ms, ad, rec, comp):
  match w:
    case M.WZero{}:
      {==}
    case M.WOne{}:
      match sanity:
        case True{}:
          {==}
        case False{}:
          match test:
            case True{}:
              match tpi:
                case True{}:
                  match vo:
                    case True{}:
                      match fwd:
                        case M.Undeclared{}:
                          {==}
                        case M.Single{}:
                          match ks:
                            case True{}:
                              match axis:
                                case M.ANone{}:
                                  {==}
                                case M.AM1{}:
                                  match line:
                                    case M.LNone{}:
                                      {==}
                                    case M.LM1{}:
                                      match ms:
                                        case True{}:
                                          {==}
                                        case False{}:
                                          match ad:
                                            case True{}:
                                              {==}
                                            case False{}:
                                              match rec:
                                                case True{}:
                                                  {==}
                                                case False{}:
                                                  {==}
                                    case M.LM2{}:
                                      {==}
                                case M.AM2{}:
                                  match line:
                                    case M.LNone{}:
                                      {==}
                                    case M.LM1{}:
                                      {==}
                                    case M.LM2{}:
                                      match ms:
                                        case True{}:
                                          {==}
                                        case False{}:
                                          match ad:
                                            case True{}:
                                              {==}
                                            case False{}:
                                              match rec:
                                                case True{}:
                                                  {==}
                                                case False{}:
                                                  {==}
                                case M.AxisOther{}:
                                  {==}
                            case False{}:
                              {==}
                        case M.Sampler{}:
                          match seam:
                            case True{}:
                              match ens:
                                case True{}:
                                  {==}
                                case False{}:
                                  match fcr:
                                    case True{}:
                                      {==}
                                    case False{}:
                                      match rung:
                                        case True{}:
                                          match ks:
                                            case True{}:
                                              match axis:
                                                case M.ANone{}:
                                                  {==}
                                                case M.AM1{}:
                                                  match line:
                                                    case M.LNone{}:
                                                      {==}
                                                    case M.LM1{}:
                                                      match ms:
                                                        case True{}:
                                                          {==}
                                                        case False{}:
                                                          match ad:
                                                            case True{}:
                                                              {==}
                                                            case False{}:
                                                              match rec:
                                                                case True{}:
                                                                  {==}
                                                                case False{}:
                                                                  {==}
                                                    case M.LM2{}:
                                                      {==}
                                                case M.AM2{}:
                                                  match line:
                                                    case M.LNone{}:
                                                      {==}
                                                    case M.LM1{}:
                                                      {==}
                                                    case M.LM2{}:
                                                      match ms:
                                                        case True{}:
                                                          {==}
                                                        case False{}:
                                                          match ad:
                                                            case True{}:
                                                              {==}
                                                            case False{}:
                                                              match rec:
                                                                case True{}:
                                                                  {==}
                                                                case False{}:
                                                                  {==}
                                                case M.AxisOther{}:
                                                  {==}
                                            case False{}:
                                              {==}
                                        case False{}:
                                          {==}
                            case False{}:
                              {==}
                        case M.FwdOther{}:
                          {==}
                    case False{}:
                      {==}
                case False{}:
                  match fwd:
                    case M.Undeclared{}:
                      {==}
                    case M.Single{}:
                      match ks:
                        case True{}:
                          match axis:
                            case M.ANone{}:
                              {==}
                            case M.AM1{}:
                              match line:
                                case M.LNone{}:
                                  {==}
                                case M.LM1{}:
                                  match ms:
                                    case True{}:
                                      {==}
                                    case False{}:
                                      match ad:
                                        case True{}:
                                          {==}
                                        case False{}:
                                          match rec:
                                            case True{}:
                                              {==}
                                            case False{}:
                                              {==}
                                case M.LM2{}:
                                  {==}
                            case M.AM2{}:
                              match line:
                                case M.LNone{}:
                                  {==}
                                case M.LM1{}:
                                  {==}
                                case M.LM2{}:
                                  match ms:
                                    case True{}:
                                      {==}
                                    case False{}:
                                      match ad:
                                        case True{}:
                                          {==}
                                        case False{}:
                                          match rec:
                                            case True{}:
                                              {==}
                                            case False{}:
                                              {==}
                            case M.AxisOther{}:
                              {==}
                        case False{}:
                          {==}
                    case M.Sampler{}:
                      match seam:
                        case True{}:
                          match ens:
                            case True{}:
                              {==}
                            case False{}:
                              match fcr:
                                case True{}:
                                  {==}
                                case False{}:
                                  match rung:
                                    case True{}:
                                      match ks:
                                        case True{}:
                                          match axis:
                                            case M.ANone{}:
                                              {==}
                                            case M.AM1{}:
                                              match line:
                                                case M.LNone{}:
                                                  {==}
                                                case M.LM1{}:
                                                  match ms:
                                                    case True{}:
                                                      {==}
                                                    case False{}:
                                                      match ad:
                                                        case True{}:
                                                          {==}
                                                        case False{}:
                                                          match rec:
                                                            case True{}:
                                                              {==}
                                                            case False{}:
                                                              {==}
                                                case M.LM2{}:
                                                  {==}
                                            case M.AM2{}:
                                              match line:
                                                case M.LNone{}:
                                                  {==}
                                                case M.LM1{}:
                                                  {==}
                                                case M.LM2{}:
                                                  match ms:
                                                    case True{}:
                                                      {==}
                                                    case False{}:
                                                      match ad:
                                                        case True{}:
                                                          {==}
                                                        case False{}:
                                                          match rec:
                                                            case True{}:
                                                              {==}
                                                            case False{}:
                                                              {==}
                                            case M.AxisOther{}:
                                              {==}
                                        case False{}:
                                          {==}
                                    case False{}:
                                      {==}
                        case False{}:
                          {==}
                    case M.FwdOther{}:
                      {==}
            case False{}:
              {==}
    case M.WMany{}:
      match sanity:
        case True{}:
          {==}
        case False{}:
          match test:
            case True{}:
              match tpi:
                case True{}:
                  match vo:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
                case False{}:
                  {==}
            case False{}:
              {==}

def Laws.compile_refuses(w, sanity, test, tpi, vo, fwd, seam, ens, fcr, rung, ks, axis, line, ms, ad, rec, cmp):
  match w:
    case M.WZero{}:
      {==}
    case M.WOne{}:
      match sanity:
        case True{}:
          {==}
        case False{}:
          match test:
            case True{}:
              match tpi:
                case True{}:
                  match vo:
                    case True{}:
                      match fwd:
                        case M.Undeclared{}:
                          {==}
                        case M.Single{}:
                          match ks:
                            case True{}:
                              match axis:
                                case M.ANone{}:
                                  {==}
                                case M.AM1{}:
                                  match line:
                                    case M.LNone{}:
                                      {==}
                                    case M.LM1{}:
                                      match ms:
                                        case True{}:
                                          {==}
                                        case False{}:
                                          match ad:
                                            case True{}:
                                              {==}
                                            case False{}:
                                              match rec:
                                                case True{}:
                                                  {==}
                                                case False{}:
                                                  match cmp:
                                                    case True{}:
                                                      {==}
                                                    case False{}:
                                                      {==}
                                    case M.LM2{}:
                                      {==}
                                case M.AM2{}:
                                  match line:
                                    case M.LNone{}:
                                      {==}
                                    case M.LM1{}:
                                      {==}
                                    case M.LM2{}:
                                      match ms:
                                        case True{}:
                                          {==}
                                        case False{}:
                                          match ad:
                                            case True{}:
                                              {==}
                                            case False{}:
                                              match rec:
                                                case True{}:
                                                  {==}
                                                case False{}:
                                                  match cmp:
                                                    case True{}:
                                                      {==}
                                                    case False{}:
                                                      {==}
                                case M.AxisOther{}:
                                  {==}
                            case False{}:
                              {==}
                        case M.Sampler{}:
                          match seam:
                            case True{}:
                              match ens:
                                case True{}:
                                  {==}
                                case False{}:
                                  match fcr:
                                    case True{}:
                                      {==}
                                    case False{}:
                                      match rung:
                                        case True{}:
                                          match ks:
                                            case True{}:
                                              match axis:
                                                case M.ANone{}:
                                                  {==}
                                                case M.AM1{}:
                                                  match line:
                                                    case M.LNone{}:
                                                      {==}
                                                    case M.LM1{}:
                                                      match ms:
                                                        case True{}:
                                                          {==}
                                                        case False{}:
                                                          match ad:
                                                            case True{}:
                                                              {==}
                                                            case False{}:
                                                              match rec:
                                                                case True{}:
                                                                  {==}
                                                                case False{}:
                                                                  match cmp:
                                                                    case True{}:
                                                                      {==}
                                                                    case False{}:
                                                                      {==}
                                                    case M.LM2{}:
                                                      {==}
                                                case M.AM2{}:
                                                  match line:
                                                    case M.LNone{}:
                                                      {==}
                                                    case M.LM1{}:
                                                      {==}
                                                    case M.LM2{}:
                                                      match ms:
                                                        case True{}:
                                                          {==}
                                                        case False{}:
                                                          match ad:
                                                            case True{}:
                                                              {==}
                                                            case False{}:
                                                              match rec:
                                                                case True{}:
                                                                  {==}
                                                                case False{}:
                                                                  match cmp:
                                                                    case True{}:
                                                                      {==}
                                                                    case False{}:
                                                                      {==}
                                                case M.AxisOther{}:
                                                  {==}
                                            case False{}:
                                              {==}
                                        case False{}:
                                          {==}
                            case False{}:
                              {==}
                        case M.FwdOther{}:
                          {==}
                    case False{}:
                      {==}
                case False{}:
                  match fwd:
                    case M.Undeclared{}:
                      {==}
                    case M.Single{}:
                      match ks:
                        case True{}:
                          match axis:
                            case M.ANone{}:
                              {==}
                            case M.AM1{}:
                              match line:
                                case M.LNone{}:
                                  {==}
                                case M.LM1{}:
                                  match ms:
                                    case True{}:
                                      {==}
                                    case False{}:
                                      match ad:
                                        case True{}:
                                          {==}
                                        case False{}:
                                          match rec:
                                            case True{}:
                                              {==}
                                            case False{}:
                                              match cmp:
                                                case True{}:
                                                  {==}
                                                case False{}:
                                                  {==}
                                case M.LM2{}:
                                  {==}
                            case M.AM2{}:
                              match line:
                                case M.LNone{}:
                                  {==}
                                case M.LM1{}:
                                  {==}
                                case M.LM2{}:
                                  match ms:
                                    case True{}:
                                      {==}
                                    case False{}:
                                      match ad:
                                        case True{}:
                                          {==}
                                        case False{}:
                                          match rec:
                                            case True{}:
                                              {==}
                                            case False{}:
                                              match cmp:
                                                case True{}:
                                                  {==}
                                                case False{}:
                                                  {==}
                            case M.AxisOther{}:
                              {==}
                        case False{}:
                          {==}
                    case M.Sampler{}:
                      match seam:
                        case True{}:
                          match ens:
                            case True{}:
                              {==}
                            case False{}:
                              match fcr:
                                case True{}:
                                  {==}
                                case False{}:
                                  match rung:
                                    case True{}:
                                      match ks:
                                        case True{}:
                                          match axis:
                                            case M.ANone{}:
                                              {==}
                                            case M.AM1{}:
                                              match line:
                                                case M.LNone{}:
                                                  {==}
                                                case M.LM1{}:
                                                  match ms:
                                                    case True{}:
                                                      {==}
                                                    case False{}:
                                                      match ad:
                                                        case True{}:
                                                          {==}
                                                        case False{}:
                                                          match rec:
                                                            case True{}:
                                                              {==}
                                                            case False{}:
                                                              match cmp:
                                                                case True{}:
                                                                  {==}
                                                                case False{}:
                                                                  {==}
                                                case M.LM2{}:
                                                  {==}
                                            case M.AM2{}:
                                              match line:
                                                case M.LNone{}:
                                                  {==}
                                                case M.LM1{}:
                                                  {==}
                                                case M.LM2{}:
                                                  match ms:
                                                    case True{}:
                                                      {==}
                                                    case False{}:
                                                      match ad:
                                                        case True{}:
                                                          {==}
                                                        case False{}:
                                                          match rec:
                                                            case True{}:
                                                              {==}
                                                            case False{}:
                                                              match cmp:
                                                                case True{}:
                                                                  {==}
                                                                case False{}:
                                                                  {==}
                                            case M.AxisOther{}:
                                              {==}
                                        case False{}:
                                          {==}
                                    case False{}:
                                      {==}
                        case False{}:
                          {==}
                    case M.FwdOther{}:
                      {==}
            case False{}:
              {==}
    case M.WMany{}:
      match sanity:
        case True{}:
          {==}
        case False{}:
          match test:
            case True{}:
              match tpi:
                case True{}:
                  match vo:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
                case False{}:
                  {==}
            case False{}:
              {==}

def Laws.model_is_spec(w, sanity, test, tpi, vo, fwd, seam, ens, fcr, rung, ks, axis, line, ms, ad, rec, cmp, comp):
  match w:
    case M.WZero{}:
      {==}
    case M.WOne{}:
      match sanity:
        case True{}:
          {==}
        case False{}:
          match test:
            case True{}:
              match tpi:
                case True{}:
                  match vo:
                    case True{}:
                      match fwd:
                        case M.Undeclared{}:
                          {==}
                        case M.Single{}:
                          match ks:
                            case True{}:
                              match axis:
                                case M.ANone{}:
                                  {==}
                                case M.AM1{}:
                                  match line:
                                    case M.LNone{}:
                                      {==}
                                    case M.LM1{}:
                                      match ms:
                                        case True{}:
                                          {==}
                                        case False{}:
                                          match ad:
                                            case True{}:
                                              {==}
                                            case False{}:
                                              match rec:
                                                case True{}:
                                                  {==}
                                                case False{}:
                                                  match cmp:
                                                    case True{}:
                                                      {==}
                                                    case False{}:
                                                      match comp:
                                                        case True{}:
                                                          {==}
                                                        case False{}:
                                                          {==}
                                    case M.LM2{}:
                                      {==}
                                case M.AM2{}:
                                  match line:
                                    case M.LNone{}:
                                      {==}
                                    case M.LM1{}:
                                      {==}
                                    case M.LM2{}:
                                      match ms:
                                        case True{}:
                                          {==}
                                        case False{}:
                                          match ad:
                                            case True{}:
                                              {==}
                                            case False{}:
                                              match rec:
                                                case True{}:
                                                  {==}
                                                case False{}:
                                                  match cmp:
                                                    case True{}:
                                                      {==}
                                                    case False{}:
                                                      match comp:
                                                        case True{}:
                                                          {==}
                                                        case False{}:
                                                          {==}
                                case M.AxisOther{}:
                                  {==}
                            case False{}:
                              {==}
                        case M.Sampler{}:
                          match seam:
                            case True{}:
                              match ens:
                                case True{}:
                                  {==}
                                case False{}:
                                  match fcr:
                                    case True{}:
                                      {==}
                                    case False{}:
                                      match rung:
                                        case True{}:
                                          match ks:
                                            case True{}:
                                              match axis:
                                                case M.ANone{}:
                                                  {==}
                                                case M.AM1{}:
                                                  match line:
                                                    case M.LNone{}:
                                                      {==}
                                                    case M.LM1{}:
                                                      match ms:
                                                        case True{}:
                                                          {==}
                                                        case False{}:
                                                          match ad:
                                                            case True{}:
                                                              {==}
                                                            case False{}:
                                                              match rec:
                                                                case True{}:
                                                                  {==}
                                                                case False{}:
                                                                  match cmp:
                                                                    case True{}:
                                                                      {==}
                                                                    case False{}:
                                                                      match comp:
                                                                        case True{}:
                                                                          {==}
                                                                        case False{}:
                                                                          {==}
                                                    case M.LM2{}:
                                                      {==}
                                                case M.AM2{}:
                                                  match line:
                                                    case M.LNone{}:
                                                      {==}
                                                    case M.LM1{}:
                                                      {==}
                                                    case M.LM2{}:
                                                      match ms:
                                                        case True{}:
                                                          {==}
                                                        case False{}:
                                                          match ad:
                                                            case True{}:
                                                              {==}
                                                            case False{}:
                                                              match rec:
                                                                case True{}:
                                                                  {==}
                                                                case False{}:
                                                                  match cmp:
                                                                    case True{}:
                                                                      {==}
                                                                    case False{}:
                                                                      match comp:
                                                                        case True{}:
                                                                          {==}
                                                                        case False{}:
                                                                          {==}
                                                case M.AxisOther{}:
                                                  {==}
                                            case False{}:
                                              {==}
                                        case False{}:
                                          {==}
                            case False{}:
                              {==}
                        case M.FwdOther{}:
                          {==}
                    case False{}:
                      {==}
                case False{}:
                  match fwd:
                    case M.Undeclared{}:
                      {==}
                    case M.Single{}:
                      match ks:
                        case True{}:
                          match axis:
                            case M.ANone{}:
                              {==}
                            case M.AM1{}:
                              match line:
                                case M.LNone{}:
                                  {==}
                                case M.LM1{}:
                                  match ms:
                                    case True{}:
                                      {==}
                                    case False{}:
                                      match ad:
                                        case True{}:
                                          {==}
                                        case False{}:
                                          match rec:
                                            case True{}:
                                              {==}
                                            case False{}:
                                              match cmp:
                                                case True{}:
                                                  {==}
                                                case False{}:
                                                  match comp:
                                                    case True{}:
                                                      {==}
                                                    case False{}:
                                                      {==}
                                case M.LM2{}:
                                  {==}
                            case M.AM2{}:
                              match line:
                                case M.LNone{}:
                                  {==}
                                case M.LM1{}:
                                  {==}
                                case M.LM2{}:
                                  match ms:
                                    case True{}:
                                      {==}
                                    case False{}:
                                      match ad:
                                        case True{}:
                                          {==}
                                        case False{}:
                                          match rec:
                                            case True{}:
                                              {==}
                                            case False{}:
                                              match cmp:
                                                case True{}:
                                                  {==}
                                                case False{}:
                                                  match comp:
                                                    case True{}:
                                                      {==}
                                                    case False{}:
                                                      {==}
                            case M.AxisOther{}:
                              {==}
                        case False{}:
                          {==}
                    case M.Sampler{}:
                      match seam:
                        case True{}:
                          match ens:
                            case True{}:
                              {==}
                            case False{}:
                              match fcr:
                                case True{}:
                                  {==}
                                case False{}:
                                  match rung:
                                    case True{}:
                                      match ks:
                                        case True{}:
                                          match axis:
                                            case M.ANone{}:
                                              {==}
                                            case M.AM1{}:
                                              match line:
                                                case M.LNone{}:
                                                  {==}
                                                case M.LM1{}:
                                                  match ms:
                                                    case True{}:
                                                      {==}
                                                    case False{}:
                                                      match ad:
                                                        case True{}:
                                                          {==}
                                                        case False{}:
                                                          match rec:
                                                            case True{}:
                                                              {==}
                                                            case False{}:
                                                              match cmp:
                                                                case True{}:
                                                                  {==}
                                                                case False{}:
                                                                  match comp:
                                                                    case True{}:
                                                                      {==}
                                                                    case False{}:
                                                                      {==}
                                                case M.LM2{}:
                                                  {==}
                                            case M.AM2{}:
                                              match line:
                                                case M.LNone{}:
                                                  {==}
                                                case M.LM1{}:
                                                  {==}
                                                case M.LM2{}:
                                                  match ms:
                                                    case True{}:
                                                      {==}
                                                    case False{}:
                                                      match ad:
                                                        case True{}:
                                                          {==}
                                                        case False{}:
                                                          match rec:
                                                            case True{}:
                                                              {==}
                                                            case False{}:
                                                              match cmp:
                                                                case True{}:
                                                                  {==}
                                                                case False{}:
                                                                  match comp:
                                                                    case True{}:
                                                                      {==}
                                                                    case False{}:
                                                                      {==}
                                            case M.AxisOther{}:
                                              {==}
                                        case False{}:
                                          {==}
                                    case False{}:
                                      {==}
                        case False{}:
                          {==}
                    case M.FwdOther{}:
                      {==}
            case False{}:
              {==}
    case M.WMany{}:
      match sanity:
        case True{}:
          {==}
        case False{}:
          match test:
            case True{}:
              match tpi:
                case True{}:
                  match vo:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
                case False{}:
                  {==}
            case False{}:
              {==}

def Laws.addone_never_with_mismatched_reference(mp, fp, lay, lm, ru, det):
  match mp:
    case True{}:
      match fp:
        case True{}:
          match lay:
            case True{}:
              match lm:
                case True{}:
                  match ru:
                    case True{}:
                      match det:
                        case True{}:
                          {==}
                        case False{}:
                          {==}
                    case False{}:
                      {==}
                case False{}:
                  {==}
            case False{}:
              {==}
        case False{}:
          {==}
    case False{}:
      {==}

def Laws.dropone_runs_iff_slice_admitted(mp, fp, lay, lm, ru, det, ref):
  match mp:
    case True{}:
      match fp:
        case True{}:
          match lay:
            case True{}:
              match lm:
                case True{}:
                  match ru:
                    case True{}:
                      match det:
                        case True{}:
                          match ref:
                            case True{}:
                              {==}
                            case False{}:
                              {==}
                        case False{}:
                          {==}
                    case False{}:
                      {==}
                case False{}:
                  {==}
            case False{}:
              {==}
        case False{}:
          {==}
    case False{}:
      {==}

def Laws.addone_runs_iff_slice_admitted_and_reference_matches(mp, fp, lay, lm, ru, det, ref):
  match mp:
    case True{}:
      match fp:
        case True{}:
          match lay:
            case True{}:
              match lm:
                case True{}:
                  match ru:
                    case True{}:
                      match det:
                        case True{}:
                          match ref:
                            case True{}:
                              {==}
                            case False{}:
                              {==}
                        case False{}:
                          {==}
                    case False{}:
                      {==}
                case False{}:
                  {==}
            case False{}:
              {==}
        case False{}:
          {==}
    case False{}:
      {==}

def Laws.batch_is_spec(mp, fp, lay, lm, ru, det, ref):
  match mp:
    case True{}:
      match fp:
        case True{}:
          match lay:
            case True{}:
              match lm:
                case True{}:
                  match ru:
                    case True{}:
                      match det:
                        case True{}:
                          match ref:
                            case True{}:
                              {==}
                            case False{}:
                              {==}
                        case False{}:
                          {==}
                    case False{}:
                      {==}
                case False{}:
                  {==}
            case False{}:
              {==}
        case False{}:
          {==}
    case False{}:
      {==}
