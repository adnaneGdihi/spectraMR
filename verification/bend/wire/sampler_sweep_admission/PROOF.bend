import Base
import ./LAWS.bend as Laws
import ./model.bend as M

# Every law ranges over finitely many values. Each proof splits its binders in the
# order the law declares them, the grid's values with it, and only while the goal does
# not yet reduce: a refused grid or a refusing row closes its branch.

def Laws.admitted_iff_spec(ax, g, test, cal, fg, gt, sc, h, det):
  match ax:
    case M.Nfe{}:
      match g:
        case M.G0{}:
          {==}
        case M.G1{+a}:
          match a:
            case M.NonFin{}:
              {==}
            case M.Half{}:
              {==}
            case M.One{}:
              match test:
                case True{}:
                  match cal:
                    case True{}:
                      {==}
                    case False{}:
                      match sc:
                        case True{}:
                          match h:
                            case M.HNone{}:
                              match det:
                                case True{}:
                                  {==}
                                case False{}:
                                  {==}
                            case M.H1{}:
                              match det:
                                case True{}:
                                  {==}
                                case False{}:
                                  {==}
                            case M.H2{}:
                              match det:
                                case True{}:
                                  {==}
                                case False{}:
                                  {==}
                        case False{}:
                          {==}
                case False{}:
                  {==}
            case M.OneHalf{}:
              {==}
            case M.Two{}:
              match test:
                case True{}:
                  match cal:
                    case True{}:
                      {==}
                    case False{}:
                      match sc:
                        case True{}:
                          match h:
                            case M.HNone{}:
                              match det:
                                case True{}:
                                  {==}
                                case False{}:
                                  {==}
                            case M.H1{}:
                              {==}
                            case M.H2{}:
                              match det:
                                case True{}:
                                  {==}
                                case False{}:
                                  {==}
                        case False{}:
                          {==}
                case False{}:
                  {==}
        case M.G2{+a, +b}:
          match a:
            case M.NonFin{}:
              match b:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.Half{}:
              match b:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.One{}:
              match b:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  match test:
                    case True{}:
                      match cal:
                        case True{}:
                          {==}
                        case False{}:
                          match sc:
                            case True{}:
                              match h:
                                case M.HNone{}:
                                  match det:
                                    case True{}:
                                      {==}
                                    case False{}:
                                      {==}
                                case M.H1{}:
                                  {==}
                                case M.H2{}:
                                  match det:
                                    case True{}:
                                      {==}
                                    case False{}:
                                      {==}
                            case False{}:
                              {==}
                    case False{}:
                      {==}
            case M.OneHalf{}:
              match b:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.Two{}:
              match b:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
        case M.G3{+a, +b, +c}:
          match a:
            case M.NonFin{}:
              match b:
                case M.NonFin{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Half{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.One{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.OneHalf{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Two{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
            case M.Half{}:
              match b:
                case M.NonFin{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Half{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.One{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.OneHalf{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Two{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
            case M.One{}:
              match b:
                case M.NonFin{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Half{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.One{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.OneHalf{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Two{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
            case M.OneHalf{}:
              match b:
                case M.NonFin{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Half{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.One{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.OneHalf{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Two{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
            case M.Two{}:
              match b:
                case M.NonFin{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Half{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.One{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.OneHalf{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Two{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
    case M.Cfg{}:
      match g:
        case M.G0{}:
          {==}
        case M.G1{+a}:
          match a:
            case M.NonFin{}:
              {==}
            case M.Half{}:
              {==}
            case M.One{}:
              match test:
                case True{}:
                  match cal:
                    case True{}:
                      {==}
                    case False{}:
                      match fg:
                        case True{}:
                          match gt:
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
            case M.OneHalf{}:
              match test:
                case True{}:
                  match cal:
                    case True{}:
                      {==}
                    case False{}:
                      match fg:
                        case True{}:
                          match gt:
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
            case M.Two{}:
              match test:
                case True{}:
                  match cal:
                    case True{}:
                      {==}
                    case False{}:
                      match fg:
                        case True{}:
                          match gt:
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
        case M.G2{+a, +b}:
          match a:
            case M.NonFin{}:
              match b:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.Half{}:
              match b:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.One{}:
              match b:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  match test:
                    case True{}:
                      match cal:
                        case True{}:
                          {==}
                        case False{}:
                          match fg:
                            case True{}:
                              match gt:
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
                case M.Two{}:
                  match test:
                    case True{}:
                      match cal:
                        case True{}:
                          {==}
                        case False{}:
                          match fg:
                            case True{}:
                              match gt:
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
            case M.OneHalf{}:
              match b:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  match test:
                    case True{}:
                      match cal:
                        case True{}:
                          {==}
                        case False{}:
                          match fg:
                            case True{}:
                              match gt:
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
            case M.Two{}:
              match b:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
        case M.G3{+a, +b, +c}:
          match a:
            case M.NonFin{}:
              match b:
                case M.NonFin{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Half{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.One{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.OneHalf{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Two{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
            case M.Half{}:
              match b:
                case M.NonFin{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Half{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.One{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.OneHalf{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Two{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
            case M.One{}:
              match b:
                case M.NonFin{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Half{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.One{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.OneHalf{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      match test:
                        case True{}:
                          match cal:
                            case True{}:
                              {==}
                            case False{}:
                              match fg:
                                case True{}:
                                  match gt:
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
                case M.Two{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
            case M.OneHalf{}:
              match b:
                case M.NonFin{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Half{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.One{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.OneHalf{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Two{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
            case M.Two{}:
              match b:
                case M.NonFin{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Half{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.One{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.OneHalf{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Two{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
    case M.AxOther{}:
      {==}

def Laws.reason_clear_iff_admissible(ax, g, test, cal, fg, gt, sc, h, det):
  match ax:
    case M.Nfe{}:
      match g:
        case M.G0{}:
          {==}
        case M.G1{+a}:
          match a:
            case M.NonFin{}:
              {==}
            case M.Half{}:
              {==}
            case M.One{}:
              match test:
                case True{}:
                  match cal:
                    case True{}:
                      {==}
                    case False{}:
                      match sc:
                        case True{}:
                          match h:
                            case M.HNone{}:
                              match det:
                                case True{}:
                                  {==}
                                case False{}:
                                  {==}
                            case M.H1{}:
                              match det:
                                case True{}:
                                  {==}
                                case False{}:
                                  {==}
                            case M.H2{}:
                              match det:
                                case True{}:
                                  {==}
                                case False{}:
                                  {==}
                        case False{}:
                          {==}
                case False{}:
                  {==}
            case M.OneHalf{}:
              {==}
            case M.Two{}:
              match test:
                case True{}:
                  match cal:
                    case True{}:
                      {==}
                    case False{}:
                      match sc:
                        case True{}:
                          match h:
                            case M.HNone{}:
                              match det:
                                case True{}:
                                  {==}
                                case False{}:
                                  {==}
                            case M.H1{}:
                              {==}
                            case M.H2{}:
                              match det:
                                case True{}:
                                  {==}
                                case False{}:
                                  {==}
                        case False{}:
                          {==}
                case False{}:
                  {==}
        case M.G2{+a, +b}:
          match a:
            case M.NonFin{}:
              match b:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.Half{}:
              match b:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.One{}:
              match b:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  match test:
                    case True{}:
                      match cal:
                        case True{}:
                          {==}
                        case False{}:
                          match sc:
                            case True{}:
                              match h:
                                case M.HNone{}:
                                  match det:
                                    case True{}:
                                      {==}
                                    case False{}:
                                      {==}
                                case M.H1{}:
                                  {==}
                                case M.H2{}:
                                  match det:
                                    case True{}:
                                      {==}
                                    case False{}:
                                      {==}
                            case False{}:
                              {==}
                    case False{}:
                      {==}
            case M.OneHalf{}:
              match b:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.Two{}:
              match b:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
        case M.G3{+a, +b, +c}:
          match a:
            case M.NonFin{}:
              match b:
                case M.NonFin{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Half{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.One{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.OneHalf{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Two{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
            case M.Half{}:
              match b:
                case M.NonFin{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Half{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.One{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.OneHalf{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Two{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
            case M.One{}:
              match b:
                case M.NonFin{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Half{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.One{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.OneHalf{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Two{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
            case M.OneHalf{}:
              match b:
                case M.NonFin{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Half{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.One{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.OneHalf{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Two{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
            case M.Two{}:
              match b:
                case M.NonFin{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Half{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.One{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.OneHalf{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Two{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
    case M.Cfg{}:
      match g:
        case M.G0{}:
          {==}
        case M.G1{+a}:
          match a:
            case M.NonFin{}:
              {==}
            case M.Half{}:
              {==}
            case M.One{}:
              match test:
                case True{}:
                  match cal:
                    case True{}:
                      {==}
                    case False{}:
                      match fg:
                        case True{}:
                          match gt:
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
            case M.OneHalf{}:
              match test:
                case True{}:
                  match cal:
                    case True{}:
                      {==}
                    case False{}:
                      match fg:
                        case True{}:
                          match gt:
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
            case M.Two{}:
              match test:
                case True{}:
                  match cal:
                    case True{}:
                      {==}
                    case False{}:
                      match fg:
                        case True{}:
                          match gt:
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
        case M.G2{+a, +b}:
          match a:
            case M.NonFin{}:
              match b:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.Half{}:
              match b:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.One{}:
              match b:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  match test:
                    case True{}:
                      match cal:
                        case True{}:
                          {==}
                        case False{}:
                          match fg:
                            case True{}:
                              match gt:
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
                case M.Two{}:
                  match test:
                    case True{}:
                      match cal:
                        case True{}:
                          {==}
                        case False{}:
                          match fg:
                            case True{}:
                              match gt:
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
            case M.OneHalf{}:
              match b:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  match test:
                    case True{}:
                      match cal:
                        case True{}:
                          {==}
                        case False{}:
                          match fg:
                            case True{}:
                              match gt:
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
            case M.Two{}:
              match b:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
        case M.G3{+a, +b, +c}:
          match a:
            case M.NonFin{}:
              match b:
                case M.NonFin{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Half{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.One{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.OneHalf{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Two{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
            case M.Half{}:
              match b:
                case M.NonFin{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Half{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.One{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.OneHalf{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Two{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
            case M.One{}:
              match b:
                case M.NonFin{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Half{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.One{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.OneHalf{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      match test:
                        case True{}:
                          match cal:
                            case True{}:
                              {==}
                            case False{}:
                              match fg:
                                case True{}:
                                  match gt:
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
                case M.Two{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
            case M.OneHalf{}:
              match b:
                case M.NonFin{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Half{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.One{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.OneHalf{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Two{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
            case M.Two{}:
              match b:
                case M.NonFin{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Half{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.One{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.OneHalf{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Two{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
    case M.AxOther{}:
      {==}

def Laws.reason_is_first_match(ax, g, test, cal, fg, gt, sc, h, det):
  match ax:
    case M.Nfe{}:
      match g:
        case M.G0{}:
          {==}
        case M.G1{+a}:
          match a:
            case M.NonFin{}:
              {==}
            case M.Half{}:
              {==}
            case M.One{}:
              match test:
                case True{}:
                  match cal:
                    case True{}:
                      {==}
                    case False{}:
                      match sc:
                        case True{}:
                          match h:
                            case M.HNone{}:
                              match det:
                                case True{}:
                                  {==}
                                case False{}:
                                  {==}
                            case M.H1{}:
                              match det:
                                case True{}:
                                  {==}
                                case False{}:
                                  {==}
                            case M.H2{}:
                              match det:
                                case True{}:
                                  {==}
                                case False{}:
                                  {==}
                        case False{}:
                          {==}
                case False{}:
                  {==}
            case M.OneHalf{}:
              {==}
            case M.Two{}:
              match test:
                case True{}:
                  match cal:
                    case True{}:
                      {==}
                    case False{}:
                      match sc:
                        case True{}:
                          match h:
                            case M.HNone{}:
                              match det:
                                case True{}:
                                  {==}
                                case False{}:
                                  {==}
                            case M.H1{}:
                              {==}
                            case M.H2{}:
                              match det:
                                case True{}:
                                  {==}
                                case False{}:
                                  {==}
                        case False{}:
                          {==}
                case False{}:
                  {==}
        case M.G2{+a, +b}:
          match a:
            case M.NonFin{}:
              match b:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.Half{}:
              match b:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.One{}:
              match b:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  match test:
                    case True{}:
                      match cal:
                        case True{}:
                          {==}
                        case False{}:
                          match sc:
                            case True{}:
                              match h:
                                case M.HNone{}:
                                  match det:
                                    case True{}:
                                      {==}
                                    case False{}:
                                      {==}
                                case M.H1{}:
                                  {==}
                                case M.H2{}:
                                  match det:
                                    case True{}:
                                      {==}
                                    case False{}:
                                      {==}
                            case False{}:
                              {==}
                    case False{}:
                      {==}
            case M.OneHalf{}:
              match b:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.Two{}:
              match b:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
        case M.G3{+a, +b, +c}:
          match a:
            case M.NonFin{}:
              match b:
                case M.NonFin{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Half{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.One{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.OneHalf{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Two{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
            case M.Half{}:
              match b:
                case M.NonFin{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Half{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.One{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.OneHalf{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Two{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
            case M.One{}:
              match b:
                case M.NonFin{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Half{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.One{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.OneHalf{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Two{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
            case M.OneHalf{}:
              match b:
                case M.NonFin{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Half{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.One{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.OneHalf{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Two{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
            case M.Two{}:
              match b:
                case M.NonFin{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Half{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.One{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.OneHalf{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Two{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
    case M.Cfg{}:
      match g:
        case M.G0{}:
          {==}
        case M.G1{+a}:
          match a:
            case M.NonFin{}:
              {==}
            case M.Half{}:
              {==}
            case M.One{}:
              match test:
                case True{}:
                  match cal:
                    case True{}:
                      {==}
                    case False{}:
                      match fg:
                        case True{}:
                          match gt:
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
            case M.OneHalf{}:
              match test:
                case True{}:
                  match cal:
                    case True{}:
                      {==}
                    case False{}:
                      match fg:
                        case True{}:
                          match gt:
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
            case M.Two{}:
              match test:
                case True{}:
                  match cal:
                    case True{}:
                      {==}
                    case False{}:
                      match fg:
                        case True{}:
                          match gt:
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
        case M.G2{+a, +b}:
          match a:
            case M.NonFin{}:
              match b:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.Half{}:
              match b:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.One{}:
              match b:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  match test:
                    case True{}:
                      match cal:
                        case True{}:
                          {==}
                        case False{}:
                          match fg:
                            case True{}:
                              match gt:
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
                case M.Two{}:
                  match test:
                    case True{}:
                      match cal:
                        case True{}:
                          {==}
                        case False{}:
                          match fg:
                            case True{}:
                              match gt:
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
            case M.OneHalf{}:
              match b:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  match test:
                    case True{}:
                      match cal:
                        case True{}:
                          {==}
                        case False{}:
                          match fg:
                            case True{}:
                              match gt:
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
            case M.Two{}:
              match b:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
        case M.G3{+a, +b, +c}:
          match a:
            case M.NonFin{}:
              match b:
                case M.NonFin{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Half{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.One{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.OneHalf{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Two{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
            case M.Half{}:
              match b:
                case M.NonFin{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Half{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.One{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.OneHalf{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Two{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
            case M.One{}:
              match b:
                case M.NonFin{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Half{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.One{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.OneHalf{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      match test:
                        case True{}:
                          match cal:
                            case True{}:
                              {==}
                            case False{}:
                              match fg:
                                case True{}:
                                  match gt:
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
                case M.Two{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
            case M.OneHalf{}:
              match b:
                case M.NonFin{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Half{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.One{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.OneHalf{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Two{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
            case M.Two{}:
              match b:
                case M.NonFin{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Half{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.One{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.OneHalf{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Two{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
    case M.AxOther{}:
      {==}

def Laws.admitted_grid_is_valid(ax, g, test, cal, fg, gt, sc, h, det):
  match ax:
    case M.Nfe{}:
      match g:
        case M.G0{}:
          {==}
        case M.G1{+a}:
          match a:
            case M.NonFin{}:
              {==}
            case M.Half{}:
              {==}
            case M.One{}:
              match test:
                case True{}:
                  match cal:
                    case True{}:
                      {==}
                    case False{}:
                      match sc:
                        case True{}:
                          match h:
                            case M.HNone{}:
                              match det:
                                case True{}:
                                  {==}
                                case False{}:
                                  {==}
                            case M.H1{}:
                              match det:
                                case True{}:
                                  {==}
                                case False{}:
                                  {==}
                            case M.H2{}:
                              match det:
                                case True{}:
                                  {==}
                                case False{}:
                                  {==}
                        case False{}:
                          {==}
                case False{}:
                  {==}
            case M.OneHalf{}:
              {==}
            case M.Two{}:
              match test:
                case True{}:
                  match cal:
                    case True{}:
                      {==}
                    case False{}:
                      match sc:
                        case True{}:
                          match h:
                            case M.HNone{}:
                              match det:
                                case True{}:
                                  {==}
                                case False{}:
                                  {==}
                            case M.H1{}:
                              {==}
                            case M.H2{}:
                              match det:
                                case True{}:
                                  {==}
                                case False{}:
                                  {==}
                        case False{}:
                          {==}
                case False{}:
                  {==}
        case M.G2{+a, +b}:
          match a:
            case M.NonFin{}:
              match b:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.Half{}:
              match b:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.One{}:
              match b:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  match test:
                    case True{}:
                      match cal:
                        case True{}:
                          {==}
                        case False{}:
                          match sc:
                            case True{}:
                              match h:
                                case M.HNone{}:
                                  match det:
                                    case True{}:
                                      {==}
                                    case False{}:
                                      {==}
                                case M.H1{}:
                                  {==}
                                case M.H2{}:
                                  match det:
                                    case True{}:
                                      {==}
                                    case False{}:
                                      {==}
                            case False{}:
                              {==}
                    case False{}:
                      {==}
            case M.OneHalf{}:
              match b:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.Two{}:
              match b:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
        case M.G3{+a, +b, +c}:
          match a:
            case M.NonFin{}:
              match b:
                case M.NonFin{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Half{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.One{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.OneHalf{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Two{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
            case M.Half{}:
              match b:
                case M.NonFin{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Half{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.One{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.OneHalf{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Two{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
            case M.One{}:
              match b:
                case M.NonFin{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Half{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.One{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.OneHalf{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Two{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
            case M.OneHalf{}:
              match b:
                case M.NonFin{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Half{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.One{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.OneHalf{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Two{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
            case M.Two{}:
              match b:
                case M.NonFin{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Half{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.One{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.OneHalf{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Two{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
    case M.Cfg{}:
      match g:
        case M.G0{}:
          {==}
        case M.G1{+a}:
          match a:
            case M.NonFin{}:
              {==}
            case M.Half{}:
              {==}
            case M.One{}:
              match test:
                case True{}:
                  match cal:
                    case True{}:
                      {==}
                    case False{}:
                      match fg:
                        case True{}:
                          match gt:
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
            case M.OneHalf{}:
              match test:
                case True{}:
                  match cal:
                    case True{}:
                      {==}
                    case False{}:
                      match fg:
                        case True{}:
                          match gt:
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
            case M.Two{}:
              match test:
                case True{}:
                  match cal:
                    case True{}:
                      {==}
                    case False{}:
                      match fg:
                        case True{}:
                          match gt:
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
        case M.G2{+a, +b}:
          match a:
            case M.NonFin{}:
              match b:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.Half{}:
              match b:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.One{}:
              match b:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  match test:
                    case True{}:
                      match cal:
                        case True{}:
                          {==}
                        case False{}:
                          match fg:
                            case True{}:
                              match gt:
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
                case M.Two{}:
                  match test:
                    case True{}:
                      match cal:
                        case True{}:
                          {==}
                        case False{}:
                          match fg:
                            case True{}:
                              match gt:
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
            case M.OneHalf{}:
              match b:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  match test:
                    case True{}:
                      match cal:
                        case True{}:
                          {==}
                        case False{}:
                          match fg:
                            case True{}:
                              match gt:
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
            case M.Two{}:
              match b:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
        case M.G3{+a, +b, +c}:
          match a:
            case M.NonFin{}:
              match b:
                case M.NonFin{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Half{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.One{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.OneHalf{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Two{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
            case M.Half{}:
              match b:
                case M.NonFin{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Half{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.One{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.OneHalf{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Two{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
            case M.One{}:
              match b:
                case M.NonFin{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Half{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.One{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.OneHalf{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      match test:
                        case True{}:
                          match cal:
                            case True{}:
                              {==}
                            case False{}:
                              match fg:
                                case True{}:
                                  match gt:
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
                case M.Two{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
            case M.OneHalf{}:
              match b:
                case M.NonFin{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Half{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.One{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.OneHalf{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Two{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
            case M.Two{}:
              match b:
                case M.NonFin{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Half{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.One{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.OneHalf{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Two{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
    case M.AxOther{}:
      {==}

def Laws.unknown_axis_refuses(g, test, cal, fg, gt, sc, h, det):
  {==}

def Laws.no_test_set_refuses(ax, g, cal, fg, gt, sc, h, det):
  match ax:
    case M.Nfe{}:
      match g:
        case M.G0{}:
          {==}
        case M.G1{+a}:
          match a:
            case M.NonFin{}:
              {==}
            case M.Half{}:
              {==}
            case M.One{}:
              {==}
            case M.OneHalf{}:
              {==}
            case M.Two{}:
              {==}
        case M.G2{+a, +b}:
          match a:
            case M.NonFin{}:
              match b:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.Half{}:
              match b:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.One{}:
              match b:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.OneHalf{}:
              match b:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.Two{}:
              match b:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
        case M.G3{+a, +b, +c}:
          match a:
            case M.NonFin{}:
              match b:
                case M.NonFin{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Half{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.One{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.OneHalf{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Two{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
            case M.Half{}:
              match b:
                case M.NonFin{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Half{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.One{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.OneHalf{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Two{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
            case M.One{}:
              match b:
                case M.NonFin{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Half{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.One{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.OneHalf{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Two{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
            case M.OneHalf{}:
              match b:
                case M.NonFin{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Half{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.One{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.OneHalf{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Two{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
            case M.Two{}:
              match b:
                case M.NonFin{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Half{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.One{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.OneHalf{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Two{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
    case M.Cfg{}:
      match g:
        case M.G0{}:
          {==}
        case M.G1{+a}:
          match a:
            case M.NonFin{}:
              {==}
            case M.Half{}:
              {==}
            case M.One{}:
              {==}
            case M.OneHalf{}:
              {==}
            case M.Two{}:
              {==}
        case M.G2{+a, +b}:
          match a:
            case M.NonFin{}:
              match b:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.Half{}:
              match b:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.One{}:
              match b:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.OneHalf{}:
              match b:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.Two{}:
              match b:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
        case M.G3{+a, +b, +c}:
          match a:
            case M.NonFin{}:
              match b:
                case M.NonFin{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Half{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.One{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.OneHalf{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Two{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
            case M.Half{}:
              match b:
                case M.NonFin{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Half{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.One{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.OneHalf{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Two{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
            case M.One{}:
              match b:
                case M.NonFin{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Half{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.One{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.OneHalf{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Two{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
            case M.OneHalf{}:
              match b:
                case M.NonFin{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Half{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.One{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.OneHalf{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Two{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
            case M.Two{}:
              match b:
                case M.NonFin{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Half{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.One{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.OneHalf{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Two{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
    case M.AxOther{}:
      {==}

def Laws.calibration_owns_test_refuses(ax, g, test, fg, gt, sc, h, det):
  match ax:
    case M.Nfe{}:
      match g:
        case M.G0{}:
          {==}
        case M.G1{+a}:
          match a:
            case M.NonFin{}:
              {==}
            case M.Half{}:
              {==}
            case M.One{}:
              match test:
                case True{}:
                  {==}
                case False{}:
                  {==}
            case M.OneHalf{}:
              {==}
            case M.Two{}:
              match test:
                case True{}:
                  {==}
                case False{}:
                  {==}
        case M.G2{+a, +b}:
          match a:
            case M.NonFin{}:
              match b:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.Half{}:
              match b:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.One{}:
              match b:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  match test:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
            case M.OneHalf{}:
              match b:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.Two{}:
              match b:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
        case M.G3{+a, +b, +c}:
          match a:
            case M.NonFin{}:
              match b:
                case M.NonFin{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Half{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.One{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.OneHalf{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Two{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
            case M.Half{}:
              match b:
                case M.NonFin{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Half{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.One{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.OneHalf{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Two{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
            case M.One{}:
              match b:
                case M.NonFin{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Half{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.One{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.OneHalf{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Two{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
            case M.OneHalf{}:
              match b:
                case M.NonFin{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Half{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.One{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.OneHalf{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Two{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
            case M.Two{}:
              match b:
                case M.NonFin{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Half{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.One{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.OneHalf{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Two{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
    case M.Cfg{}:
      match g:
        case M.G0{}:
          {==}
        case M.G1{+a}:
          match a:
            case M.NonFin{}:
              {==}
            case M.Half{}:
              {==}
            case M.One{}:
              match test:
                case True{}:
                  {==}
                case False{}:
                  {==}
            case M.OneHalf{}:
              match test:
                case True{}:
                  {==}
                case False{}:
                  {==}
            case M.Two{}:
              match test:
                case True{}:
                  {==}
                case False{}:
                  {==}
        case M.G2{+a, +b}:
          match a:
            case M.NonFin{}:
              match b:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.Half{}:
              match b:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.One{}:
              match b:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  match test:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
                case M.Two{}:
                  match test:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
            case M.OneHalf{}:
              match b:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  match test:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
            case M.Two{}:
              match b:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
        case M.G3{+a, +b, +c}:
          match a:
            case M.NonFin{}:
              match b:
                case M.NonFin{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Half{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.One{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.OneHalf{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Two{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
            case M.Half{}:
              match b:
                case M.NonFin{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Half{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.One{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.OneHalf{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Two{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
            case M.One{}:
              match b:
                case M.NonFin{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Half{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.One{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.OneHalf{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      match test:
                        case True{}:
                          {==}
                        case False{}:
                          {==}
                case M.Two{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
            case M.OneHalf{}:
              match b:
                case M.NonFin{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Half{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.One{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.OneHalf{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Two{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
            case M.Two{}:
              match b:
                case M.NonFin{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Half{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.One{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.OneHalf{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Two{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
    case M.AxOther{}:
      {==}

def Laws.cfg_needs_field_guidance(g, test, cal, gt, sc, h, det):
  match g:
    case M.G0{}:
      {==}
    case M.G1{+a}:
      match a:
        case M.NonFin{}:
          {==}
        case M.Half{}:
          {==}
        case M.One{}:
          match test:
            case True{}:
              match cal:
                case True{}:
                  {==}
                case False{}:
                  {==}
            case False{}:
              {==}
        case M.OneHalf{}:
          match test:
            case True{}:
              match cal:
                case True{}:
                  {==}
                case False{}:
                  {==}
            case False{}:
              {==}
        case M.Two{}:
          match test:
            case True{}:
              match cal:
                case True{}:
                  {==}
                case False{}:
                  {==}
            case False{}:
              {==}
    case M.G2{+a, +b}:
      match a:
        case M.NonFin{}:
          match b:
            case M.NonFin{}:
              {==}
            case M.Half{}:
              {==}
            case M.One{}:
              {==}
            case M.OneHalf{}:
              {==}
            case M.Two{}:
              {==}
        case M.Half{}:
          match b:
            case M.NonFin{}:
              {==}
            case M.Half{}:
              {==}
            case M.One{}:
              {==}
            case M.OneHalf{}:
              {==}
            case M.Two{}:
              {==}
        case M.One{}:
          match b:
            case M.NonFin{}:
              {==}
            case M.Half{}:
              {==}
            case M.One{}:
              {==}
            case M.OneHalf{}:
              match test:
                case True{}:
                  match cal:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
                case False{}:
                  {==}
            case M.Two{}:
              match test:
                case True{}:
                  match cal:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
                case False{}:
                  {==}
        case M.OneHalf{}:
          match b:
            case M.NonFin{}:
              {==}
            case M.Half{}:
              {==}
            case M.One{}:
              {==}
            case M.OneHalf{}:
              {==}
            case M.Two{}:
              match test:
                case True{}:
                  match cal:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
                case False{}:
                  {==}
        case M.Two{}:
          match b:
            case M.NonFin{}:
              {==}
            case M.Half{}:
              {==}
            case M.One{}:
              {==}
            case M.OneHalf{}:
              {==}
            case M.Two{}:
              {==}
    case M.G3{+a, +b, +c}:
      match a:
        case M.NonFin{}:
          match b:
            case M.NonFin{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.Half{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.One{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.OneHalf{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.Two{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
        case M.Half{}:
          match b:
            case M.NonFin{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.Half{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.One{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.OneHalf{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.Two{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
        case M.One{}:
          match b:
            case M.NonFin{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.Half{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.One{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.OneHalf{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  match test:
                    case True{}:
                      match cal:
                        case True{}:
                          {==}
                        case False{}:
                          {==}
                    case False{}:
                      {==}
            case M.Two{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
        case M.OneHalf{}:
          match b:
            case M.NonFin{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.Half{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.One{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.OneHalf{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.Two{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
        case M.Two{}:
          match b:
            case M.NonFin{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.Half{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.One{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.OneHalf{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.Two{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}

def Laws.cfg_needs_trained_null_path(g, test, cal, fg, sc, h, det):
  match g:
    case M.G0{}:
      {==}
    case M.G1{+a}:
      match a:
        case M.NonFin{}:
          {==}
        case M.Half{}:
          {==}
        case M.One{}:
          match test:
            case True{}:
              match cal:
                case True{}:
                  {==}
                case False{}:
                  match fg:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
            case False{}:
              {==}
        case M.OneHalf{}:
          match test:
            case True{}:
              match cal:
                case True{}:
                  {==}
                case False{}:
                  match fg:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
            case False{}:
              {==}
        case M.Two{}:
          match test:
            case True{}:
              match cal:
                case True{}:
                  {==}
                case False{}:
                  match fg:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
            case False{}:
              {==}
    case M.G2{+a, +b}:
      match a:
        case M.NonFin{}:
          match b:
            case M.NonFin{}:
              {==}
            case M.Half{}:
              {==}
            case M.One{}:
              {==}
            case M.OneHalf{}:
              {==}
            case M.Two{}:
              {==}
        case M.Half{}:
          match b:
            case M.NonFin{}:
              {==}
            case M.Half{}:
              {==}
            case M.One{}:
              {==}
            case M.OneHalf{}:
              {==}
            case M.Two{}:
              {==}
        case M.One{}:
          match b:
            case M.NonFin{}:
              {==}
            case M.Half{}:
              {==}
            case M.One{}:
              {==}
            case M.OneHalf{}:
              match test:
                case True{}:
                  match cal:
                    case True{}:
                      {==}
                    case False{}:
                      match fg:
                        case True{}:
                          {==}
                        case False{}:
                          {==}
                case False{}:
                  {==}
            case M.Two{}:
              match test:
                case True{}:
                  match cal:
                    case True{}:
                      {==}
                    case False{}:
                      match fg:
                        case True{}:
                          {==}
                        case False{}:
                          {==}
                case False{}:
                  {==}
        case M.OneHalf{}:
          match b:
            case M.NonFin{}:
              {==}
            case M.Half{}:
              {==}
            case M.One{}:
              {==}
            case M.OneHalf{}:
              {==}
            case M.Two{}:
              match test:
                case True{}:
                  match cal:
                    case True{}:
                      {==}
                    case False{}:
                      match fg:
                        case True{}:
                          {==}
                        case False{}:
                          {==}
                case False{}:
                  {==}
        case M.Two{}:
          match b:
            case M.NonFin{}:
              {==}
            case M.Half{}:
              {==}
            case M.One{}:
              {==}
            case M.OneHalf{}:
              {==}
            case M.Two{}:
              {==}
    case M.G3{+a, +b, +c}:
      match a:
        case M.NonFin{}:
          match b:
            case M.NonFin{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.Half{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.One{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.OneHalf{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.Two{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
        case M.Half{}:
          match b:
            case M.NonFin{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.Half{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.One{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.OneHalf{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.Two{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
        case M.One{}:
          match b:
            case M.NonFin{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.Half{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.One{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.OneHalf{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  match test:
                    case True{}:
                      match cal:
                        case True{}:
                          {==}
                        case False{}:
                          match fg:
                            case True{}:
                              {==}
                            case False{}:
                              {==}
                    case False{}:
                      {==}
            case M.Two{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
        case M.OneHalf{}:
          match b:
            case M.NonFin{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.Half{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.One{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.OneHalf{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.Two{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
        case M.Two{}:
          match b:
            case M.NonFin{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.Half{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.One{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.OneHalf{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.Two{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}

def Laws.nfe_needs_step_consumer(g, test, cal, fg, gt, h, det):
  match g:
    case M.G0{}:
      {==}
    case M.G1{+a}:
      match a:
        case M.NonFin{}:
          {==}
        case M.Half{}:
          {==}
        case M.One{}:
          match test:
            case True{}:
              match cal:
                case True{}:
                  {==}
                case False{}:
                  {==}
            case False{}:
              {==}
        case M.OneHalf{}:
          {==}
        case M.Two{}:
          match test:
            case True{}:
              match cal:
                case True{}:
                  {==}
                case False{}:
                  {==}
            case False{}:
              {==}
    case M.G2{+a, +b}:
      match a:
        case M.NonFin{}:
          match b:
            case M.NonFin{}:
              {==}
            case M.Half{}:
              {==}
            case M.One{}:
              {==}
            case M.OneHalf{}:
              {==}
            case M.Two{}:
              {==}
        case M.Half{}:
          match b:
            case M.NonFin{}:
              {==}
            case M.Half{}:
              {==}
            case M.One{}:
              {==}
            case M.OneHalf{}:
              {==}
            case M.Two{}:
              {==}
        case M.One{}:
          match b:
            case M.NonFin{}:
              {==}
            case M.Half{}:
              {==}
            case M.One{}:
              {==}
            case M.OneHalf{}:
              {==}
            case M.Two{}:
              match test:
                case True{}:
                  match cal:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
                case False{}:
                  {==}
        case M.OneHalf{}:
          match b:
            case M.NonFin{}:
              {==}
            case M.Half{}:
              {==}
            case M.One{}:
              {==}
            case M.OneHalf{}:
              {==}
            case M.Two{}:
              {==}
        case M.Two{}:
          match b:
            case M.NonFin{}:
              {==}
            case M.Half{}:
              {==}
            case M.One{}:
              {==}
            case M.OneHalf{}:
              {==}
            case M.Two{}:
              {==}
    case M.G3{+a, +b, +c}:
      match a:
        case M.NonFin{}:
          match b:
            case M.NonFin{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.Half{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.One{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.OneHalf{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.Two{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
        case M.Half{}:
          match b:
            case M.NonFin{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.Half{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.One{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.OneHalf{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.Two{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
        case M.One{}:
          match b:
            case M.NonFin{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.Half{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.One{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.OneHalf{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.Two{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
        case M.OneHalf{}:
          match b:
            case M.NonFin{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.Half{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.One{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.OneHalf{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.Two{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
        case M.Two{}:
          match b:
            case M.NonFin{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.Half{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.One{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.OneHalf{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.Two{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}

def Laws.nfe_within_horizon(g, test, cal, fg, gt, sc, h, det):
  match g:
    case M.G0{}:
      {==}
    case M.G1{+a}:
      match a:
        case M.NonFin{}:
          {==}
        case M.Half{}:
          {==}
        case M.One{}:
          match test:
            case True{}:
              match cal:
                case True{}:
                  {==}
                case False{}:
                  match sc:
                    case True{}:
                      match h:
                        case M.HNone{}:
                          match det:
                            case True{}:
                              {==}
                            case False{}:
                              {==}
                        case M.H1{}:
                          match det:
                            case True{}:
                              {==}
                            case False{}:
                              {==}
                        case M.H2{}:
                          match det:
                            case True{}:
                              {==}
                            case False{}:
                              {==}
                    case False{}:
                      {==}
            case False{}:
              {==}
        case M.OneHalf{}:
          {==}
        case M.Two{}:
          match test:
            case True{}:
              match cal:
                case True{}:
                  {==}
                case False{}:
                  match sc:
                    case True{}:
                      match h:
                        case M.HNone{}:
                          match det:
                            case True{}:
                              {==}
                            case False{}:
                              {==}
                        case M.H1{}:
                          {==}
                        case M.H2{}:
                          match det:
                            case True{}:
                              {==}
                            case False{}:
                              {==}
                    case False{}:
                      {==}
            case False{}:
              {==}
    case M.G2{+a, +b}:
      match a:
        case M.NonFin{}:
          match b:
            case M.NonFin{}:
              {==}
            case M.Half{}:
              {==}
            case M.One{}:
              {==}
            case M.OneHalf{}:
              {==}
            case M.Two{}:
              {==}
        case M.Half{}:
          match b:
            case M.NonFin{}:
              {==}
            case M.Half{}:
              {==}
            case M.One{}:
              {==}
            case M.OneHalf{}:
              {==}
            case M.Two{}:
              {==}
        case M.One{}:
          match b:
            case M.NonFin{}:
              {==}
            case M.Half{}:
              {==}
            case M.One{}:
              {==}
            case M.OneHalf{}:
              {==}
            case M.Two{}:
              match test:
                case True{}:
                  match cal:
                    case True{}:
                      {==}
                    case False{}:
                      match sc:
                        case True{}:
                          match h:
                            case M.HNone{}:
                              match det:
                                case True{}:
                                  {==}
                                case False{}:
                                  {==}
                            case M.H1{}:
                              {==}
                            case M.H2{}:
                              match det:
                                case True{}:
                                  {==}
                                case False{}:
                                  {==}
                        case False{}:
                          {==}
                case False{}:
                  {==}
        case M.OneHalf{}:
          match b:
            case M.NonFin{}:
              {==}
            case M.Half{}:
              {==}
            case M.One{}:
              {==}
            case M.OneHalf{}:
              {==}
            case M.Two{}:
              {==}
        case M.Two{}:
          match b:
            case M.NonFin{}:
              {==}
            case M.Half{}:
              {==}
            case M.One{}:
              {==}
            case M.OneHalf{}:
              {==}
            case M.Two{}:
              {==}
    case M.G3{+a, +b, +c}:
      match a:
        case M.NonFin{}:
          match b:
            case M.NonFin{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.Half{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.One{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.OneHalf{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.Two{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
        case M.Half{}:
          match b:
            case M.NonFin{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.Half{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.One{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.OneHalf{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.Two{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
        case M.One{}:
          match b:
            case M.NonFin{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.Half{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.One{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.OneHalf{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.Two{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
        case M.OneHalf{}:
          match b:
            case M.NonFin{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.Half{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.One{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.OneHalf{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.Two{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
        case M.Two{}:
          match b:
            case M.NonFin{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.Half{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.One{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.OneHalf{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.Two{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}

def Laws.nfe_values_integral(g, test, cal, fg, gt, sc, h, det):
  match g:
    case M.G0{}:
      {==}
    case M.G1{+a}:
      match a:
        case M.NonFin{}:
          {==}
        case M.Half{}:
          {==}
        case M.One{}:
          match test:
            case True{}:
              match cal:
                case True{}:
                  {==}
                case False{}:
                  match sc:
                    case True{}:
                      match h:
                        case M.HNone{}:
                          match det:
                            case True{}:
                              {==}
                            case False{}:
                              {==}
                        case M.H1{}:
                          match det:
                            case True{}:
                              {==}
                            case False{}:
                              {==}
                        case M.H2{}:
                          match det:
                            case True{}:
                              {==}
                            case False{}:
                              {==}
                    case False{}:
                      {==}
            case False{}:
              {==}
        case M.OneHalf{}:
          {==}
        case M.Two{}:
          match test:
            case True{}:
              match cal:
                case True{}:
                  {==}
                case False{}:
                  match sc:
                    case True{}:
                      match h:
                        case M.HNone{}:
                          match det:
                            case True{}:
                              {==}
                            case False{}:
                              {==}
                        case M.H1{}:
                          {==}
                        case M.H2{}:
                          match det:
                            case True{}:
                              {==}
                            case False{}:
                              {==}
                    case False{}:
                      {==}
            case False{}:
              {==}
    case M.G2{+a, +b}:
      match a:
        case M.NonFin{}:
          match b:
            case M.NonFin{}:
              {==}
            case M.Half{}:
              {==}
            case M.One{}:
              {==}
            case M.OneHalf{}:
              {==}
            case M.Two{}:
              {==}
        case M.Half{}:
          match b:
            case M.NonFin{}:
              {==}
            case M.Half{}:
              {==}
            case M.One{}:
              {==}
            case M.OneHalf{}:
              {==}
            case M.Two{}:
              {==}
        case M.One{}:
          match b:
            case M.NonFin{}:
              {==}
            case M.Half{}:
              {==}
            case M.One{}:
              {==}
            case M.OneHalf{}:
              {==}
            case M.Two{}:
              match test:
                case True{}:
                  match cal:
                    case True{}:
                      {==}
                    case False{}:
                      match sc:
                        case True{}:
                          match h:
                            case M.HNone{}:
                              match det:
                                case True{}:
                                  {==}
                                case False{}:
                                  {==}
                            case M.H1{}:
                              {==}
                            case M.H2{}:
                              match det:
                                case True{}:
                                  {==}
                                case False{}:
                                  {==}
                        case False{}:
                          {==}
                case False{}:
                  {==}
        case M.OneHalf{}:
          match b:
            case M.NonFin{}:
              {==}
            case M.Half{}:
              {==}
            case M.One{}:
              {==}
            case M.OneHalf{}:
              {==}
            case M.Two{}:
              {==}
        case M.Two{}:
          match b:
            case M.NonFin{}:
              {==}
            case M.Half{}:
              {==}
            case M.One{}:
              {==}
            case M.OneHalf{}:
              {==}
            case M.Two{}:
              {==}
    case M.G3{+a, +b, +c}:
      match a:
        case M.NonFin{}:
          match b:
            case M.NonFin{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.Half{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.One{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.OneHalf{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.Two{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
        case M.Half{}:
          match b:
            case M.NonFin{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.Half{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.One{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.OneHalf{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.Two{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
        case M.One{}:
          match b:
            case M.NonFin{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.Half{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.One{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.OneHalf{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.Two{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
        case M.OneHalf{}:
          match b:
            case M.NonFin{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.Half{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.One{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.OneHalf{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.Two{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
        case M.Two{}:
          match b:
            case M.NonFin{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.Half{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.One{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.OneHalf{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.Two{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}

def Laws.nondeterministic_refuses(ax, g, test, cal, fg, gt, sc, h):
  match ax:
    case M.Nfe{}:
      match g:
        case M.G0{}:
          {==}
        case M.G1{+a}:
          match a:
            case M.NonFin{}:
              {==}
            case M.Half{}:
              {==}
            case M.One{}:
              match test:
                case True{}:
                  match cal:
                    case True{}:
                      {==}
                    case False{}:
                      match sc:
                        case True{}:
                          match h:
                            case M.HNone{}:
                              {==}
                            case M.H1{}:
                              {==}
                            case M.H2{}:
                              {==}
                        case False{}:
                          {==}
                case False{}:
                  {==}
            case M.OneHalf{}:
              {==}
            case M.Two{}:
              match test:
                case True{}:
                  match cal:
                    case True{}:
                      {==}
                    case False{}:
                      match sc:
                        case True{}:
                          match h:
                            case M.HNone{}:
                              {==}
                            case M.H1{}:
                              {==}
                            case M.H2{}:
                              {==}
                        case False{}:
                          {==}
                case False{}:
                  {==}
        case M.G2{+a, +b}:
          match a:
            case M.NonFin{}:
              match b:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.Half{}:
              match b:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.One{}:
              match b:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  match test:
                    case True{}:
                      match cal:
                        case True{}:
                          {==}
                        case False{}:
                          match sc:
                            case True{}:
                              match h:
                                case M.HNone{}:
                                  {==}
                                case M.H1{}:
                                  {==}
                                case M.H2{}:
                                  {==}
                            case False{}:
                              {==}
                    case False{}:
                      {==}
            case M.OneHalf{}:
              match b:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.Two{}:
              match b:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
        case M.G3{+a, +b, +c}:
          match a:
            case M.NonFin{}:
              match b:
                case M.NonFin{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Half{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.One{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.OneHalf{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Two{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
            case M.Half{}:
              match b:
                case M.NonFin{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Half{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.One{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.OneHalf{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Two{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
            case M.One{}:
              match b:
                case M.NonFin{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Half{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.One{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.OneHalf{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Two{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
            case M.OneHalf{}:
              match b:
                case M.NonFin{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Half{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.One{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.OneHalf{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Two{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
            case M.Two{}:
              match b:
                case M.NonFin{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Half{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.One{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.OneHalf{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Two{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
    case M.Cfg{}:
      match g:
        case M.G0{}:
          {==}
        case M.G1{+a}:
          match a:
            case M.NonFin{}:
              {==}
            case M.Half{}:
              {==}
            case M.One{}:
              match test:
                case True{}:
                  match cal:
                    case True{}:
                      {==}
                    case False{}:
                      match fg:
                        case True{}:
                          match gt:
                            case True{}:
                              {==}
                            case False{}:
                              {==}
                        case False{}:
                          {==}
                case False{}:
                  {==}
            case M.OneHalf{}:
              match test:
                case True{}:
                  match cal:
                    case True{}:
                      {==}
                    case False{}:
                      match fg:
                        case True{}:
                          match gt:
                            case True{}:
                              {==}
                            case False{}:
                              {==}
                        case False{}:
                          {==}
                case False{}:
                  {==}
            case M.Two{}:
              match test:
                case True{}:
                  match cal:
                    case True{}:
                      {==}
                    case False{}:
                      match fg:
                        case True{}:
                          match gt:
                            case True{}:
                              {==}
                            case False{}:
                              {==}
                        case False{}:
                          {==}
                case False{}:
                  {==}
        case M.G2{+a, +b}:
          match a:
            case M.NonFin{}:
              match b:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.Half{}:
              match b:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.One{}:
              match b:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  match test:
                    case True{}:
                      match cal:
                        case True{}:
                          {==}
                        case False{}:
                          match fg:
                            case True{}:
                              match gt:
                                case True{}:
                                  {==}
                                case False{}:
                                  {==}
                            case False{}:
                              {==}
                    case False{}:
                      {==}
                case M.Two{}:
                  match test:
                    case True{}:
                      match cal:
                        case True{}:
                          {==}
                        case False{}:
                          match fg:
                            case True{}:
                              match gt:
                                case True{}:
                                  {==}
                                case False{}:
                                  {==}
                            case False{}:
                              {==}
                    case False{}:
                      {==}
            case M.OneHalf{}:
              match b:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  match test:
                    case True{}:
                      match cal:
                        case True{}:
                          {==}
                        case False{}:
                          match fg:
                            case True{}:
                              match gt:
                                case True{}:
                                  {==}
                                case False{}:
                                  {==}
                            case False{}:
                              {==}
                    case False{}:
                      {==}
            case M.Two{}:
              match b:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
        case M.G3{+a, +b, +c}:
          match a:
            case M.NonFin{}:
              match b:
                case M.NonFin{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Half{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.One{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.OneHalf{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Two{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
            case M.Half{}:
              match b:
                case M.NonFin{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Half{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.One{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.OneHalf{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Two{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
            case M.One{}:
              match b:
                case M.NonFin{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Half{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.One{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.OneHalf{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      match test:
                        case True{}:
                          match cal:
                            case True{}:
                              {==}
                            case False{}:
                              match fg:
                                case True{}:
                                  match gt:
                                    case True{}:
                                      {==}
                                    case False{}:
                                      {==}
                                case False{}:
                                  {==}
                        case False{}:
                          {==}
                case M.Two{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
            case M.OneHalf{}:
              match b:
                case M.NonFin{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Half{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.One{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.OneHalf{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Two{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
            case M.Two{}:
              match b:
                case M.NonFin{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Half{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.One{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.OneHalf{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Two{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
    case M.AxOther{}:
      {==}

def Laws.nfe_ignores_guidance(g, test, cal, fg, gt, sc, h, det):
  match g:
    case M.G0{}:
      {==}
    case M.G1{+a}:
      match a:
        case M.NonFin{}:
          {==}
        case M.Half{}:
          {==}
        case M.One{}:
          match test:
            case True{}:
              match cal:
                case True{}:
                  {==}
                case False{}:
                  match sc:
                    case True{}:
                      match h:
                        case M.HNone{}:
                          match det:
                            case True{}:
                              {==}
                            case False{}:
                              {==}
                        case M.H1{}:
                          match det:
                            case True{}:
                              {==}
                            case False{}:
                              {==}
                        case M.H2{}:
                          match det:
                            case True{}:
                              {==}
                            case False{}:
                              {==}
                    case False{}:
                      {==}
            case False{}:
              {==}
        case M.OneHalf{}:
          {==}
        case M.Two{}:
          match test:
            case True{}:
              match cal:
                case True{}:
                  {==}
                case False{}:
                  match sc:
                    case True{}:
                      match h:
                        case M.HNone{}:
                          match det:
                            case True{}:
                              {==}
                            case False{}:
                              {==}
                        case M.H1{}:
                          {==}
                        case M.H2{}:
                          match det:
                            case True{}:
                              {==}
                            case False{}:
                              {==}
                    case False{}:
                      {==}
            case False{}:
              {==}
    case M.G2{+a, +b}:
      match a:
        case M.NonFin{}:
          match b:
            case M.NonFin{}:
              {==}
            case M.Half{}:
              {==}
            case M.One{}:
              {==}
            case M.OneHalf{}:
              {==}
            case M.Two{}:
              {==}
        case M.Half{}:
          match b:
            case M.NonFin{}:
              {==}
            case M.Half{}:
              {==}
            case M.One{}:
              {==}
            case M.OneHalf{}:
              {==}
            case M.Two{}:
              {==}
        case M.One{}:
          match b:
            case M.NonFin{}:
              {==}
            case M.Half{}:
              {==}
            case M.One{}:
              {==}
            case M.OneHalf{}:
              {==}
            case M.Two{}:
              match test:
                case True{}:
                  match cal:
                    case True{}:
                      {==}
                    case False{}:
                      match sc:
                        case True{}:
                          match h:
                            case M.HNone{}:
                              match det:
                                case True{}:
                                  {==}
                                case False{}:
                                  {==}
                            case M.H1{}:
                              {==}
                            case M.H2{}:
                              match det:
                                case True{}:
                                  {==}
                                case False{}:
                                  {==}
                        case False{}:
                          {==}
                case False{}:
                  {==}
        case M.OneHalf{}:
          match b:
            case M.NonFin{}:
              {==}
            case M.Half{}:
              {==}
            case M.One{}:
              {==}
            case M.OneHalf{}:
              {==}
            case M.Two{}:
              {==}
        case M.Two{}:
          match b:
            case M.NonFin{}:
              {==}
            case M.Half{}:
              {==}
            case M.One{}:
              {==}
            case M.OneHalf{}:
              {==}
            case M.Two{}:
              {==}
    case M.G3{+a, +b, +c}:
      match a:
        case M.NonFin{}:
          match b:
            case M.NonFin{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.Half{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.One{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.OneHalf{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.Two{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
        case M.Half{}:
          match b:
            case M.NonFin{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.Half{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.One{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.OneHalf{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.Two{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
        case M.One{}:
          match b:
            case M.NonFin{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.Half{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.One{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.OneHalf{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.Two{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
        case M.OneHalf{}:
          match b:
            case M.NonFin{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.Half{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.One{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.OneHalf{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.Two{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
        case M.Two{}:
          match b:
            case M.NonFin{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.Half{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.One{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.OneHalf{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.Two{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}

def Laws.cfg_ignores_steps(g, test, cal, fg, gt, sc, h, det):
  match g:
    case M.G0{}:
      {==}
    case M.G1{+a}:
      match a:
        case M.NonFin{}:
          {==}
        case M.Half{}:
          {==}
        case M.One{}:
          match test:
            case True{}:
              match cal:
                case True{}:
                  {==}
                case False{}:
                  match fg:
                    case True{}:
                      match gt:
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
        case M.OneHalf{}:
          match test:
            case True{}:
              match cal:
                case True{}:
                  {==}
                case False{}:
                  match fg:
                    case True{}:
                      match gt:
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
        case M.Two{}:
          match test:
            case True{}:
              match cal:
                case True{}:
                  {==}
                case False{}:
                  match fg:
                    case True{}:
                      match gt:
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
    case M.G2{+a, +b}:
      match a:
        case M.NonFin{}:
          match b:
            case M.NonFin{}:
              {==}
            case M.Half{}:
              {==}
            case M.One{}:
              {==}
            case M.OneHalf{}:
              {==}
            case M.Two{}:
              {==}
        case M.Half{}:
          match b:
            case M.NonFin{}:
              {==}
            case M.Half{}:
              {==}
            case M.One{}:
              {==}
            case M.OneHalf{}:
              {==}
            case M.Two{}:
              {==}
        case M.One{}:
          match b:
            case M.NonFin{}:
              {==}
            case M.Half{}:
              {==}
            case M.One{}:
              {==}
            case M.OneHalf{}:
              match test:
                case True{}:
                  match cal:
                    case True{}:
                      {==}
                    case False{}:
                      match fg:
                        case True{}:
                          match gt:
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
            case M.Two{}:
              match test:
                case True{}:
                  match cal:
                    case True{}:
                      {==}
                    case False{}:
                      match fg:
                        case True{}:
                          match gt:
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
        case M.OneHalf{}:
          match b:
            case M.NonFin{}:
              {==}
            case M.Half{}:
              {==}
            case M.One{}:
              {==}
            case M.OneHalf{}:
              {==}
            case M.Two{}:
              match test:
                case True{}:
                  match cal:
                    case True{}:
                      {==}
                    case False{}:
                      match fg:
                        case True{}:
                          match gt:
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
        case M.Two{}:
          match b:
            case M.NonFin{}:
              {==}
            case M.Half{}:
              {==}
            case M.One{}:
              {==}
            case M.OneHalf{}:
              {==}
            case M.Two{}:
              {==}
    case M.G3{+a, +b, +c}:
      match a:
        case M.NonFin{}:
          match b:
            case M.NonFin{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.Half{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.One{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.OneHalf{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.Two{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
        case M.Half{}:
          match b:
            case M.NonFin{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.Half{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.One{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.OneHalf{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.Two{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
        case M.One{}:
          match b:
            case M.NonFin{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.Half{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.One{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.OneHalf{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  match test:
                    case True{}:
                      match cal:
                        case True{}:
                          {==}
                        case False{}:
                          match fg:
                            case True{}:
                              match gt:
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
            case M.Two{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
        case M.OneHalf{}:
          match b:
            case M.NonFin{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.Half{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.One{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.OneHalf{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.Two{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
        case M.Two{}:
          match b:
            case M.NonFin{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.Half{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.One{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.OneHalf{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.Two{}:
              match c:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}

def Laws.model_is_spec(ax, g, test, cal, fg, gt, sc, h, det):
  match ax:
    case M.Nfe{}:
      match g:
        case M.G0{}:
          {==}
        case M.G1{+a}:
          match a:
            case M.NonFin{}:
              {==}
            case M.Half{}:
              {==}
            case M.One{}:
              match test:
                case True{}:
                  match cal:
                    case True{}:
                      {==}
                    case False{}:
                      match sc:
                        case True{}:
                          match h:
                            case M.HNone{}:
                              match det:
                                case True{}:
                                  {==}
                                case False{}:
                                  {==}
                            case M.H1{}:
                              match det:
                                case True{}:
                                  {==}
                                case False{}:
                                  {==}
                            case M.H2{}:
                              match det:
                                case True{}:
                                  {==}
                                case False{}:
                                  {==}
                        case False{}:
                          {==}
                case False{}:
                  {==}
            case M.OneHalf{}:
              {==}
            case M.Two{}:
              match test:
                case True{}:
                  match cal:
                    case True{}:
                      {==}
                    case False{}:
                      match sc:
                        case True{}:
                          match h:
                            case M.HNone{}:
                              match det:
                                case True{}:
                                  {==}
                                case False{}:
                                  {==}
                            case M.H1{}:
                              {==}
                            case M.H2{}:
                              match det:
                                case True{}:
                                  {==}
                                case False{}:
                                  {==}
                        case False{}:
                          {==}
                case False{}:
                  {==}
        case M.G2{+a, +b}:
          match a:
            case M.NonFin{}:
              match b:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.Half{}:
              match b:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.One{}:
              match b:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  match test:
                    case True{}:
                      match cal:
                        case True{}:
                          {==}
                        case False{}:
                          match sc:
                            case True{}:
                              match h:
                                case M.HNone{}:
                                  match det:
                                    case True{}:
                                      {==}
                                    case False{}:
                                      {==}
                                case M.H1{}:
                                  {==}
                                case M.H2{}:
                                  match det:
                                    case True{}:
                                      {==}
                                    case False{}:
                                      {==}
                            case False{}:
                              {==}
                    case False{}:
                      {==}
            case M.OneHalf{}:
              match b:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.Two{}:
              match b:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
        case M.G3{+a, +b, +c}:
          match a:
            case M.NonFin{}:
              match b:
                case M.NonFin{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Half{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.One{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.OneHalf{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Two{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
            case M.Half{}:
              match b:
                case M.NonFin{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Half{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.One{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.OneHalf{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Two{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
            case M.One{}:
              match b:
                case M.NonFin{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Half{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.One{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.OneHalf{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Two{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
            case M.OneHalf{}:
              match b:
                case M.NonFin{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Half{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.One{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.OneHalf{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Two{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
            case M.Two{}:
              match b:
                case M.NonFin{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Half{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.One{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.OneHalf{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Two{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
    case M.Cfg{}:
      match g:
        case M.G0{}:
          {==}
        case M.G1{+a}:
          match a:
            case M.NonFin{}:
              {==}
            case M.Half{}:
              {==}
            case M.One{}:
              match test:
                case True{}:
                  match cal:
                    case True{}:
                      {==}
                    case False{}:
                      match fg:
                        case True{}:
                          match gt:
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
            case M.OneHalf{}:
              match test:
                case True{}:
                  match cal:
                    case True{}:
                      {==}
                    case False{}:
                      match fg:
                        case True{}:
                          match gt:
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
            case M.Two{}:
              match test:
                case True{}:
                  match cal:
                    case True{}:
                      {==}
                    case False{}:
                      match fg:
                        case True{}:
                          match gt:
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
        case M.G2{+a, +b}:
          match a:
            case M.NonFin{}:
              match b:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.Half{}:
              match b:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
            case M.One{}:
              match b:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  match test:
                    case True{}:
                      match cal:
                        case True{}:
                          {==}
                        case False{}:
                          match fg:
                            case True{}:
                              match gt:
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
                case M.Two{}:
                  match test:
                    case True{}:
                      match cal:
                        case True{}:
                          {==}
                        case False{}:
                          match fg:
                            case True{}:
                              match gt:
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
            case M.OneHalf{}:
              match b:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  match test:
                    case True{}:
                      match cal:
                        case True{}:
                          {==}
                        case False{}:
                          match fg:
                            case True{}:
                              match gt:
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
            case M.Two{}:
              match b:
                case M.NonFin{}:
                  {==}
                case M.Half{}:
                  {==}
                case M.One{}:
                  {==}
                case M.OneHalf{}:
                  {==}
                case M.Two{}:
                  {==}
        case M.G3{+a, +b, +c}:
          match a:
            case M.NonFin{}:
              match b:
                case M.NonFin{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Half{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.One{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.OneHalf{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Two{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
            case M.Half{}:
              match b:
                case M.NonFin{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Half{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.One{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.OneHalf{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Two{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
            case M.One{}:
              match b:
                case M.NonFin{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Half{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.One{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.OneHalf{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      match test:
                        case True{}:
                          match cal:
                            case True{}:
                              {==}
                            case False{}:
                              match fg:
                                case True{}:
                                  match gt:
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
                case M.Two{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
            case M.OneHalf{}:
              match b:
                case M.NonFin{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Half{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.One{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.OneHalf{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Two{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
            case M.Two{}:
              match b:
                case M.NonFin{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Half{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.One{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.OneHalf{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
                case M.Two{}:
                  match c:
                    case M.NonFin{}:
                      {==}
                    case M.Half{}:
                      {==}
                    case M.One{}:
                      {==}
                    case M.OneHalf{}:
                      {==}
                    case M.Two{}:
                      {==}
    case M.AxOther{}:
      {==}
