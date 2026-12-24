import Base
import ./LAWS.bend as Laws
import ./model.bend as M

# Every law ranges over finitely many values. Each proof splits its binders in the
# order the law declares them, and only where the goal does not yet reduce: a
# refusal at world size or at a model-parallel axis closes its branch.

def Laws.admitted_iff_parity_tested(w, tp, pp, cp, sp, sbn, s, sh, co, mc, fp, sg):
  match w:
    case M.WZero{}:
      {==}
    case M.WOne{}:
      match tp:
        case True{}:
          {==}
        case False{}:
          match pp:
            case True{}:
              {==}
            case False{}:
              match cp:
                case True{}:
                  {==}
                case False{}:
                  match sp:
                    case True{}:
                      {==}
                    case False{}:
                      match sbn:
                        case True{}:
                          {==}
                        case False{}:
                          match s:
                            case M.StNone{}:
                              {==}
                            case M.StDp{}:
                              {==}
                            case M.StDdp{}:
                              match sg:
                                case True{}:
                                  {==}
                                case False{}:
                                  {==}
                            case M.StFsdp{}:
                              match sh:
                                case M.ShMissing{}:
                                  {==}
                                case M.ShFull{}:
                                  match co:
                                    case True{}:
                                      {==}
                                    case False{}:
                                      match mc:
                                        case True{}:
                                          {==}
                                        case False{}:
                                          match fp:
                                            case True{}:
                                              {==}
                                            case False{}:
                                              {==}
                                case M.ShGradOp{}:
                                  match co:
                                    case True{}:
                                      {==}
                                    case False{}:
                                      match mc:
                                        case True{}:
                                          {==}
                                        case False{}:
                                          match fp:
                                            case True{}:
                                              {==}
                                            case False{}:
                                              {==}
                                case M.ShNo{}:
                                  match co:
                                    case True{}:
                                      {==}
                                    case False{}:
                                      match mc:
                                        case True{}:
                                          {==}
                                        case False{}:
                                          match fp:
                                            case True{}:
                                              {==}
                                            case False{}:
                                              {==}
                                case M.ShHybrid{}:
                                  {==}
                                case M.ShOther{}:
                                  {==}
                            case M.StDeepspeed{}:
                              {==}
                            case M.StOther{}:
                              {==}
    case M.WMany{}:
      match tp:
        case True{}:
          {==}
        case False{}:
          match pp:
            case True{}:
              {==}
            case False{}:
              match cp:
                case True{}:
                  {==}
                case False{}:
                  match sp:
                    case True{}:
                      {==}
                    case False{}:
                      match sbn:
                        case True{}:
                          {==}
                        case False{}:
                          match s:
                            case M.StNone{}:
                              {==}
                            case M.StDp{}:
                              {==}
                            case M.StDdp{}:
                              match mc:
                                case True{}:
                                  {==}
                                case False{}:
                                  match sg:
                                    case True{}:
                                      {==}
                                    case False{}:
                                      {==}
                            case M.StFsdp{}:
                              match sh:
                                case M.ShMissing{}:
                                  {==}
                                case M.ShFull{}:
                                  match co:
                                    case True{}:
                                      {==}
                                    case False{}:
                                      match mc:
                                        case True{}:
                                          {==}
                                        case False{}:
                                          match fp:
                                            case True{}:
                                              {==}
                                            case False{}:
                                              {==}
                                case M.ShGradOp{}:
                                  match co:
                                    case True{}:
                                      {==}
                                    case False{}:
                                      match mc:
                                        case True{}:
                                          {==}
                                        case False{}:
                                          match fp:
                                            case True{}:
                                              {==}
                                            case False{}:
                                              {==}
                                case M.ShNo{}:
                                  match co:
                                    case True{}:
                                      {==}
                                    case False{}:
                                      match mc:
                                        case True{}:
                                          {==}
                                        case False{}:
                                          match fp:
                                            case True{}:
                                              {==}
                                            case False{}:
                                              {==}
                                case M.ShHybrid{}:
                                  {==}
                                case M.ShOther{}:
                                  {==}
                            case M.StDeepspeed{}:
                              match mc:
                                case True{}:
                                  {==}
                                case False{}:
                                  {==}
                            case M.StOther{}:
                              {==}

def Laws.reason_clear_iff_admissible(w, tp, pp, cp, sp, sbn, s, sh, co, mc, fp, sg):
  match w:
    case M.WZero{}:
      {==}
    case M.WOne{}:
      match tp:
        case True{}:
          {==}
        case False{}:
          match pp:
            case True{}:
              {==}
            case False{}:
              match cp:
                case True{}:
                  {==}
                case False{}:
                  match sp:
                    case True{}:
                      {==}
                    case False{}:
                      match sbn:
                        case True{}:
                          {==}
                        case False{}:
                          match s:
                            case M.StNone{}:
                              {==}
                            case M.StDp{}:
                              {==}
                            case M.StDdp{}:
                              match sg:
                                case True{}:
                                  {==}
                                case False{}:
                                  {==}
                            case M.StFsdp{}:
                              match sh:
                                case M.ShMissing{}:
                                  {==}
                                case M.ShFull{}:
                                  match co:
                                    case True{}:
                                      {==}
                                    case False{}:
                                      match mc:
                                        case True{}:
                                          {==}
                                        case False{}:
                                          match fp:
                                            case True{}:
                                              {==}
                                            case False{}:
                                              {==}
                                case M.ShGradOp{}:
                                  match co:
                                    case True{}:
                                      {==}
                                    case False{}:
                                      match mc:
                                        case True{}:
                                          {==}
                                        case False{}:
                                          match fp:
                                            case True{}:
                                              {==}
                                            case False{}:
                                              {==}
                                case M.ShNo{}:
                                  match co:
                                    case True{}:
                                      {==}
                                    case False{}:
                                      match mc:
                                        case True{}:
                                          {==}
                                        case False{}:
                                          match fp:
                                            case True{}:
                                              {==}
                                            case False{}:
                                              {==}
                                case M.ShHybrid{}:
                                  {==}
                                case M.ShOther{}:
                                  {==}
                            case M.StDeepspeed{}:
                              {==}
                            case M.StOther{}:
                              {==}
    case M.WMany{}:
      match tp:
        case True{}:
          {==}
        case False{}:
          match pp:
            case True{}:
              {==}
            case False{}:
              match cp:
                case True{}:
                  {==}
                case False{}:
                  match sp:
                    case True{}:
                      {==}
                    case False{}:
                      match sbn:
                        case True{}:
                          {==}
                        case False{}:
                          match s:
                            case M.StNone{}:
                              {==}
                            case M.StDp{}:
                              {==}
                            case M.StDdp{}:
                              match mc:
                                case True{}:
                                  {==}
                                case False{}:
                                  match sg:
                                    case True{}:
                                      {==}
                                    case False{}:
                                      {==}
                            case M.StFsdp{}:
                              match sh:
                                case M.ShMissing{}:
                                  {==}
                                case M.ShFull{}:
                                  match co:
                                    case True{}:
                                      {==}
                                    case False{}:
                                      match mc:
                                        case True{}:
                                          {==}
                                        case False{}:
                                          match fp:
                                            case True{}:
                                              {==}
                                            case False{}:
                                              {==}
                                case M.ShGradOp{}:
                                  match co:
                                    case True{}:
                                      {==}
                                    case False{}:
                                      match mc:
                                        case True{}:
                                          {==}
                                        case False{}:
                                          match fp:
                                            case True{}:
                                              {==}
                                            case False{}:
                                              {==}
                                case M.ShNo{}:
                                  match co:
                                    case True{}:
                                      {==}
                                    case False{}:
                                      match mc:
                                        case True{}:
                                          {==}
                                        case False{}:
                                          match fp:
                                            case True{}:
                                              {==}
                                            case False{}:
                                              {==}
                                case M.ShHybrid{}:
                                  {==}
                                case M.ShOther{}:
                                  {==}
                            case M.StDeepspeed{}:
                              match mc:
                                case True{}:
                                  {==}
                                case False{}:
                                  {==}
                            case M.StOther{}:
                              {==}

def Laws.reason_is_first_match(w, tp, pp, cp, sp, sbn, s, sh, co, mc, fp, sg):
  match w:
    case M.WZero{}:
      {==}
    case M.WOne{}:
      match tp:
        case True{}:
          {==}
        case False{}:
          match pp:
            case True{}:
              {==}
            case False{}:
              match cp:
                case True{}:
                  {==}
                case False{}:
                  match sp:
                    case True{}:
                      {==}
                    case False{}:
                      match sbn:
                        case True{}:
                          {==}
                        case False{}:
                          match s:
                            case M.StNone{}:
                              {==}
                            case M.StDp{}:
                              {==}
                            case M.StDdp{}:
                              match sg:
                                case True{}:
                                  {==}
                                case False{}:
                                  {==}
                            case M.StFsdp{}:
                              match sh:
                                case M.ShMissing{}:
                                  {==}
                                case M.ShFull{}:
                                  match co:
                                    case True{}:
                                      {==}
                                    case False{}:
                                      match mc:
                                        case True{}:
                                          {==}
                                        case False{}:
                                          match fp:
                                            case True{}:
                                              {==}
                                            case False{}:
                                              {==}
                                case M.ShGradOp{}:
                                  match co:
                                    case True{}:
                                      {==}
                                    case False{}:
                                      match mc:
                                        case True{}:
                                          {==}
                                        case False{}:
                                          match fp:
                                            case True{}:
                                              {==}
                                            case False{}:
                                              {==}
                                case M.ShNo{}:
                                  match co:
                                    case True{}:
                                      {==}
                                    case False{}:
                                      match mc:
                                        case True{}:
                                          {==}
                                        case False{}:
                                          match fp:
                                            case True{}:
                                              {==}
                                            case False{}:
                                              {==}
                                case M.ShHybrid{}:
                                  {==}
                                case M.ShOther{}:
                                  {==}
                            case M.StDeepspeed{}:
                              {==}
                            case M.StOther{}:
                              {==}
    case M.WMany{}:
      match tp:
        case True{}:
          {==}
        case False{}:
          match pp:
            case True{}:
              {==}
            case False{}:
              match cp:
                case True{}:
                  {==}
                case False{}:
                  match sp:
                    case True{}:
                      {==}
                    case False{}:
                      match sbn:
                        case True{}:
                          {==}
                        case False{}:
                          match s:
                            case M.StNone{}:
                              {==}
                            case M.StDp{}:
                              {==}
                            case M.StDdp{}:
                              match mc:
                                case True{}:
                                  {==}
                                case False{}:
                                  match sg:
                                    case True{}:
                                      {==}
                                    case False{}:
                                      {==}
                            case M.StFsdp{}:
                              match sh:
                                case M.ShMissing{}:
                                  {==}
                                case M.ShFull{}:
                                  match co:
                                    case True{}:
                                      {==}
                                    case False{}:
                                      match mc:
                                        case True{}:
                                          {==}
                                        case False{}:
                                          match fp:
                                            case True{}:
                                              {==}
                                            case False{}:
                                              {==}
                                case M.ShGradOp{}:
                                  match co:
                                    case True{}:
                                      {==}
                                    case False{}:
                                      match mc:
                                        case True{}:
                                          {==}
                                        case False{}:
                                          match fp:
                                            case True{}:
                                              {==}
                                            case False{}:
                                              {==}
                                case M.ShNo{}:
                                  match co:
                                    case True{}:
                                      {==}
                                    case False{}:
                                      match mc:
                                        case True{}:
                                          {==}
                                        case False{}:
                                          match fp:
                                            case True{}:
                                              {==}
                                            case False{}:
                                              {==}
                                case M.ShHybrid{}:
                                  {==}
                                case M.ShOther{}:
                                  {==}
                            case M.StDeepspeed{}:
                              match mc:
                                case True{}:
                                  {==}
                                case False{}:
                                  {==}
                            case M.StOther{}:
                              {==}

def Laws.writer_is_rank_zero(w, tp, pp, cp, sp, sbn, s, sh, co, mc, fp, sg):
  match w:
    case M.WZero{}:
      {==}
    case M.WOne{}:
      match tp:
        case True{}:
          {==}
        case False{}:
          match pp:
            case True{}:
              {==}
            case False{}:
              match cp:
                case True{}:
                  {==}
                case False{}:
                  match sp:
                    case True{}:
                      {==}
                    case False{}:
                      match sbn:
                        case True{}:
                          {==}
                        case False{}:
                          match s:
                            case M.StNone{}:
                              {==}
                            case M.StDp{}:
                              {==}
                            case M.StDdp{}:
                              match sg:
                                case True{}:
                                  {==}
                                case False{}:
                                  {==}
                            case M.StFsdp{}:
                              match sh:
                                case M.ShMissing{}:
                                  {==}
                                case M.ShFull{}:
                                  match co:
                                    case True{}:
                                      {==}
                                    case False{}:
                                      match mc:
                                        case True{}:
                                          {==}
                                        case False{}:
                                          match fp:
                                            case True{}:
                                              {==}
                                            case False{}:
                                              {==}
                                case M.ShGradOp{}:
                                  match co:
                                    case True{}:
                                      {==}
                                    case False{}:
                                      match mc:
                                        case True{}:
                                          {==}
                                        case False{}:
                                          match fp:
                                            case True{}:
                                              {==}
                                            case False{}:
                                              {==}
                                case M.ShNo{}:
                                  match co:
                                    case True{}:
                                      {==}
                                    case False{}:
                                      match mc:
                                        case True{}:
                                          {==}
                                        case False{}:
                                          match fp:
                                            case True{}:
                                              {==}
                                            case False{}:
                                              {==}
                                case M.ShHybrid{}:
                                  {==}
                                case M.ShOther{}:
                                  {==}
                            case M.StDeepspeed{}:
                              {==}
                            case M.StOther{}:
                              {==}
    case M.WMany{}:
      match tp:
        case True{}:
          {==}
        case False{}:
          match pp:
            case True{}:
              {==}
            case False{}:
              match cp:
                case True{}:
                  {==}
                case False{}:
                  match sp:
                    case True{}:
                      {==}
                    case False{}:
                      match sbn:
                        case True{}:
                          {==}
                        case False{}:
                          match s:
                            case M.StNone{}:
                              {==}
                            case M.StDp{}:
                              {==}
                            case M.StDdp{}:
                              match mc:
                                case True{}:
                                  {==}
                                case False{}:
                                  match sg:
                                    case True{}:
                                      {==}
                                    case False{}:
                                      {==}
                            case M.StFsdp{}:
                              match sh:
                                case M.ShMissing{}:
                                  {==}
                                case M.ShFull{}:
                                  match co:
                                    case True{}:
                                      {==}
                                    case False{}:
                                      match mc:
                                        case True{}:
                                          {==}
                                        case False{}:
                                          match fp:
                                            case True{}:
                                              {==}
                                            case False{}:
                                              {==}
                                case M.ShGradOp{}:
                                  match co:
                                    case True{}:
                                      {==}
                                    case False{}:
                                      match mc:
                                        case True{}:
                                          {==}
                                        case False{}:
                                          match fp:
                                            case True{}:
                                              {==}
                                            case False{}:
                                              {==}
                                case M.ShNo{}:
                                  match co:
                                    case True{}:
                                      {==}
                                    case False{}:
                                      match mc:
                                        case True{}:
                                          {==}
                                        case False{}:
                                          match fp:
                                            case True{}:
                                              {==}
                                            case False{}:
                                              {==}
                                case M.ShHybrid{}:
                                  {==}
                                case M.ShOther{}:
                                  {==}
                            case M.StDeepspeed{}:
                              match mc:
                                case True{}:
                                  {==}
                                case False{}:
                                  {==}
                            case M.StOther{}:
                              {==}

def Laws.tensor_parallel_refuses(w, pp, cp, sp, sbn, s, sh, co, mc, fp, sg):
  match w:
    case M.WZero{}:
      {==}
    case M.WOne{}:
      {==}
    case M.WMany{}:
      {==}

def Laws.pipeline_parallel_refuses(w, tp, cp, sp, sbn, s, sh, co, mc, fp, sg):
  match w:
    case M.WZero{}:
      {==}
    case M.WOne{}:
      match tp:
        case True{}:
          {==}
        case False{}:
          {==}
    case M.WMany{}:
      match tp:
        case True{}:
          {==}
        case False{}:
          {==}

def Laws.context_parallel_refuses(w, tp, pp, sp, sbn, s, sh, co, mc, fp, sg):
  match w:
    case M.WZero{}:
      {==}
    case M.WOne{}:
      match tp:
        case True{}:
          {==}
        case False{}:
          match pp:
            case True{}:
              {==}
            case False{}:
              {==}
    case M.WMany{}:
      match tp:
        case True{}:
          {==}
        case False{}:
          match pp:
            case True{}:
              {==}
            case False{}:
              {==}

def Laws.spatial_parallel_refuses(w, tp, pp, cp, sbn, s, sh, co, mc, fp, sg):
  match w:
    case M.WZero{}:
      {==}
    case M.WOne{}:
      match tp:
        case True{}:
          {==}
        case False{}:
          match pp:
            case True{}:
              {==}
            case False{}:
              match cp:
                case True{}:
                  {==}
                case False{}:
                  {==}
    case M.WMany{}:
      match tp:
        case True{}:
          {==}
        case False{}:
          match pp:
            case True{}:
              {==}
            case False{}:
              match cp:
                case True{}:
                  {==}
                case False{}:
                  {==}

def Laws.sync_batch_norm_refuses(w, tp, pp, cp, sp, s, sh, co, mc, fp, sg):
  match w:
    case M.WZero{}:
      {==}
    case M.WOne{}:
      match tp:
        case True{}:
          {==}
        case False{}:
          match pp:
            case True{}:
              {==}
            case False{}:
              match cp:
                case True{}:
                  {==}
                case False{}:
                  match sp:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
    case M.WMany{}:
      match tp:
        case True{}:
          {==}
        case False{}:
          match pp:
            case True{}:
              {==}
            case False{}:
              match cp:
                case True{}:
                  {==}
                case False{}:
                  match sp:
                    case True{}:
                      {==}
                    case False{}:
                      {==}

def Laws.compile_multi_rank_refuses_ddp(tp, pp, cp, sp, sbn, sh, co, fp, sg):
  match tp:
    case True{}:
      {==}
    case False{}:
      match pp:
        case True{}:
          {==}
        case False{}:
          match cp:
            case True{}:
              {==}
            case False{}:
              match sp:
                case True{}:
                  {==}
                case False{}:
                  match sbn:
                    case True{}:
                      {==}
                    case False{}:
                      {==}

def Laws.module_compile_refuses_fsdp(w, tp, pp, cp, sp, sbn, sh, co, fp, sg):
  match w:
    case M.WZero{}:
      {==}
    case M.WOne{}:
      match tp:
        case True{}:
          {==}
        case False{}:
          match pp:
            case True{}:
              {==}
            case False{}:
              match cp:
                case True{}:
                  {==}
                case False{}:
                  match sp:
                    case True{}:
                      {==}
                    case False{}:
                      match sbn:
                        case True{}:
                          {==}
                        case False{}:
                          match sh:
                            case M.ShMissing{}:
                              {==}
                            case M.ShFull{}:
                              match co:
                                case True{}:
                                  {==}
                                case False{}:
                                  {==}
                            case M.ShGradOp{}:
                              match co:
                                case True{}:
                                  {==}
                                case False{}:
                                  {==}
                            case M.ShNo{}:
                              match co:
                                case True{}:
                                  {==}
                                case False{}:
                                  {==}
                            case M.ShHybrid{}:
                              {==}
                            case M.ShOther{}:
                              {==}
    case M.WMany{}:
      match tp:
        case True{}:
          {==}
        case False{}:
          match pp:
            case True{}:
              {==}
            case False{}:
              match cp:
                case True{}:
                  {==}
                case False{}:
                  match sp:
                    case True{}:
                      {==}
                    case False{}:
                      match sbn:
                        case True{}:
                          {==}
                        case False{}:
                          match sh:
                            case M.ShMissing{}:
                              {==}
                            case M.ShFull{}:
                              match co:
                                case True{}:
                                  {==}
                                case False{}:
                                  {==}
                            case M.ShGradOp{}:
                              match co:
                                case True{}:
                                  {==}
                                case False{}:
                                  {==}
                            case M.ShNo{}:
                              match co:
                                case True{}:
                                  {==}
                                case False{}:
                                  {==}
                            case M.ShHybrid{}:
                              {==}
                            case M.ShOther{}:
                              {==}

def Laws.multi_rank_admits_only_ddp_or_fsdp(tp, pp, cp, sp, sbn, s, sh, co, mc, fp, sg):
  match tp:
    case True{}:
      {==}
    case False{}:
      match pp:
        case True{}:
          {==}
        case False{}:
          match cp:
            case True{}:
              {==}
            case False{}:
              match sp:
                case True{}:
                  {==}
                case False{}:
                  match sbn:
                    case True{}:
                      {==}
                    case False{}:
                      match s:
                        case M.StNone{}:
                          {==}
                        case M.StDp{}:
                          {==}
                        case M.StDdp{}:
                          match mc:
                            case True{}:
                              {==}
                            case False{}:
                              match sg:
                                case True{}:
                                  {==}
                                case False{}:
                                  {==}
                        case M.StFsdp{}:
                          match sh:
                            case M.ShMissing{}:
                              {==}
                            case M.ShFull{}:
                              match co:
                                case True{}:
                                  {==}
                                case False{}:
                                  match mc:
                                    case True{}:
                                      {==}
                                    case False{}:
                                      match fp:
                                        case True{}:
                                          {==}
                                        case False{}:
                                          {==}
                            case M.ShGradOp{}:
                              match co:
                                case True{}:
                                  {==}
                                case False{}:
                                  match mc:
                                    case True{}:
                                      {==}
                                    case False{}:
                                      match fp:
                                        case True{}:
                                          {==}
                                        case False{}:
                                          {==}
                            case M.ShNo{}:
                              match co:
                                case True{}:
                                  {==}
                                case False{}:
                                  match mc:
                                    case True{}:
                                      {==}
                                    case False{}:
                                      match fp:
                                        case True{}:
                                          {==}
                                        case False{}:
                                          {==}
                            case M.ShHybrid{}:
                              {==}
                            case M.ShOther{}:
                              {==}
                        case M.StDeepspeed{}:
                          match mc:
                            case True{}:
                              {==}
                            case False{}:
                              {==}
                        case M.StOther{}:
                          {==}

def Laws.static_graph_refuses_ddp(w, tp, pp, cp, sp, sbn, sh, co, mc, fp):
  match w:
    case M.WZero{}:
      {==}
    case M.WOne{}:
      match tp:
        case True{}:
          {==}
        case False{}:
          match pp:
            case True{}:
              {==}
            case False{}:
              match cp:
                case True{}:
                  {==}
                case False{}:
                  match sp:
                    case True{}:
                      {==}
                    case False{}:
                      match sbn:
                        case True{}:
                          {==}
                        case False{}:
                          {==}
    case M.WMany{}:
      match tp:
        case True{}:
          {==}
        case False{}:
          match pp:
            case True{}:
              {==}
            case False{}:
              match cp:
                case True{}:
                  {==}
                case False{}:
                  match sp:
                    case True{}:
                      {==}
                    case False{}:
                      match sbn:
                        case True{}:
                          {==}
                        case False{}:
                          match mc:
                            case True{}:
                              {==}
                            case False{}:
                              {==}

def Laws.fsdp_hybrid_shard_refuses(w, tp, pp, cp, sp, sbn, co, mc, fp, sg):
  match w:
    case M.WZero{}:
      {==}
    case M.WOne{}:
      match tp:
        case True{}:
          {==}
        case False{}:
          match pp:
            case True{}:
              {==}
            case False{}:
              match cp:
                case True{}:
                  {==}
                case False{}:
                  match sp:
                    case True{}:
                      {==}
                    case False{}:
                      match sbn:
                        case True{}:
                          {==}
                        case False{}:
                          {==}
    case M.WMany{}:
      match tp:
        case True{}:
          {==}
        case False{}:
          match pp:
            case True{}:
              {==}
            case False{}:
              match cp:
                case True{}:
                  {==}
                case False{}:
                  match sp:
                    case True{}:
                      {==}
                    case False{}:
                      match sbn:
                        case True{}:
                          {==}
                        case False{}:
                          {==}

def Laws.fsdp_sharding_missing_refuses(w, tp, pp, cp, sp, sbn, co, mc, fp, sg):
  match w:
    case M.WZero{}:
      {==}
    case M.WOne{}:
      match tp:
        case True{}:
          {==}
        case False{}:
          match pp:
            case True{}:
              {==}
            case False{}:
              match cp:
                case True{}:
                  {==}
                case False{}:
                  match sp:
                    case True{}:
                      {==}
                    case False{}:
                      match sbn:
                        case True{}:
                          {==}
                        case False{}:
                          {==}
    case M.WMany{}:
      match tp:
        case True{}:
          {==}
        case False{}:
          match pp:
            case True{}:
              {==}
            case False{}:
              match cp:
                case True{}:
                  {==}
                case False{}:
                  match sp:
                    case True{}:
                      {==}
                    case False{}:
                      match sbn:
                        case True{}:
                          {==}
                        case False{}:
                          {==}

def Laws.fsdp_cpu_offload_refuses(w, tp, pp, cp, sp, sbn, sh, mc, fp, sg):
  match w:
    case M.WZero{}:
      {==}
    case M.WOne{}:
      match tp:
        case True{}:
          {==}
        case False{}:
          match pp:
            case True{}:
              {==}
            case False{}:
              match cp:
                case True{}:
                  {==}
                case False{}:
                  match sp:
                    case True{}:
                      {==}
                    case False{}:
                      match sbn:
                        case True{}:
                          {==}
                        case False{}:
                          match sh:
                            case M.ShMissing{}:
                              {==}
                            case M.ShFull{}:
                              {==}
                            case M.ShGradOp{}:
                              {==}
                            case M.ShNo{}:
                              {==}
                            case M.ShHybrid{}:
                              {==}
                            case M.ShOther{}:
                              {==}
    case M.WMany{}:
      match tp:
        case True{}:
          {==}
        case False{}:
          match pp:
            case True{}:
              {==}
            case False{}:
              match cp:
                case True{}:
                  {==}
                case False{}:
                  match sp:
                    case True{}:
                      {==}
                    case False{}:
                      match sbn:
                        case True{}:
                          {==}
                        case False{}:
                          match sh:
                            case M.ShMissing{}:
                              {==}
                            case M.ShFull{}:
                              {==}
                            case M.ShGradOp{}:
                              {==}
                            case M.ShNo{}:
                              {==}
                            case M.ShHybrid{}:
                              {==}
                            case M.ShOther{}:
                              {==}

def Laws.fsdp_fp16_refuses(w, tp, pp, cp, sp, sbn, sh, co, mc, sg):
  match w:
    case M.WZero{}:
      {==}
    case M.WOne{}:
      match tp:
        case True{}:
          {==}
        case False{}:
          match pp:
            case True{}:
              {==}
            case False{}:
              match cp:
                case True{}:
                  {==}
                case False{}:
                  match sp:
                    case True{}:
                      {==}
                    case False{}:
                      match sbn:
                        case True{}:
                          {==}
                        case False{}:
                          match sh:
                            case M.ShMissing{}:
                              {==}
                            case M.ShFull{}:
                              match co:
                                case True{}:
                                  {==}
                                case False{}:
                                  match mc:
                                    case True{}:
                                      {==}
                                    case False{}:
                                      {==}
                            case M.ShGradOp{}:
                              match co:
                                case True{}:
                                  {==}
                                case False{}:
                                  match mc:
                                    case True{}:
                                      {==}
                                    case False{}:
                                      {==}
                            case M.ShNo{}:
                              match co:
                                case True{}:
                                  {==}
                                case False{}:
                                  match mc:
                                    case True{}:
                                      {==}
                                    case False{}:
                                      {==}
                            case M.ShHybrid{}:
                              {==}
                            case M.ShOther{}:
                              {==}
    case M.WMany{}:
      match tp:
        case True{}:
          {==}
        case False{}:
          match pp:
            case True{}:
              {==}
            case False{}:
              match cp:
                case True{}:
                  {==}
                case False{}:
                  match sp:
                    case True{}:
                      {==}
                    case False{}:
                      match sbn:
                        case True{}:
                          {==}
                        case False{}:
                          match sh:
                            case M.ShMissing{}:
                              {==}
                            case M.ShFull{}:
                              match co:
                                case True{}:
                                  {==}
                                case False{}:
                                  match mc:
                                    case True{}:
                                      {==}
                                    case False{}:
                                      {==}
                            case M.ShGradOp{}:
                              match co:
                                case True{}:
                                  {==}
                                case False{}:
                                  match mc:
                                    case True{}:
                                      {==}
                                    case False{}:
                                      {==}
                            case M.ShNo{}:
                              match co:
                                case True{}:
                                  {==}
                                case False{}:
                                  match mc:
                                    case True{}:
                                      {==}
                                    case False{}:
                                      {==}
                            case M.ShHybrid{}:
                              {==}
                            case M.ShOther{}:
                              {==}

def Laws.fsdp_shard_grad_op_decides_as_full_shard(w, tp, pp, cp, sp, sbn, s, co, mc, fp, sg):
  match w:
    case M.WZero{}:
      {==}
    case M.WOne{}:
      match tp:
        case True{}:
          {==}
        case False{}:
          match pp:
            case True{}:
              {==}
            case False{}:
              match cp:
                case True{}:
                  {==}
                case False{}:
                  match sp:
                    case True{}:
                      {==}
                    case False{}:
                      match sbn:
                        case True{}:
                          {==}
                        case False{}:
                          match s:
                            case M.StNone{}:
                              {==}
                            case M.StDp{}:
                              {==}
                            case M.StDdp{}:
                              match sg:
                                case True{}:
                                  {==}
                                case False{}:
                                  {==}
                            case M.StFsdp{}:
                              match co:
                                case True{}:
                                  {==}
                                case False{}:
                                  match mc:
                                    case True{}:
                                      {==}
                                    case False{}:
                                      match fp:
                                        case True{}:
                                          {==}
                                        case False{}:
                                          {==}
                            case M.StDeepspeed{}:
                              {==}
                            case M.StOther{}:
                              {==}
    case M.WMany{}:
      match tp:
        case True{}:
          {==}
        case False{}:
          match pp:
            case True{}:
              {==}
            case False{}:
              match cp:
                case True{}:
                  {==}
                case False{}:
                  match sp:
                    case True{}:
                      {==}
                    case False{}:
                      match sbn:
                        case True{}:
                          {==}
                        case False{}:
                          match s:
                            case M.StNone{}:
                              {==}
                            case M.StDp{}:
                              {==}
                            case M.StDdp{}:
                              match mc:
                                case True{}:
                                  {==}
                                case False{}:
                                  match sg:
                                    case True{}:
                                      {==}
                                    case False{}:
                                      {==}
                            case M.StFsdp{}:
                              match co:
                                case True{}:
                                  {==}
                                case False{}:
                                  match mc:
                                    case True{}:
                                      {==}
                                    case False{}:
                                      match fp:
                                        case True{}:
                                          {==}
                                        case False{}:
                                          {==}
                            case M.StDeepspeed{}:
                              match mc:
                                case True{}:
                                  {==}
                                case False{}:
                                  {==}
                            case M.StOther{}:
                              {==}

def Laws.fsdp_no_shard_decides_as_full_shard(w, tp, pp, cp, sp, sbn, s, co, mc, fp, sg):
  match w:
    case M.WZero{}:
      {==}
    case M.WOne{}:
      match tp:
        case True{}:
          {==}
        case False{}:
          match pp:
            case True{}:
              {==}
            case False{}:
              match cp:
                case True{}:
                  {==}
                case False{}:
                  match sp:
                    case True{}:
                      {==}
                    case False{}:
                      match sbn:
                        case True{}:
                          {==}
                        case False{}:
                          match s:
                            case M.StNone{}:
                              {==}
                            case M.StDp{}:
                              {==}
                            case M.StDdp{}:
                              match sg:
                                case True{}:
                                  {==}
                                case False{}:
                                  {==}
                            case M.StFsdp{}:
                              match co:
                                case True{}:
                                  {==}
                                case False{}:
                                  match mc:
                                    case True{}:
                                      {==}
                                    case False{}:
                                      match fp:
                                        case True{}:
                                          {==}
                                        case False{}:
                                          {==}
                            case M.StDeepspeed{}:
                              {==}
                            case M.StOther{}:
                              {==}
    case M.WMany{}:
      match tp:
        case True{}:
          {==}
        case False{}:
          match pp:
            case True{}:
              {==}
            case False{}:
              match cp:
                case True{}:
                  {==}
                case False{}:
                  match sp:
                    case True{}:
                      {==}
                    case False{}:
                      match sbn:
                        case True{}:
                          {==}
                        case False{}:
                          match s:
                            case M.StNone{}:
                              {==}
                            case M.StDp{}:
                              {==}
                            case M.StDdp{}:
                              match mc:
                                case True{}:
                                  {==}
                                case False{}:
                                  match sg:
                                    case True{}:
                                      {==}
                                    case False{}:
                                      {==}
                            case M.StFsdp{}:
                              match co:
                                case True{}:
                                  {==}
                                case False{}:
                                  match mc:
                                    case True{}:
                                      {==}
                                    case False{}:
                                      match fp:
                                        case True{}:
                                          {==}
                                        case False{}:
                                          {==}
                            case M.StDeepspeed{}:
                              match mc:
                                case True{}:
                                  {==}
                                case False{}:
                                  {==}
                            case M.StOther{}:
                              {==}

def Laws.deepspeed_never_admitted(w, tp, pp, cp, sp, sbn, sh, co, mc, fp, sg):
  match w:
    case M.WZero{}:
      {==}
    case M.WOne{}:
      match tp:
        case True{}:
          {==}
        case False{}:
          match pp:
            case True{}:
              {==}
            case False{}:
              match cp:
                case True{}:
                  {==}
                case False{}:
                  match sp:
                    case True{}:
                      {==}
                    case False{}:
                      match sbn:
                        case True{}:
                          {==}
                        case False{}:
                          {==}
    case M.WMany{}:
      match tp:
        case True{}:
          {==}
        case False{}:
          match pp:
            case True{}:
              {==}
            case False{}:
              match cp:
                case True{}:
                  {==}
                case False{}:
                  match sp:
                    case True{}:
                      {==}
                    case False{}:
                      match sbn:
                        case True{}:
                          {==}
                        case False{}:
                          match mc:
                            case True{}:
                              {==}
                            case False{}:
                              {==}

def Laws.dp_refuses(w, tp, pp, cp, sp, sbn, sh, co, mc, fp, sg):
  match w:
    case M.WZero{}:
      {==}
    case M.WOne{}:
      match tp:
        case True{}:
          {==}
        case False{}:
          match pp:
            case True{}:
              {==}
            case False{}:
              match cp:
                case True{}:
                  {==}
                case False{}:
                  match sp:
                    case True{}:
                      {==}
                    case False{}:
                      match sbn:
                        case True{}:
                          {==}
                        case False{}:
                          {==}
    case M.WMany{}:
      match tp:
        case True{}:
          {==}
        case False{}:
          match pp:
            case True{}:
              {==}
            case False{}:
              match cp:
                case True{}:
                  {==}
                case False{}:
                  match sp:
                    case True{}:
                      {==}
                    case False{}:
                      match sbn:
                        case True{}:
                          {==}
                        case False{}:
                          {==}

def Laws.unknown_strategy_refuses(w, tp, pp, cp, sp, sbn, sh, co, mc, fp, sg):
  match w:
    case M.WZero{}:
      {==}
    case M.WOne{}:
      match tp:
        case True{}:
          {==}
        case False{}:
          match pp:
            case True{}:
              {==}
            case False{}:
              match cp:
                case True{}:
                  {==}
                case False{}:
                  match sp:
                    case True{}:
                      {==}
                    case False{}:
                      match sbn:
                        case True{}:
                          {==}
                        case False{}:
                          {==}
    case M.WMany{}:
      match tp:
        case True{}:
          {==}
        case False{}:
          match pp:
            case True{}:
              {==}
            case False{}:
              match cp:
                case True{}:
                  {==}
                case False{}:
                  match sp:
                    case True{}:
                      {==}
                    case False{}:
                      match sbn:
                        case True{}:
                          {==}
                        case False{}:
                          {==}

def Laws.fsdp_settings_read_only_under_fsdp(w, tp, pp, cp, sp, sbn, s, sh, co, mc, fp, sg):
  match w:
    case M.WZero{}:
      {==}
    case M.WOne{}:
      match tp:
        case True{}:
          {==}
        case False{}:
          match pp:
            case True{}:
              {==}
            case False{}:
              match cp:
                case True{}:
                  {==}
                case False{}:
                  match sp:
                    case True{}:
                      {==}
                    case False{}:
                      match sbn:
                        case True{}:
                          {==}
                        case False{}:
                          match s:
                            case M.StNone{}:
                              {==}
                            case M.StDp{}:
                              {==}
                            case M.StDdp{}:
                              match sg:
                                case True{}:
                                  {==}
                                case False{}:
                                  {==}
                            case M.StFsdp{}:
                              match sh:
                                case M.ShMissing{}:
                                  {==}
                                case M.ShFull{}:
                                  match co:
                                    case True{}:
                                      {==}
                                    case False{}:
                                      match mc:
                                        case True{}:
                                          {==}
                                        case False{}:
                                          match fp:
                                            case True{}:
                                              {==}
                                            case False{}:
                                              {==}
                                case M.ShGradOp{}:
                                  match co:
                                    case True{}:
                                      {==}
                                    case False{}:
                                      match mc:
                                        case True{}:
                                          {==}
                                        case False{}:
                                          match fp:
                                            case True{}:
                                              {==}
                                            case False{}:
                                              {==}
                                case M.ShNo{}:
                                  match co:
                                    case True{}:
                                      {==}
                                    case False{}:
                                      match mc:
                                        case True{}:
                                          {==}
                                        case False{}:
                                          match fp:
                                            case True{}:
                                              {==}
                                            case False{}:
                                              {==}
                                case M.ShHybrid{}:
                                  {==}
                                case M.ShOther{}:
                                  {==}
                            case M.StDeepspeed{}:
                              {==}
                            case M.StOther{}:
                              {==}
    case M.WMany{}:
      match tp:
        case True{}:
          {==}
        case False{}:
          match pp:
            case True{}:
              {==}
            case False{}:
              match cp:
                case True{}:
                  {==}
                case False{}:
                  match sp:
                    case True{}:
                      {==}
                    case False{}:
                      match sbn:
                        case True{}:
                          {==}
                        case False{}:
                          match s:
                            case M.StNone{}:
                              {==}
                            case M.StDp{}:
                              {==}
                            case M.StDdp{}:
                              match mc:
                                case True{}:
                                  {==}
                                case False{}:
                                  match sg:
                                    case True{}:
                                      {==}
                                    case False{}:
                                      {==}
                            case M.StFsdp{}:
                              match sh:
                                case M.ShMissing{}:
                                  {==}
                                case M.ShFull{}:
                                  match co:
                                    case True{}:
                                      {==}
                                    case False{}:
                                      match mc:
                                        case True{}:
                                          {==}
                                        case False{}:
                                          match fp:
                                            case True{}:
                                              {==}
                                            case False{}:
                                              {==}
                                case M.ShGradOp{}:
                                  match co:
                                    case True{}:
                                      {==}
                                    case False{}:
                                      match mc:
                                        case True{}:
                                          {==}
                                        case False{}:
                                          match fp:
                                            case True{}:
                                              {==}
                                            case False{}:
                                              {==}
                                case M.ShNo{}:
                                  match co:
                                    case True{}:
                                      {==}
                                    case False{}:
                                      match mc:
                                        case True{}:
                                          {==}
                                        case False{}:
                                          match fp:
                                            case True{}:
                                              {==}
                                            case False{}:
                                              {==}
                                case M.ShHybrid{}:
                                  {==}
                                case M.ShOther{}:
                                  {==}
                            case M.StDeepspeed{}:
                              match mc:
                                case True{}:
                                  {==}
                                case False{}:
                                  {==}
                            case M.StOther{}:
                              {==}

def Laws.static_graph_read_only_under_ddp(w, tp, pp, cp, sp, sbn, s, sh, co, mc, fp, sg):
  match w:
    case M.WZero{}:
      {==}
    case M.WOne{}:
      match tp:
        case True{}:
          {==}
        case False{}:
          match pp:
            case True{}:
              {==}
            case False{}:
              match cp:
                case True{}:
                  {==}
                case False{}:
                  match sp:
                    case True{}:
                      {==}
                    case False{}:
                      match sbn:
                        case True{}:
                          {==}
                        case False{}:
                          match s:
                            case M.StNone{}:
                              {==}
                            case M.StDp{}:
                              {==}
                            case M.StDdp{}:
                              match sg:
                                case True{}:
                                  {==}
                                case False{}:
                                  {==}
                            case M.StFsdp{}:
                              match sh:
                                case M.ShMissing{}:
                                  {==}
                                case M.ShFull{}:
                                  match co:
                                    case True{}:
                                      {==}
                                    case False{}:
                                      match mc:
                                        case True{}:
                                          {==}
                                        case False{}:
                                          match fp:
                                            case True{}:
                                              {==}
                                            case False{}:
                                              {==}
                                case M.ShGradOp{}:
                                  match co:
                                    case True{}:
                                      {==}
                                    case False{}:
                                      match mc:
                                        case True{}:
                                          {==}
                                        case False{}:
                                          match fp:
                                            case True{}:
                                              {==}
                                            case False{}:
                                              {==}
                                case M.ShNo{}:
                                  match co:
                                    case True{}:
                                      {==}
                                    case False{}:
                                      match mc:
                                        case True{}:
                                          {==}
                                        case False{}:
                                          match fp:
                                            case True{}:
                                              {==}
                                            case False{}:
                                              {==}
                                case M.ShHybrid{}:
                                  {==}
                                case M.ShOther{}:
                                  {==}
                            case M.StDeepspeed{}:
                              {==}
                            case M.StOther{}:
                              {==}
    case M.WMany{}:
      match tp:
        case True{}:
          {==}
        case False{}:
          match pp:
            case True{}:
              {==}
            case False{}:
              match cp:
                case True{}:
                  {==}
                case False{}:
                  match sp:
                    case True{}:
                      {==}
                    case False{}:
                      match sbn:
                        case True{}:
                          {==}
                        case False{}:
                          match s:
                            case M.StNone{}:
                              {==}
                            case M.StDp{}:
                              {==}
                            case M.StDdp{}:
                              match mc:
                                case True{}:
                                  {==}
                                case False{}:
                                  match sg:
                                    case True{}:
                                      {==}
                                    case False{}:
                                      {==}
                            case M.StFsdp{}:
                              match sh:
                                case M.ShMissing{}:
                                  {==}
                                case M.ShFull{}:
                                  match co:
                                    case True{}:
                                      {==}
                                    case False{}:
                                      match mc:
                                        case True{}:
                                          {==}
                                        case False{}:
                                          match fp:
                                            case True{}:
                                              {==}
                                            case False{}:
                                              {==}
                                case M.ShGradOp{}:
                                  match co:
                                    case True{}:
                                      {==}
                                    case False{}:
                                      match mc:
                                        case True{}:
                                          {==}
                                        case False{}:
                                          match fp:
                                            case True{}:
                                              {==}
                                            case False{}:
                                              {==}
                                case M.ShNo{}:
                                  match co:
                                    case True{}:
                                      {==}
                                    case False{}:
                                      match mc:
                                        case True{}:
                                          {==}
                                        case False{}:
                                          match fp:
                                            case True{}:
                                              {==}
                                            case False{}:
                                              {==}
                                case M.ShHybrid{}:
                                  {==}
                                case M.ShOther{}:
                                  {==}
                            case M.StDeepspeed{}:
                              match mc:
                                case True{}:
                                  {==}
                                case False{}:
                                  {==}
                            case M.StOther{}:
                              {==}

def Laws.module_compile_read_only_where_it_refuses(w, tp, pp, cp, sp, sbn, s, sh, co, mc, fp, sg):
  match w:
    case M.WZero{}:
      {==}
    case M.WOne{}:
      match tp:
        case True{}:
          {==}
        case False{}:
          match pp:
            case True{}:
              {==}
            case False{}:
              match cp:
                case True{}:
                  {==}
                case False{}:
                  match sp:
                    case True{}:
                      {==}
                    case False{}:
                      match sbn:
                        case True{}:
                          {==}
                        case False{}:
                          match s:
                            case M.StNone{}:
                              {==}
                            case M.StDp{}:
                              {==}
                            case M.StDdp{}:
                              match sg:
                                case True{}:
                                  {==}
                                case False{}:
                                  {==}
                            case M.StFsdp{}:
                              match sh:
                                case M.ShMissing{}:
                                  {==}
                                case M.ShFull{}:
                                  match co:
                                    case True{}:
                                      {==}
                                    case False{}:
                                      match mc:
                                        case True{}:
                                          {==}
                                        case False{}:
                                          match fp:
                                            case True{}:
                                              {==}
                                            case False{}:
                                              {==}
                                case M.ShGradOp{}:
                                  match co:
                                    case True{}:
                                      {==}
                                    case False{}:
                                      match mc:
                                        case True{}:
                                          {==}
                                        case False{}:
                                          match fp:
                                            case True{}:
                                              {==}
                                            case False{}:
                                              {==}
                                case M.ShNo{}:
                                  match co:
                                    case True{}:
                                      {==}
                                    case False{}:
                                      match mc:
                                        case True{}:
                                          {==}
                                        case False{}:
                                          match fp:
                                            case True{}:
                                              {==}
                                            case False{}:
                                              {==}
                                case M.ShHybrid{}:
                                  {==}
                                case M.ShOther{}:
                                  {==}
                            case M.StDeepspeed{}:
                              {==}
                            case M.StOther{}:
                              {==}
    case M.WMany{}:
      match tp:
        case True{}:
          {==}
        case False{}:
          match pp:
            case True{}:
              {==}
            case False{}:
              match cp:
                case True{}:
                  {==}
                case False{}:
                  match sp:
                    case True{}:
                      {==}
                    case False{}:
                      match sbn:
                        case True{}:
                          {==}
                        case False{}:
                          match s:
                            case M.StNone{}:
                              {==}
                            case M.StDp{}:
                              {==}
                            case M.StDdp{}:
                              match mc:
                                case True{}:
                                  {==}
                                case False{}:
                                  match sg:
                                    case True{}:
                                      {==}
                                    case False{}:
                                      {==}
                            case M.StFsdp{}:
                              match sh:
                                case M.ShMissing{}:
                                  {==}
                                case M.ShFull{}:
                                  match co:
                                    case True{}:
                                      {==}
                                    case False{}:
                                      match mc:
                                        case True{}:
                                          {==}
                                        case False{}:
                                          match fp:
                                            case True{}:
                                              {==}
                                            case False{}:
                                              {==}
                                case M.ShGradOp{}:
                                  match co:
                                    case True{}:
                                      {==}
                                    case False{}:
                                      match mc:
                                        case True{}:
                                          {==}
                                        case False{}:
                                          match fp:
                                            case True{}:
                                              {==}
                                            case False{}:
                                              {==}
                                case M.ShNo{}:
                                  match co:
                                    case True{}:
                                      {==}
                                    case False{}:
                                      match mc:
                                        case True{}:
                                          {==}
                                        case False{}:
                                          match fp:
                                            case True{}:
                                              {==}
                                            case False{}:
                                              {==}
                                case M.ShHybrid{}:
                                  {==}
                                case M.ShOther{}:
                                  {==}
                            case M.StDeepspeed{}:
                              match mc:
                                case True{}:
                                  {==}
                                case False{}:
                                  {==}
                            case M.StOther{}:
                              {==}

def Laws.model_is_spec(w, tp, pp, cp, sp, sbn, s, sh, co, mc, fp, sg):
  match w:
    case M.WZero{}:
      {==}
    case M.WOne{}:
      match tp:
        case True{}:
          {==}
        case False{}:
          match pp:
            case True{}:
              {==}
            case False{}:
              match cp:
                case True{}:
                  {==}
                case False{}:
                  match sp:
                    case True{}:
                      {==}
                    case False{}:
                      match sbn:
                        case True{}:
                          {==}
                        case False{}:
                          match s:
                            case M.StNone{}:
                              {==}
                            case M.StDp{}:
                              {==}
                            case M.StDdp{}:
                              match sg:
                                case True{}:
                                  {==}
                                case False{}:
                                  {==}
                            case M.StFsdp{}:
                              match sh:
                                case M.ShMissing{}:
                                  {==}
                                case M.ShFull{}:
                                  match co:
                                    case True{}:
                                      {==}
                                    case False{}:
                                      match mc:
                                        case True{}:
                                          {==}
                                        case False{}:
                                          match fp:
                                            case True{}:
                                              {==}
                                            case False{}:
                                              {==}
                                case M.ShGradOp{}:
                                  match co:
                                    case True{}:
                                      {==}
                                    case False{}:
                                      match mc:
                                        case True{}:
                                          {==}
                                        case False{}:
                                          match fp:
                                            case True{}:
                                              {==}
                                            case False{}:
                                              {==}
                                case M.ShNo{}:
                                  match co:
                                    case True{}:
                                      {==}
                                    case False{}:
                                      match mc:
                                        case True{}:
                                          {==}
                                        case False{}:
                                          match fp:
                                            case True{}:
                                              {==}
                                            case False{}:
                                              {==}
                                case M.ShHybrid{}:
                                  {==}
                                case M.ShOther{}:
                                  {==}
                            case M.StDeepspeed{}:
                              {==}
                            case M.StOther{}:
                              {==}
    case M.WMany{}:
      match tp:
        case True{}:
          {==}
        case False{}:
          match pp:
            case True{}:
              {==}
            case False{}:
              match cp:
                case True{}:
                  {==}
                case False{}:
                  match sp:
                    case True{}:
                      {==}
                    case False{}:
                      match sbn:
                        case True{}:
                          {==}
                        case False{}:
                          match s:
                            case M.StNone{}:
                              {==}
                            case M.StDp{}:
                              {==}
                            case M.StDdp{}:
                              match mc:
                                case True{}:
                                  {==}
                                case False{}:
                                  match sg:
                                    case True{}:
                                      {==}
                                    case False{}:
                                      {==}
                            case M.StFsdp{}:
                              match sh:
                                case M.ShMissing{}:
                                  {==}
                                case M.ShFull{}:
                                  match co:
                                    case True{}:
                                      {==}
                                    case False{}:
                                      match mc:
                                        case True{}:
                                          {==}
                                        case False{}:
                                          match fp:
                                            case True{}:
                                              {==}
                                            case False{}:
                                              {==}
                                case M.ShGradOp{}:
                                  match co:
                                    case True{}:
                                      {==}
                                    case False{}:
                                      match mc:
                                        case True{}:
                                          {==}
                                        case False{}:
                                          match fp:
                                            case True{}:
                                              {==}
                                            case False{}:
                                              {==}
                                case M.ShNo{}:
                                  match co:
                                    case True{}:
                                      {==}
                                    case False{}:
                                      match mc:
                                        case True{}:
                                          {==}
                                        case False{}:
                                          match fp:
                                            case True{}:
                                              {==}
                                            case False{}:
                                              {==}
                                case M.ShHybrid{}:
                                  {==}
                                case M.ShOther{}:
                                  {==}
                            case M.StDeepspeed{}:
                              match mc:
                                case True{}:
                                  {==}
                                case False{}:
                                  {==}
                            case M.StOther{}:
                              {==}
