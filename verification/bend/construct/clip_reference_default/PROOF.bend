import Base
import ./LAWS.bend as Laws
import ./model.bend as M

def apply_l(+decl: +Maybe<U32>, vd: Bool, vdef: Bool, +d: U32) -> {Laws.spec_apply(decl, vd, vdef, d) == M.apply(decl, vd, vdef, d) : M.Applied}:
  match decl vd vdef:
    case None{} _ True{}:
      {==}
    case None{} _ False{}:
      {==}
    case Some{+v} True{} _:
      {==}
    case Some{+v} False{} _:
      {==}

def record_l(+decl: +Maybe<U32>, +d: U32) -> {Laws.spec_record(decl, d) == M.recorded(decl, d) : M.Stamp}:
  match decl:
    case None{}:
      {==}
    case Some{+v}:
      {==}

def stamp_l(+decl: +Maybe<U32>, +d: U32, diffusion: Bool) -> {Laws.spec_stamp(decl, d, diffusion) == M.stamp(decl, d, diffusion) : M.Stamp}:
  match diffusion:
    case False{}:
      {==}
    case True{}:
      record_l(decl, d)

def Laws.model_is_spec(decl, vd, vdef, da, ds, diffusion):
  %apply_l(decl, vd, vdef, da) : {M.Run{_, M.stamp(decl, ds, diffusion)} == Laws.spec_run(decl, vd, vdef, da, ds, diffusion) : M.Run}
  %stamp_l(decl, ds, diffusion) : {M.Run{Laws.spec_apply(decl, vd, vdef, da), _} == Laws.spec_run(decl, vd, vdef, da, ds, diffusion) : M.Run}
  {==}

def Laws.declared_value_is_applied(v, vdef, d):
  {==}

def Laws.unknown_value_is_refused(v, vdef, d):
  {==}

def Laws.silence_applies_the_default(vd, d):
  {==}

def Laws.an_invalid_default_is_refused(vd, d):
  {==}

def Laws.stamp_records_the_declared_value(v, d):
  {==}

def Laws.stamp_records_the_default_when_silent(d):
  {==}

def Laws.applied_is_stamped(decl, vd, vdef, d):
  match decl vd vdef:
    case None{} _ True{}:
      {==}
    case None{} _ False{}:
      {==}
    case Some{+v} True{} _:
      {==}
    case Some{+v} False{} _:
      {==}

def Laws.a_passed_value_reaches_the_reader(v, d):
  {==}

def Laws.silence_takes_the_readers_default(d):
  {==}
