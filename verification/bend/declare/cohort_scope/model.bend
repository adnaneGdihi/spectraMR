import Base

# infrastructure.validation.cohort_scope.is_kspace_filling_cohort,
# infrastructure.training.strategies.mixins.validation_metric_set.cohort_metric_refusal
# (with core.metrics.retired_names.retired_metric_refusal) and the load-time rules
# config.settings.TrainingSettings._declared_cohort_needs_its_model and the Cohort enum on
# config.schemas.workflow.WorkflowConfigSchema as decisions.
# Python supplies each fact classified. Declaration state of workflow.cohort: Declared (it
# equals the cohort's value), Wrong (any other value, a near miss such as "Kspace_Filling",
# "kspace_filling " or "kspace", or a value of another type), NoKey (a workflow block with no
# cohort, or cohort None) or NoBlock (no workflow block, or None). The model type and the
# dataset type are Facts (Exact, Near, Other, Missing) and are inputs only so that a law can
# say they do not matter. The read form (raw dict, attribute tree with plain leaves, attribute
# tree with enum leaves) is an input so that a law can say it does not matter. For the
# refusal, Python supplies whether metrics.compute and validation.scoring.compute name a
# retired metric (any case), and whether the legacy compute_kspace_error flag is set.

type Fact is Data:
  Exact{}
  Near{}
  Other{}
  Missing{}

type Decl is Data:
  Declared{}
  Wrong{}
  NoKey{}
  NoBlock{}

type Form is Data:
  AsDict{}
  AsObject{}
  AsEnum{}

# metrics.compute: absent or empty, naming a retired metric, or non-empty and naming none.
type Compute is Data:
  CNone{}
  CRetired{}
  CClean{}

# validation.scoring.compute: absent or empty; a retired name that is on (list form, or a
# dict value that is true); a retired name that a dict form switches off; or none named.
type Scoring is Data:
  SNone{}
  SRetired{}
  SOff{}
  SClean{}

def both(a: Bool, +b: Bool) -> Bool:
  match a:
    case False{}:
      False{}
    case True{}:
      b

def either(a: Bool, +b: Bool) -> Bool:
  match a:
    case True{}:
      True{}
    case False{}:
      b

def exact(f: Fact) -> Bool:
  match f:
    case Exact{}:
      True{}
    case Near{}:
      False{}
    case Other{}:
      False{}
    case Missing{}:
      False{}

def declared(d: Decl) -> Bool:
  match d:
    case Declared{}:
      True{}
    case Wrong{}:
      False{}
    case NoKey{}:
      False{}
    case NoBlock{}:
      False{}

# The cohort: workflow.cohort == "kspace_filling", whatever the model type and the dataset.
# Every form reads the declaration the same way: an enum leaf is unwrapped through .value.
def member(form: Form, d: Decl, ds: Fact, mt: Fact) -> Bool:
  match form:
    case AsDict{}:
      declared(d)
    case AsObject{}:
      declared(d)
    case AsEnum{}:
      declared(d)

# A declared retired name counts from metrics.compute; the legacy flag counts only when
# metrics.compute is empty.
def from_compute(c: Compute, legacy: Bool) -> Bool:
  match c:
    case CNone{}:
      legacy
    case CRetired{}:
      True{}
    case CClean{}:
      False{}

def from_scoring(s: Scoring) -> Bool:
  match s:
    case SNone{}:
      False{}
    case SRetired{}:
      True{}
    case SOff{}:
      False{}
    case SClean{}:
      False{}

def declares(c: Compute, legacy: Bool, s: Scoring) -> Bool:
  either(from_compute(c, legacy), from_scoring(s))

# cohort_metric_refusal(config) is not None.
def refuses(form: Form, d: Decl, ds: Fact, mt: Fact, c: Compute, legacy: Bool, s: Scoring) -> Bool:
  both(member(form, d, ds, mt), declares(c, legacy, s))

# A declared cohort is refused at load on any model type but the cohort's.
def foreign_model(mt: Fact) -> Bool:
  match mt:
    case Exact{}:
      False{}
    case Near{}:
      True{}
    case Other{}:
      True{}
    case Missing{}:
      True{}

# Loading the settings is refused: an unknown cohort value is refused by the Cohort enum
# whatever the model; a declared cohort is admitted only on model_type
# "kspace_cold_diffusion"; no declaration is admitted on any model type (the converse rule
# does not exist).
def load_refuses(d: Decl, mt: Fact) -> Bool:
  match d:
    case Declared{}:
      foreign_model(mt)
    case Wrong{}:
      True{}
    case NoKey{}:
      False{}
    case NoBlock{}:
      False{}
