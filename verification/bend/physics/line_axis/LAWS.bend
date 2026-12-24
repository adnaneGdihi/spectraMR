import Base
import ./model.bend as M

# Intent for which k-space axis a Cartesian line mask removes lines along, stated
# independently of model.bend. A line mask removes lines along the axis the arm
# declares: `phase` along the dataset's declared phase-encode axis and `readout` along
# the other one; raw `y`/`x` name the axis itself. There is NO default axis, neither
# for an undeclared phase-encode axis nor for an unset mask_direction, because the
# default this replaced removed readout lines on M4Raw and fastMRI brain (#2160).
# Owned by a human.
#
# Scope: proved of `line_axis_for` (infrastructure/physics/line_axis.py), and bound by
# the differential test both to it and to the cold-diffusion accelerator factory
# (`ColdDiffusionAccelerator`, sampling.py) for every line family with a fixed axis.
# Still failing in production, and kept as the law: (a) the digital twin maps an
# unset `mask_axis` to `y` (fix held on branch fix/twin-mask-axis-required); (b) the
# factory receives no direction when an arm declares none (kspace_process.py drops
# it) and the line family's own `line_axis="y"` default applies -- a strict xfail in
# test_bend_line_axis.py until experiment_40 declares a direction.

def flip(a: M.Axis) -> M.Axis:
  match a:
    case M.Y{}:
      M.X{}
    case M.X{}:
      M.Y{}
    case M.Refused{}:
      M.Refused{}

# A phase mask removes lines along the declared phase-encode axis.
law phase_removes_pe_lines_y:
  {M.line_axis(M.Phase{}, M.PeY{}) == M.Y{} : M.Axis}

law phase_removes_pe_lines_x:
  {M.line_axis(M.Phase{}, M.PeX{}) == M.X{} : M.Axis}

# readout is always the axis phase is not, for every declaration.
law readout_is_the_other_axis:
  for p: M.Pe
  {M.line_axis(M.Readout{}, p) == flip(M.line_axis(M.Phase{}, p)) : M.Axis}

# Without a declared phase-encode axis, phase and readout refuse: no default axis.
law no_default_axis:
  {M.line_axis(M.Phase{}, M.Undeclared{}) == M.Refused{} : M.Axis}

# A declared axis that is not a plane dimension refuses rather than being guessed.
law bad_axis_refuses:
  {M.line_axis(M.Phase{}, M.BadPe{}) == M.Refused{} : M.Axis}

# An unknown mask_direction refuses whatever the dataset declares.
law unknown_direction_refuses:
  for p: M.Pe
  {M.line_axis(M.BadDir{}, p) == M.Refused{} : M.Axis}

# Raw axis names need no declaration and are taken literally.
law raw_y_is_literal:
  for p: M.Pe
  {M.line_axis(M.RawY{}, p) == M.Y{} : M.Axis}

law raw_x_is_literal:
  for p: M.Pe
  {M.line_axis(M.RawX{}, p) == M.X{} : M.Axis}

# An unset mask_direction refuses: a line mask has no default axis.
law absent_direction_refuses:
  for p: M.Pe
  {M.line_axis(M.Absent{}, p) == M.Refused{} : M.Axis}

def spec_pe(p: M.Pe) -> M.Axis:
  match p:
    case M.Undeclared{}:
      M.Refused{}
    case M.PeY{}:
      M.Y{}
    case M.PeX{}:
      M.X{}
    case M.BadPe{}:
      M.Refused{}

# The whole policy: only a recognised direction with what it needs names an axis.
def spec_line_axis(d: M.Dir, p: M.Pe) -> M.Axis:
  match d:
    case M.Phase{}:
      spec_pe(p)
    case M.Readout{}:
      flip(spec_pe(p))
    case M.RawY{}:
      M.Y{}
    case M.RawX{}:
      M.X{}
    case M.BadDir{}:
      M.Refused{}
    case M.Absent{}:
      M.Refused{}

# The model is the policy, on every input.
law model_is_spec:
  for d: M.Dir
  for p: M.Pe
  {M.line_axis(d, p) == spec_line_axis(d, p) : M.Axis}
