import Base

# physics.line_axis.line_axis_for as a decision. `phase` and `readout` resolve only
# through the dataset's declared phase-encode axis; raw `y`/`x` name the axis directly.
# Python supplies whether each input is a recognised value; Absent is an unset direction.

type Dir is Data:
  Phase{}
  Readout{}
  RawY{}
  RawX{}
  BadDir{}
  Absent{}

type Pe is Data:
  Undeclared{}
  PeY{}
  PeX{}
  BadPe{}

type Axis is Data:
  Y{}
  X{}
  Refused{}

def other(a: Axis) -> Axis:
  match a:
    case Y{}:
      X{}
    case X{}:
      Y{}
    case Refused{}:
      Refused{}

def pe_axis(p: Pe) -> Axis:
  match p:
    case Undeclared{}:
      Refused{}
    case PeY{}:
      Y{}
    case PeX{}:
      X{}
    case BadPe{}:
      Refused{}

def line_axis(d: Dir, p: Pe) -> Axis:
  match d:
    case Phase{}:
      pe_axis(p)
    case Readout{}:
      other(pe_axis(p))
    case RawY{}:
      Y{}
    case RawX{}:
      X{}
    case BadDir{}:
      Refused{}
    case Absent{}:
      Refused{}
