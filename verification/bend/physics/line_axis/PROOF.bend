import Base
import ./LAWS.bend as Laws
import ./model.bend as M

def Laws.phase_removes_pe_lines_y():
  {==}

def Laws.phase_removes_pe_lines_x():
  {==}

def Laws.readout_is_the_other_axis(p):
  match p:
    case M.Undeclared{}:
      {==}
    case M.PeY{}:
      {==}
    case M.PeX{}:
      {==}
    case M.BadPe{}:
      {==}

def Laws.no_default_axis():
  {==}

def Laws.bad_axis_refuses():
  {==}

def Laws.unknown_direction_refuses(p):
  {==}

def Laws.raw_y_is_literal(p):
  {==}

def Laws.raw_x_is_literal(p):
  {==}

def Laws.absent_direction_refuses(p):
  {==}

def Laws.model_is_spec(d, p):
  match d:
    case M.Phase{}:
      match p:
        case M.Undeclared{}:
          {==}
        case M.PeY{}:
          {==}
        case M.PeX{}:
          {==}
        case M.BadPe{}:
          {==}
    case M.Readout{}:
      match p:
        case M.Undeclared{}:
          {==}
        case M.PeY{}:
          {==}
        case M.PeX{}:
          {==}
        case M.BadPe{}:
          {==}
    case M.RawY{}:
      match p:
        case M.Undeclared{}:
          {==}
        case M.PeY{}:
          {==}
        case M.PeX{}:
          {==}
        case M.BadPe{}:
          {==}
    case M.RawX{}:
      match p:
        case M.Undeclared{}:
          {==}
        case M.PeY{}:
          {==}
        case M.PeX{}:
          {==}
        case M.BadPe{}:
          {==}
    case M.BadDir{}:
      match p:
        case M.Undeclared{}:
          {==}
        case M.PeY{}:
          {==}
        case M.PeX{}:
          {==}
        case M.BadPe{}:
          {==}
    case M.Absent{}:
      match p:
        case M.Undeclared{}:
          {==}
        case M.PeY{}:
          {==}
        case M.PeX{}:
          {==}
        case M.BadPe{}:
          {==}
