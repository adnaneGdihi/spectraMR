import Base

# Registry name resolution as every spectraMR registry does it: one alias hop
# (`_aliases.get(n, n)`), then membership in the canonical set. A miss is None.
# Names are ids; case-folding happens in Python before the id is assigned.

type Alias is Data:
  Alias{key: U32, target: U32}

def elem(+x: U32, xs: +List<U32>) -> Bool:
  match xs:
    case Nil{}:
      False{}
    case Con{+h, +t}:
      U32.is_eq(x, h) || elem(x, t)

def pick(b: Bool, +x: U32, +y: U32) -> U32:
  match b:
    case True{}:
      x
    case False{}:
      y

def canon(+n: U32, als: +List<Alias>) -> U32:
  match als:
    case Nil{}:
      n
    case Con{+a, +t}:
      match a:
        case Alias{+k, +g}:
          pick(U32.is_eq(n, k), g, canon(n, t))

def found(b: Bool, +c: U32) -> +Maybe<U32>:
  match b:
    case True{}:
      Some{c}
    case False{}:
      None{}

def admit(+c: U32, +reg: +List<U32>) -> +Maybe<U32>:
  found(elem(c, reg), c)

def resolve(+n: U32, +reg: +List<U32>, +als: +List<Alias>) -> +Maybe<U32>:
  admit(canon(n, als), reg)

# One name per class, as the census decides it. Python supplies each surface as
# (name, class) entries, the class read from the path production builds through, and
# the exempt names (today's shrink-only ratchet). A name is reported when it is not
# exempt and another non-exempt name of the same surface builds the same class. The
# exempt entries are filtered once, so a surface costs |entries| x (|exempt| + |kept|).

type Entry is Data:
  Entry{name: U32, cls: U32}

def drop(b: Bool, +e: Entry, +rest: +List<Entry>) -> +List<Entry>:
  match b:
    case True{}:
      rest
    case False{}:
      Con{e, rest}

def nonexempt(es: +List<Entry>, +exc: +List<U32>) -> +List<Entry>:
  match es:
    case Nil{}:
      []
    case Con{+e, +t}:
      match e:
        case Entry{+m, +d}:
          drop(elem(m, exc), Entry{m, d}, nonexempt(t, exc))

def other(+n: U32, +c: U32, ne: +List<Entry>) -> Bool:
  match ne:
    case Nil{}:
      False{}
    case Con{+e, +t}:
      match e:
        case Entry{+m, +d}:
          Bool.or(Bool.and(U32.is_eq(d, c), Bool.not(U32.is_eq(m, n))), other(n, c, t))

def keep(b: Bool, +n: U32, +rest: +List<U32>) -> +List<U32>:
  match b:
    case True{}:
      Con{n, rest}
    case False{}:
      rest

def scan(+ne: +List<Entry>, es: +List<Entry>, +exc: +List<U32>) -> +List<U32>:
  match es:
    case Nil{}:
      []
    case Con{+e, +t}:
      match e:
        case Entry{+n, +c}:
          keep(Bool.and(Bool.not(elem(n, exc)), other(n, c, ne)), n, scan(ne, t, exc))

def violations(+full: +List<Entry>, +exc: +List<U32>) -> +List<U32>:
  scan(nonexempt(full, exc), full, exc)
