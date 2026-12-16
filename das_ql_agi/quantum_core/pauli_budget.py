"""Pauli observable error accounting under IEEE binary64, round-to-nearest, gradual underflow.

The budget is for the represented input floats, not uncertainty in calibration.
All nonnegative bounds are rounded outward. Squared masses are diagnostics only.
"""

from fractions import Fraction
from functools import lru_cache
import math


def upper(x: float) -> float:
    value = math.nextafter(x, math.inf)
    if not math.isfinite(value):
        raise ArithmeticError("non-finite Pauli error budget")
    return value


def plus(x: float, y: float) -> float:
    return upper(x + y) if y else x


@lru_cache(maxsize=512)
def rotation_factors(theta: float):
    """Enclose sin/cos independently of libm accuracy, for a binary64 angle.

    Use the degree-k Taylor polynomial with rational coefficients and Lagrange
    remainder |theta|^(k+1)/(k+1)!. For very large angles use |sin|, |cos| <= 1.
    """
    if not math.isfinite(theta):
        raise ValueError("rotation angle must be finite")
    c, s = math.cos(theta), math.sin(theta)
    if theta == 0.0:
        return (1.0, 0.0), (0.0, 0.0)
    if abs(theta) > 8.0:
        return (c, upper(1+abs(c))), (s, upper(1+abs(s)))
    x = Fraction(theta)
    term = Fraction(1)
    cs = [Fraction(1), Fraction(0)]
    k = 0
    while True:
        k += 1
        term *= x / k
        if abs(term) <= Fraction(1, 1 << 64):
            break
        cs[k % 2] += term if k % 4 < 2 else -term
    ec = upper(float(abs(Fraction(c) - cs[0]) + abs(term)))
    es = upper(float(abs(Fraction(s) - cs[1]) + abs(term)))
    return (c, ec), (s, es)


class PauliBudget:
    def __init__(self, initial_norm_bound: float = 1.0):
        self.initial_norm_bound = initial_norm_bound
        self.discarded_count = 0
        self.discarded_l2_mass = 0.0
        self.discarded_l1_bound = 0.0
        self.roundoff = 0.0

    def discard(self, c: float):
        if c:
            self.discarded_count += 1
            self.discarded_l1_bound = plus(self.discarded_l1_bound, abs(c))
            self.discarded_l2_mass += c*c
            if not math.isfinite(self.discarded_l2_mass):
                raise ArithmeticError("Pauli mass overflow")

    def multiply(self, c: float, factor: float, uncertainty: float) -> float:
        value = c * factor
        if c and (uncertainty or factor not in (-1.0, 0.0, 1.0)):
            # Includes underflow of a nonzero coefficient to a computed zero.
            local = plus(upper(abs(c) * uncertainty), math.ulp(value))
            self.roundoff = plus(self.roundoff, local)
        return value

    def merge(self, dest, key, c: float):
        if not math.isfinite(c):
            raise ArithmeticError("non-finite Pauli coefficient")
        if not c:
            return
        old = dest.get(key, 0.0)
        value = old + c
        if old:
            self.roundoff = plus(self.roundoff, math.ulp(value))
        if value:
            dest[key] = value
        else:
            dest.pop(key, None)

    def readout(self, terms):
        """Read without mutating the evolution budget, even on repeated queries."""
        value = 0.0
        rounding = self.roundoff
        for (x, _), c in terms.items():
            if not math.isfinite(c):
                raise ArithmeticError("non-finite Pauli coefficient at readout")
            if x == 0 and c:
                if value:
                    rounding = plus(rounding, math.ulp(value + c))
                value += c
        bound = plus(self.discarded_l1_bound, rounding)
        # For unitary and trace-preserving positive evolution the initial
        # operator norm also bounds the physical expectation.
        lo = hi = value
        if bound:
            lo = max(-self.initial_norm_bound, math.nextafter(value - bound, -math.inf))
            hi = min(self.initial_norm_bound, math.nextafter(value + bound, math.inf))
        if lo > hi:
            raise ArithmeticError("inconsistent observable interval")
        return {
            "expectation_interval": (lo, hi),
            "expectation_z": value,
            "discarded_count": self.discarded_count,
            "discarded_l2_mass": self.discarded_l2_mass,
            "truncation_error_bound": self.discarded_l1_bound,
            "roundoff_error_bound": rounding,
            "expectation_error_bound": bound,
            "no_truncation": self.discarded_count == 0,
            "certifies_exact": bound == 0.0,
        }
