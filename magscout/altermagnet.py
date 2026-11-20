"""Spin-group symmetry pre-screen for collinear magnets.

For a collinear configuration {s_i = +1, -1} on the magnetic sites of a crystal,
every operation g = {R|t} of the *non-magnetic* space group either
  * preserves the configuration   (s_g(i) =  s_i for all i)  -> subgroup H
  * reverses it                    (s_g(i) = -s_i for all i)  -> coset A
  * or is broken by the order.
In the non-relativistic limit the spin is decoupled from the lattice, so the
reversing operations are combined with a spin flip ([C2_perp || g]).

Classification (Smejkal, Sinova, Jungwirth, PRX 12, 031042 & 040501 (2022)):
  net moment != 0                                     -> ferromagnet / ferrimagnet
  some reversing op is a pure translation (R = E)     -> conventional AFM (T tau)
  some reversing op contains inversion   (R = -E)     -> conventional AFM (PT)
  reversing ops exist, none of the above              -> ALTERMAGNET
  no reversing ops, zero net moment                   -> compensated ferrimagnet
                                                         (symmetry-unprotected)

For altermagnets the momentum dependence of the non-relativistic spin
splitting Delta(k) = E_up(k) - E_dn(k) obeys
  Delta(R k) =  Delta(k)  for R in H,     Delta(R k) = -Delta(k)  for R in A,
and Delta(k) = Delta(-k) (collinear spin-only group). The lowest even polynomial
degree l admitted by this representation gives the d- (l=2), g- (l=4) or
i-wave (l=6) character. We compute it numerically by projecting monomials.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import spglib

from .structure import Crystal

WAVE = {2: "d-wave", 4: "g-wave", 6: "i-wave"}


@dataclass
class MagneticConfig:
    spins: Dict[int, int]                  # site index -> +1 / -1
    label: str = ""

    def magmom(self, n_atoms: int, moment: float = 4.0, nonmag: float = 0.0) -> List[float]:
        return [self.spins.get(i, 0) * moment if i in self.spins else nonmag
                for i in range(n_atoms)]


@dataclass
class Classification:
    kind: str                              # altermagnet / conventional_AFM / ferromagnet / ...
    reason: str
    wave: Optional[str] = None             # d-wave / g-wave / i-wave for altermagnets
    n_preserving: int = 0
    n_reversing: int = 0
    nodal_degree: Optional[int] = None
    reversing_examples: List[str] = field(default_factory=list)

    @property
    def is_altermagnet(self) -> bool:
        return self.kind == "altermagnet"

    def as_dict(self) -> dict:
        d = asdict(self)
        d["is_altermagnet"] = self.is_altermagnet
        return d


# --------------------------------------------------------------------- helpers
def _site_permutation(frac: np.ndarray, R: np.ndarray, t: np.ndarray,
                      types: Sequence[int], tol: float = 1e-3) -> Optional[np.ndarray]:
    img = frac @ R.T + t
    perm = np.full(len(frac), -1)
    for i, x in enumerate(img):
        d = frac - x
        d -= np.round(d)
        hits = np.where((np.linalg.norm(d, axis=1) < tol) & (np.asarray(types) == types[i]))[0]
        if len(hits) != 1:
            return None
        perm[i] = hits[0]
    return perm


def _op_label(R: np.ndarray, t: np.ndarray) -> str:
    det = int(round(np.linalg.det(R)))
    tr = int(round(np.trace(R)))
    # order of the proper part
    P = R * det
    trp = int(round(np.trace(P)))
    n = {3: 1, -1: 2, 0: 3, 1: 4, 2: 6}.get(trp, 0)
    if det > 0:
        name = "E" if n == 1 else f"C{n}"
    else:
        name = {1: "I", 2: "m"}.get(n, f"S{n}")
    tt = np.round(np.mod(t, 1.0), 3)
    tt[np.isclose(tt, 1.0)] = 0.0
    if np.allclose(tt, 0):
        return name
    return f"{{{name}|{tt[0]:g},{tt[1]:g},{tt[2]:g}}}"


def symmetry_operations(crystal: Crystal, symprec: float = 1e-3):
    """Space-group operations of the non-magnetic parent (all magnetic atoms of
    one element are equivalent). Returns rotations (fractional), translations."""
    sym = spglib.get_symmetry(crystal.spglib_cell(), symprec=symprec)
    return sym["rotations"], sym["translations"]


def _cart(R: np.ndarray, lattice: np.ndarray) -> np.ndarray:
    L = lattice.T                          # columns = lattice vectors
    return L @ R @ np.linalg.inv(L)


def _monomials(l: int) -> List[Tuple[int, int, int]]:
    return [(a, b, l - a - b) for a in range(l + 1) for b in range(l + 1 - a)]


def _nodal_degree(Rpres: List[np.ndarray], Rrev: List[np.ndarray],
                  max_l: int = 6, n_k: int = 400, seed: int = 0) -> Optional[int]:
    """Lowest even degree of a homogeneous polynomial f(k) with
    f(Rk)=f(k) (R in H) and f(Rk)=-f(k) (R in A); Rs are Cartesian."""
    rng = np.random.default_rng(seed)
    k = rng.normal(size=(n_k, 3))
    k /= np.linalg.norm(k, axis=1, keepdims=True)
    ops = [(R, 1.0) for R in Rpres] + [(R, -1.0) for R in Rrev]
    for l in range(2, max_l + 1, 2):
        cols = []
        for (a, b, c) in _monomials(l):
            acc = np.zeros(n_k)
            for R, chi in ops:
                kr = k @ R             # (R^T k) == R^{-1} k for orthogonal R
                acc += chi * kr[:, 0] ** a * kr[:, 1] ** b * kr[:, 2] ** c
            cols.append(acc / len(ops))
        M = np.array(cols).T
        s = np.linalg.svd(M, compute_uv=False)
        if s.size and s[0] > 1e-8 and (s > 1e-8 * max(1.0, s[0])).sum() > 0:
            return l
    return None


# ------------------------------------------------------------------ classify
def classify(crystal: Crystal, config: MagneticConfig, symprec: float = 1e-3,
             ops=None) -> Classification:
    spins = config.spins
    net = sum(spins.values())
    if net != 0:
        kind = "ferromagnet" if all(v == 1 for v in spins.values()) or \
            all(v == -1 for v in spins.values()) else "ferrimagnet"
        return Classification(kind, f"net moment {net:+d} (site units)")

    rots, trans = ops if ops is not None else symmetry_operations(crystal, symprec)
    types = [hash(s) for s in crystal.species]
    mag = sorted(spins)
    s_vec = np.array([spins[i] for i in mag])
    pres, rev, examples = [], [], []
    tau_or_pt = None
    for R, t in zip(rots, trans):
        perm = _site_permutation(crystal.frac, R, t, types)
        if perm is None:
            continue
        img = np.array([spins.get(int(perm[i]), 0) for i in mag])
        if np.array_equal(img, s_vec):
            pres.append(R)
        elif np.array_equal(img, -s_vec):
            rev.append(R)
            if len(examples) < 4:
                examples.append(_op_label(R, t))
            if np.array_equal(R, np.eye(3, dtype=int)):
                tau_or_pt = tau_or_pt or f"sublattices related by translation {_op_label(R, t)} (T tau)"
            elif np.array_equal(R, -np.eye(3, dtype=int)):
                tau_or_pt = tau_or_pt or f"sublattices related by inversion {_op_label(R, t)} (PT)"

    if tau_or_pt:
        return Classification("conventional_AFM", tau_or_pt, n_preserving=len(pres),
                              n_reversing=len(rev), reversing_examples=examples)
    if not rev:
        return Classification("compensated_ferrimagnet",
                              "zero net moment but no operation exchanges the sublattices",
                              n_preserving=len(pres))
    Rp = [_cart(R, crystal.lattice) for R in pres]
    Ra = [_cart(R, crystal.lattice) for R in rev]
    l = _nodal_degree(Rp, Ra)
    return Classification("altermagnet",
                          "sublattices related only by rotations/mirrors "
                          f"(e.g. {', '.join(examples)})",
                          wave=WAVE.get(l, f"l={l}" if l else None), nodal_degree=l,
                          n_preserving=len(pres), n_reversing=len(rev),
                          reversing_examples=examples)


# ----------------------------------------------------------------- enumerate
def enumerate_collinear(crystal: Crystal, magnetic: Sequence[str] | None = None,
                        compensated_only: bool = True,
                        max_sites: int = 16) -> List[MagneticConfig]:
    """All +/- patterns on the magnetic sites of this cell, modulo global
    spin flip. With compensated_only, keep zero-net-moment patterns plus the
    FM reference."""
    idx = crystal.magnetic_indices(magnetic)
    if not idx:
        return []
    if len(idx) > max_sites:
        raise ValueError(f"{len(idx)} magnetic sites > max_sites={max_sites}")
    out = [MagneticConfig({i: 1 for i in idx}, label="FM")]
    for bits in itertools.product((1, -1), repeat=len(idx) - 1):
        s = (1,) + bits
        if all(v == 1 for v in s):
            continue
        if compensated_only and sum(s) != 0:
            continue
        out.append(MagneticConfig(dict(zip(idx, s)),
                                  label="".join("+" if v > 0 else "-" for v in s)))
    return out


def unique_by_symmetry(crystal: Crystal, configs: List[MagneticConfig],
                       symprec: float = 1e-3) -> List[MagneticConfig]:
    """Drop configurations equivalent under the parent space group (or global flip)."""
    rots, trans = symmetry_operations(crystal, symprec)
    types = [hash(s) for s in crystal.species]
    perms = [p for R, t in zip(rots, trans)
             if (p := _site_permutation(crystal.frac, R, t, types)) is not None]
    seen, keep = set(), []
    for c in configs:
        mag = sorted(c.spins)
        key = tuple(c.spins[i] for i in mag)
        if key in seen:
            continue
        keep.append(c)
        for p in perms:
            # image config: spin at site p[i] equals spin at i
            img = {int(p[i]): c.spins[i] for i in mag}
            k1 = tuple(img.get(i, 0) for i in mag)
            seen.add(k1)
            seen.add(tuple(-v for v in k1))
    return keep


def screen_crystal(crystal: Crystal, magnetic: Sequence[str] | None = None,
                   symprec: float = 1e-3) -> List[Tuple[MagneticConfig, Classification]]:
    """Enumerate inequivalent compensated configs in this cell and classify each."""
    ops = symmetry_operations(crystal, symprec)
    cfgs = unique_by_symmetry(crystal, enumerate_collinear(crystal, magnetic), symprec)
    return [(c, classify(crystal, c, symprec, ops=ops)) for c in cfgs]
