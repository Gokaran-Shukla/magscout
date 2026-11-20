"""Minimal crystal container with POSCAR I/O.

Kept dependency-light on purpose (numpy + spglib only) so the symmetry
pre-screen can run over 10^5 candidates on a login node without pymatgen.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Sequence

import numpy as np

# Elements treated as magnetic by default (3d, 4d/5d with known moments, 4f).
MAGNETIC_ELEMENTS = {
    "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu",
    "Mo", "Ru", "Rh", "Os", "Ir",
    "Ce", "Pr", "Nd", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb",
}

_Z = {s: i + 1 for i, s in enumerate(
    "H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni "
    "Cu Zn Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe "
    "Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au "
    "Hg Tl Pb Bi Po At Rn".split())}


def atomic_number(symbol: str) -> int:
    return _Z[symbol]


@dataclass
class Crystal:
    lattice: np.ndarray            # 3x3, rows are lattice vectors (Angstrom)
    frac: np.ndarray               # Nx3 fractional coordinates
    species: List[str]             # N element symbols
    name: str = ""
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        self.lattice = np.asarray(self.lattice, float).reshape(3, 3)
        self.frac = np.mod(np.asarray(self.frac, float).reshape(-1, 3), 1.0)
        self.species = list(self.species)
        if len(self.species) != len(self.frac):
            raise ValueError("species and frac length mismatch")

    # ------------------------------------------------------------------ basic
    def __len__(self) -> int:
        return len(self.species)

    @property
    def formula(self) -> str:
        from collections import Counter
        from math import gcd
        from functools import reduce
        c = Counter(self.species)
        g = reduce(gcd, c.values())
        order = sorted(c, key=lambda s: (s not in MAGNETIC_ELEMENTS, atomic_number(s)))
        return "".join(f"{s}{c[s] // g if c[s] // g > 1 else ''}" for s in order)

    @property
    def volume(self) -> float:
        return float(abs(np.linalg.det(self.lattice)))

    def magnetic_indices(self, magnetic: Sequence[str] | None = None) -> List[int]:
        mags = set(magnetic) if magnetic else MAGNETIC_ELEMENTS
        return [i for i, s in enumerate(self.species) if s in mags]

    def spglib_cell(self):
        return (self.lattice, self.frac, [atomic_number(s) for s in self.species])

    def replace_species(self, mapping: dict, name: str | None = None) -> "Crystal":
        return Crystal(self.lattice.copy(), self.frac.copy(),
                       [mapping.get(s, s) for s in self.species],
                       name=name or self.name, meta=dict(self.meta))

    def scaled(self, factor: float) -> "Crystal":
        """Isotropic scaling of lattice vectors by `factor`."""
        return Crystal(self.lattice * factor, self.frac.copy(), list(self.species),
                       name=self.name, meta=dict(self.meta))

    def primitive(self, symprec: float = 1e-3) -> "Crystal":
        import spglib
        out = spglib.standardize_cell(self.spglib_cell(), to_primitive=True,
                                      no_idealize=True, symprec=symprec)
        if out is None:
            return self
        lat, pos, nums = out
        inv = {v: k for k, v in _Z.items()}
        return Crystal(lat, pos, [inv[int(n)] for n in nums], name=self.name,
                       meta=dict(self.meta))

    def supercell(self, diag: Sequence[int]) -> "Crystal":
        na, nb, nc = diag
        fr, sp = [], []
        for i in range(na):
            for j in range(nb):
                for k in range(nc):
                    for x, s in zip(self.frac, self.species):
                        fr.append((x + [i, j, k]) / [na, nb, nc])
                        sp.append(s)
        lat = self.lattice * np.array([[na], [nb], [nc]])
        return Crystal(lat, fr, sp, name=self.name, meta=dict(self.meta))

    def spacegroup(self, symprec: float = 1e-3) -> str:
        import spglib
        return spglib.get_spacegroup(self.spglib_cell(), symprec=symprec) or "?"

    # -------------------------------------------------------------------- I/O
    def to_poscar(self, comment: str | None = None, order: Sequence[int] | None = None) -> str:
        """VASP5 POSCAR. Atoms grouped by species (VASP requirement); `order`
        optionally fixes the atom order (used to keep MAGMOM aligned)."""
        idx = list(order) if order is not None else self.grouped_order()
        groups: List[tuple] = []
        for i in idx:
            if groups and groups[-1][0] == self.species[i]:
                groups[-1][1].append(i)
            else:
                groups.append((self.species[i], [i]))
        lines = [comment or self.name or self.formula, "1.0"]
        lines += ["  " + " ".join(f"{v:16.10f}" for v in row) for row in self.lattice]
        lines.append("  " + " ".join(g[0] for g in groups))
        lines.append("  " + " ".join(str(len(g[1])) for g in groups))
        lines.append("Direct")
        for _, members in groups:
            for i in members:
                lines.append("  " + " ".join(f"{v:14.10f}" for v in self.frac[i]))
        return "\n".join(lines) + "\n"

    def grouped_order(self) -> List[int]:
        seen: List[str] = []
        for s in self.species:
            if s not in seen:
                seen.append(s)
        return [i for s in seen for i, t in enumerate(self.species) if t == s]

    @classmethod
    def from_poscar(cls, path_or_text: str | Path) -> "Crystal":
        p = Path(str(path_or_text))
        text = p.read_text() if (len(str(path_or_text)) < 4096 and p.exists()) else str(path_or_text)
        ln = [l.strip() for l in text.strip().splitlines()]
        scale = float(ln[1].split()[0])
        lat = np.array([[float(x) for x in ln[i].split()[:3]] for i in (2, 3, 4)]) * scale
        syms = ln[5].split()
        counts = [int(x) for x in ln[6].split()]
        k = 7
        if ln[k][0] in "sS":
            k += 1
        cart = ln[k][0] in "cCkK"
        n = sum(counts)
        xyz = np.array([[float(x) for x in ln[k + 1 + i].split()[:3]] for i in range(n)])
        if cart:
            xyz = np.linalg.solve(lat.T, (xyz * scale).T).T
        species = [s for s, c in zip(syms, counts) for _ in range(c)]
        return cls(lat, xyz, species, name=ln[0])
