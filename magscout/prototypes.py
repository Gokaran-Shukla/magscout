"""Structural prototypes that host collinear compensated magnets, and
element substitution to build the candidate space.

Each prototype records the reference compound, its magnetic (M) and anion (X)
sites, and a reference bond length so substituted lattices can be pre-scaled
before the MLIP relaxation step.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Dict, Iterable, Iterator, List, Sequence, Tuple

import numpy as np

from .structure import Crystal


def _hex(a: float, c: float) -> np.ndarray:
    return np.array([[a, 0, 0], [-a / 2, a * np.sqrt(3) / 2, 0], [0, 0, c]])


def rutile(a=4.492, c=3.107, u=0.3058, M="Ru", X="O") -> Crystal:
    """P4_2/mnm, e.g. RuO2, MnF2, NiF2 (two M per cell)."""
    fr = [[0, 0, 0], [0.5, 0.5, 0.5],
          [u, u, 0], [-u, -u, 0], [0.5 + u, 0.5 - u, 0.5], [0.5 - u, 0.5 + u, 0.5]]
    return Crystal(np.diag([a, a, c]), fr, [M, M, X, X, X, X], name=f"{M}{X}2-rutile",
                   meta={"prototype": "rutile"})


def nias(a=4.148, c=6.711, M="Mn", X="Te") -> Crystal:
    """P6_3/mmc NiAs type, e.g. MnTe, CrSb (two M per cell)."""
    fr = [[0, 0, 0], [0, 0, 0.5], [1 / 3, 2 / 3, 0.25], [2 / 3, 1 / 3, 0.75]]
    return Crystal(_hex(a, c), fr, [M, M, X, X], name=f"{M}{X}-NiAs",
                   meta={"prototype": "NiAs"})


def corundum(a=5.035, c=13.747, z=0.3553, x=0.3059, M="Fe", X="O") -> Crystal:
    """R-3c corundum, e.g. alpha-Fe2O3, Cr2O3. Returned as the rhombohedral
    primitive cell (4 M, 6 X)."""
    m0 = [[0, 0, z], [0, 0, -z + 0.5], [0, 0, -z], [0, 0, z + 0.5]]
    o0 = [[x, 0, 0.25], [0, x, 0.25], [-x, -x, 0.25],
          [-x, 0, 0.75], [0, -x, 0.75], [x, x, 0.75]]
    cents = [[0, 0, 0], [2 / 3, 1 / 3, 1 / 3], [1 / 3, 2 / 3, 2 / 3]]
    fr, sp = [], []
    for t in cents:
        for p in m0:
            fr.append(np.add(p, t)); sp.append(M)
        for p in o0:
            fr.append(np.add(p, t)); sp.append(X)
    hexcell = Crystal(_hex(a, c), fr, sp, name=f"{M}2{X}3-corundum",
                      meta={"prototype": "corundum"})
    prim = hexcell.primitive()
    prim.meta = {"prototype": "corundum"}
    return prim


def cscl_afm(a=2.87, M="Fe") -> Crystal:
    """Control: bcc M in a doubled (CsCl-like) cell. The two sublattices are
    related by a pure translation, so AFM order here is NOT altermagnetic."""
    return Crystal(np.eye(3) * a, [[0, 0, 0], [0.5, 0.5, 0.5]], [M, M],
                   name=f"{M}-bcc-2site", meta={"prototype": "bcc2"})


@dataclass(frozen=True)
class Prototype:
    name: str
    builder: callable
    ref_M: str
    ref_X: str
    stoich: Tuple[int, int]          # (n_M, n_X) in formula unit
    kwargs: Tuple = ()

    def build(self, M: str, X: str, scale: float = 1.0) -> Crystal:
        c = self.builder(M=self.ref_M, X=self.ref_X, **dict(self.kwargs))
        c = c.replace_species({self.ref_M: M, self.ref_X: X},
                              name=f"{M}{self.stoich[0] if self.stoich[0] > 1 else ''}"
                                   f"{X}{self.stoich[1] if self.stoich[1] > 1 else ''}-{self.name}")
        c.meta.update({"prototype": self.name, "M": M, "X": X})
        return c.scaled(scale)


PROTOTYPES: Dict[str, Prototype] = {
    "rutile": Prototype("rutile", rutile, "Ru", "O", (1, 2)),
    "NiAs": Prototype("NiAs", nias, "Mn", "Te", (1, 1)),
    "corundum": Prototype("corundum", corundum, "Fe", "O", (2, 3)),
}

# Covalent radii (Angstrom, Cordero 2008, high-spin where relevant) for lattice pre-scaling.
COVALENT_RADII = {
    "Ti": 1.60, "V": 1.53, "Cr": 1.39, "Mn": 1.61, "Fe": 1.52, "Co": 1.50, "Ni": 1.24,
    "Cu": 1.32, "Mo": 1.54, "Ru": 1.46, "Rh": 1.42, "Os": 1.44, "Ir": 1.41,
    "O": 0.66, "S": 1.05, "Se": 1.20, "Te": 1.38, "F": 0.57, "Cl": 1.02, "Br": 1.20,
    "N": 0.71, "P": 1.07, "As": 1.19, "Sb": 1.39, "Bi": 1.48, "Ge": 1.20, "Sn": 1.39,
}

# Common oxidation states, used for a cheap charge-neutrality filter.
OXIDATION = {
    "Ti": (2, 3, 4), "V": (2, 3, 4, 5), "Cr": (2, 3, 4, 6), "Mn": (2, 3, 4), "Fe": (2, 3),
    "Co": (2, 3), "Ni": (2, 3), "Cu": (1, 2), "Mo": (3, 4, 6), "Ru": (3, 4), "Rh": (3, 4),
    "Os": (4,), "Ir": (3, 4),
    "O": (-2,), "S": (-2,), "Se": (-2,), "Te": (-2,), "F": (-1,), "Cl": (-1,), "Br": (-1,),
    "N": (-3,), "P": (-3,), "As": (-3,), "Sb": (-3,), "Bi": (-3,),
}
# Anions for which intermetallic / pnictide bonding makes formal charges meaningless.
METALLIC_ANIONS = {"Sb", "Bi", "As", "Ge", "Sn", "Te"}


def charge_balanced(M: str, X: str, stoich: Tuple[int, int]) -> bool:
    if X in METALLIC_ANIONS:
        return True
    nM, nX = stoich
    return any(nM * qm + nX * qx == 0
               for qm in OXIDATION.get(M, ()) for qx in OXIDATION.get(X, ()))


def generate_candidates(prototypes: Iterable[str],
                        metals: Sequence[str],
                        anions: Sequence[str],
                        require_charge_balance: bool = True) -> Iterator[Crystal]:
    """Enumerate prototype x metal x anion substitutions, pre-scaled by bond length."""
    for pname in prototypes:
        p = PROTOTYPES[pname]
        r0 = COVALENT_RADII[p.ref_M] + COVALENT_RADII[p.ref_X]
        for M, X in itertools.product(metals, anions):
            if require_charge_balance and not charge_balanced(M, X, p.stoich):
                continue
            r = COVALENT_RADII.get(M, 1.4) + COVALENT_RADII.get(X, 1.0)
            yield p.build(M, X, scale=r / r0)
