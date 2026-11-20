"""ML pre-screen: universal interatomic potential relaxation + stability.

Optional dependency. Supports CHGNet (also predicts site magnetic moments,
useful to drop candidates that relax to a non-magnetic state) and MACE-MP.
Hull distances use pymatgen with reference entries you supply (e.g. from
SymPhase or a Materials Project download) so this works offline on Ibex.
"""
from __future__ import annotations

from typing import Dict, List, Optional

from .structure import Crystal


def _to_pmg(c: Crystal):
    from pymatgen.core import Structure, Lattice
    return Structure(Lattice(c.lattice), c.species, c.frac)


def _from_pmg(s, like: Crystal) -> Crystal:
    return Crystal(s.lattice.matrix, s.frac_coords, [str(x.specie) for x in s],
                   name=like.name, meta=dict(like.meta))


class MLIPRelaxer:
    def __init__(self, model: str = "chgnet", fmax: float = 0.05, steps: int = 300):
        self.model, self.fmax, self.steps = model, fmax, steps
        if model == "chgnet":
            from chgnet.model import StructOptimizer  # noqa: F401
        elif model == "mace":
            from mace.calculators import mace_mp  # noqa: F401
        else:
            raise ValueError(model)

    def relax(self, c: Crystal) -> Dict:
        s = _to_pmg(c)
        if self.model == "chgnet":
            from chgnet.model import StructOptimizer
            res = StructOptimizer().relax(s, fmax=self.fmax, steps=self.steps, verbose=False)
            fs = res["final_structure"]
            e = float(res["trajectory"].energies[-1])
            mags = [float(m) for m in fs.site_properties.get("magmom", [])]
            return {"crystal": _from_pmg(fs, c), "energy_eV": e,
                    "energy_per_atom": e / len(fs), "magmoms": mags}
        from ase.optimize import FIRE
        from ase.filters import FrechetCellFilter
        from mace.calculators import mace_mp
        from pymatgen.io.ase import AseAtomsAdaptor
        atoms = AseAtomsAdaptor.get_atoms(s)
        atoms.calc = mace_mp(model="medium", default_dtype="float64")
        FIRE(FrechetCellFilter(atoms), logfile=None).run(fmax=self.fmax, steps=self.steps)
        e = float(atoms.get_potential_energy())
        return {"crystal": _from_pmg(AseAtomsAdaptor.get_structure(atoms), c),
                "energy_eV": e, "energy_per_atom": e / len(atoms), "magmoms": []}


def e_above_hull(c: Crystal, energy_eV: float, reference_entries: List) -> Optional[float]:
    """reference_entries: pymatgen ComputedEntry list computed with the SAME
    method (same MLIP, or same DFT settings) as `energy_eV`."""
    from pymatgen.analysis.phase_diagram import PhaseDiagram
    from pymatgen.entries.computed_entries import ComputedEntry
    entry = ComputedEntry(_to_pmg(c).composition, energy_eV)
    pd = PhaseDiagram(list(reference_entries) + [entry])
    return float(pd.get_e_above_hull(entry))
