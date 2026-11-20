"""Ab-initio tier: VASP inputs for the configurations that survive the
symmetry screen, SLURM scripts, result parsing, and hand-off to wannagent
(VASP -> Wannier90) and magex (exchange, DMI, MAE, Monte Carlo T_N).
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from .altermagnet import MagneticConfig
from .structure import Crystal

KB_MEV = 0.08617333262  # meV/K

DEFAULT_INCAR = {
    "PREC": "Accurate", "ENCUT": 520, "EDIFF": 1e-6, "ISMEAR": 0, "SIGMA": 0.05,
    "ISPIN": 2, "LORBIT": 11, "LREAL": "Auto", "NELM": 200, "LWAVE": ".FALSE.",
    "LCHARG": ".TRUE.", "LASPH": ".TRUE.", "GGA": "PE",
}
# Dudarev U (eV) for 3d oxides/halides; set to {} to disable.
DEFAULT_U = {"V": 3.25, "Cr": 3.7, "Mn": 3.9, "Fe": 5.3, "Co": 3.32, "Ni": 6.2, "Cu": 4.0}
U_ANIONS = {"O", "F", "Cl", "Br", "S", "Se"}


def kpoints_auto(crystal: Crystal, density: float = 40.0) -> str:
    """Gamma-centred mesh with n_i ~ density / |a_i| (density in Angstrom)."""
    n = [max(1, int(math.ceil(density / np.linalg.norm(v)))) for v in crystal.lattice]
    return f"auto\n0\nGamma\n {n[0]} {n[1]} {n[2]}\n 0 0 0\n"


def _incar_text(tags: Dict) -> str:
    return "".join(f"{k} = {v}\n" for k, v in tags.items())


def _compress(vals: Sequence[float]) -> str:
    out, i = [], 0
    while i < len(vals):
        j = i
        while j + 1 < len(vals) and vals[j + 1] == vals[i]:
            j += 1
        n = j - i + 1
        out.append(f"{n}*{vals[i]:g}" if n > 1 else f"{vals[i]:g}")
        i = j + 1
    return " ".join(out)


def write_vasp(crystal: Crystal, config: MagneticConfig, outdir: Path,
               moment: float = 4.0, potcar_dir: Optional[str] = None,
               incar_extra: Optional[Dict] = None, use_u: bool = True,
               kdensity: float = 40.0) -> Path:
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    order = crystal.grouped_order()
    (outdir / "POSCAR").write_text(crystal.to_poscar(f"{crystal.name} {config.label}", order))
    mag = config.magmom(len(crystal), moment)
    tags = dict(DEFAULT_INCAR)
    tags["SYSTEM"] = f"{crystal.name}_{config.label}"
    tags["MAGMOM"] = _compress([mag[i] for i in order])
    species_seq = []
    for i in order:
        if not species_seq or species_seq[-1] != crystal.species[i]:
            species_seq.append(crystal.species[i])
    if use_u and any(s in U_ANIONS for s in species_seq):
        tags.update({"LDAU": ".TRUE.", "LDAUTYPE": 2, "LMAXMIX": 4,
                     "LDAUL": " ".join("2" if s in DEFAULT_U else "-1" for s in species_seq),
                     "LDAUU": " ".join(f"{DEFAULT_U.get(s, 0.0):g}" for s in species_seq),
                     "LDAUJ": " ".join("0" for _ in species_seq)})
    tags.update(incar_extra or {})
    (outdir / "INCAR").write_text(_incar_text(tags))
    (outdir / "KPOINTS").write_text(kpoints_auto(crystal, kdensity))
    if potcar_dir:
        parts = []
        for s in species_seq:
            for cand in (s + "_pv", s, s + "_sv", s + "_3"):
                p = Path(potcar_dir) / cand / "POTCAR"
                if p.exists():
                    parts.append(p.read_text())
                    break
            else:
                raise FileNotFoundError(f"no POTCAR for {s} under {potcar_dir}")
        (outdir / "POTCAR").write_text("".join(parts))
    (outdir / "magscout.json").write_text(json.dumps(
        {"crystal": crystal.name, "config": config.label, "spins": config.spins,
         "atom_order": order, "meta": crystal.meta}, indent=1))
    return outdir


SLURM_TEMPLATE = """#!/bin/bash
#SBATCH --job-name={job}
#SBATCH --nodes=1
#SBATCH --ntasks={ntasks}
#SBATCH --time={time}
#SBATCH --partition={partition}
#SBATCH --output=%x.%j.out
{modules}
for d in {dirs}; do
  ( cd "$d" && [ -f OSZICAR ] && grep -q "F=" OSZICAR ) && continue
  ( cd "$d" && srun {vasp} > vasp.out 2>&1 )
done
"""


def write_slurm(dirs: List[Path], path: Path, job: str = "magscout", ntasks: int = 40,
                time: str = "12:00:00", partition: str = "batch",
                vasp: str = "vasp_std", modules: str = "module load vasp") -> Path:
    path = Path(path)
    rel = " ".join(str(Path(d).resolve()) for d in dirs)
    path.write_text(SLURM_TEMPLATE.format(job=job, ntasks=ntasks, time=time,
                                          partition=partition, modules=modules,
                                          dirs=rel, vasp=vasp))
    return path


# ------------------------------------------------------------------- parsing
def read_energy(rundir: Path) -> Optional[float]:
    """Final total energy (E0, eV) from OSZICAR."""
    p = Path(rundir) / "OSZICAR"
    if not p.exists():
        return None
    e = None
    for line in p.read_text().splitlines():
        m = re.search(r"E0=\s*([-\d.E+]+)", line)
        if m:
            e = float(m.group(1))
    return e


def read_magnetization(rundir: Path) -> Optional[float]:
    p = Path(rundir) / "OSZICAR"
    if not p.exists():
        return None
    mm = None
    for line in p.read_text().splitlines():
        m = re.search(r"mag=\s*([-\d.E+]+)", line)
        if m:
            mm = float(m.group(1))
    return mm


def read_fermi(rundir: Path) -> Optional[float]:
    p = Path(rundir) / "OUTCAR"
    if not p.exists():
        return None
    ef = None
    for line in p.read_text(errors="ignore").splitlines():
        if "E-fermi" in line:
            ef = float(line.split()[2])
    return ef


def spin_splitting(rundir: Path, window: float = 1.0, efermi: Optional[float] = None) -> Optional[float]:
    """Max |E_up - E_dn| (eV) for bands within +-window of E_F, pairing bands by
    index (standard high-throughput proxy). Reads EIGENVAL (ISPIN=2)."""
    p = Path(rundir) / "EIGENVAL"
    if not p.exists():
        return None
    ef = efermi if efermi is not None else read_fermi(rundir)
    lines = p.read_text().splitlines()
    nk, nb = int(lines[5].split()[1]), int(lines[5].split()[2])
    i, best = 6, 0.0
    for _ in range(nk):
        while not lines[i].strip():
            i += 1
        i += 1
        for b in range(nb):
            f = lines[i + b].split()
            if len(f) < 3:
                return None
            up, dn = float(f[1]), float(f[2])
            if ef is None or abs(0.5 * (up + dn) - ef) <= window:
                best = max(best, abs(up - dn))
        i += nb
    return best


def mean_field_TN(E_fm: float, E_afm: float, n_mag: int) -> float:
    """Ranking proxy only. Classical two-sublattice Heisenberg with pairs counted
    once: E_FM - E_AFM = J0 S^2 per magnetic atom, k_B T_MF = J0 S^2 / 3.
    Mean field overestimates; magex Monte Carlo replaces this for the shortlist."""
    dE_meV = (E_fm - E_afm) / n_mag * 1000.0
    return dE_meV / (3.0 * KB_MEV)


# ------------------------------------------------------------------ hand-off
def handoff_manifest(rundir: Path, wannagent_cmd: str = "wannagent run --dir {dir}",
                     magex_cmd: str = "magex run --wannier {dir}/wannier --mc") -> Dict:
    """Commands for the downstream codes. Command templates are configurable
    because both tools are under active development; the manifest is written
    next to the run so a SLURM array or the agent can pick it up."""
    d = str(Path(rundir).resolve())
    man = {"rundir": d, "wannagent": wannagent_cmd.format(dir=d),
           "magex": magex_cmd.format(dir=d)}
    (Path(rundir) / "handoff.json").write_text(json.dumps(man, indent=1))
    return man
