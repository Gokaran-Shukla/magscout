"""magscout command line.

  magscout screen       generate prototype substitutions + symmetry screen
  magscout extract      literature mining (local LLM via Ollama, or regex)
  magscout prepare-dft  VASP inputs + SLURM scripts for altermagnet candidates
  magscout collect      parse finished runs -> T_N proxy, spin splitting
  magscout rank         score and rank; pick next active-learning batch
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .altermagnet import MagneticConfig, screen_crystal
from .dft import (handoff_manifest, mean_field_TN, read_energy, read_magnetization,
                  spin_splitting, write_slurm, write_vasp)
from .nlp import OllamaClient, canonical_formula, extract, known_compounds
from .prototypes import generate_candidates
from .rank import Weights, rank, read_csv, select_for_dft, write_csv
from .structure import Crystal


def _load_config(path):
    if not path:
        return {}
    import yaml
    return yaml.safe_load(Path(path).read_text()) or {}


# ------------------------------------------------------------------- screen
def cmd_screen(a):
    cfg = _load_config(a.config)
    out = Path(a.out); (out / "candidates").mkdir(parents=True, exist_ok=True)
    crystals = []
    if a.poscar:
        crystals = [Crystal.from_poscar(p) for p in a.poscar]
        for c, p in zip(crystals, a.poscar):
            c.name = c.name if c.name and " " not in c.name else Path(p).stem
            c.meta.setdefault("prototype", "user")
    else:
        crystals = list(generate_candidates(
            cfg.get("prototypes", ["rutile", "NiAs", "corundum"]),
            cfg.get("metals", ["V", "Cr", "Mn", "Fe", "Co", "Ni", "Ru"]),
            cfg.get("anions", ["O", "F", "S", "Se", "Te", "Sb", "N"]),
            cfg.get("charge_balance", True)))
    known = set()
    if a.known:
        known = set(json.loads(Path(a.known).read_text()))
    rows = []
    for c in crystals:
        if a.supercell:
            c = c.supercell([int(x) for x in a.supercell.split("x")])
        cdir = out / "candidates" / c.name
        cdir.mkdir(parents=True, exist_ok=True)
        (cdir / "POSCAR").write_text(c.to_poscar())
        sg = c.spacegroup()
        novel = canonical_formula(c.formula) not in known if known else None
        for cfg_, cl in screen_crystal(c, cfg.get("magnetic_elements")):
            rows.append({"candidate": c.name, "formula": c.formula,
                         "prototype": c.meta.get("prototype"), "spacegroup": sg,
                         "n_mag": len(cfg_.spins), "config": cfg_.label,
                         "spins": json.dumps(cfg_.spins), "kind": cl.kind,
                         "wave": cl.wave, "is_altermagnet": cl.is_altermagnet,
                         "novel": novel, "reason": cl.reason})
    write_csv(rows, out / "screen.csv")
    n_am = sum(r["is_altermagnet"] for r in rows)
    n_c = len({r["candidate"] for r in rows if r["is_altermagnet"]})
    print(f"{len(crystals)} crystals, {len(rows)} configurations, "
          f"{n_am} altermagnetic configurations in {n_c} compounds -> {out/'screen.csv'}")


# ------------------------------------------------------------------ extract
def cmd_extract(a):
    texts = []
    for p in a.texts:
        p = Path(p)
        files = sorted(p.glob("*.txt")) if p.is_dir() else [p]
        texts += [(f.name, f.read_text(errors="ignore")) for f in files]
    llm = OllamaClient(a.model, a.host) if a.model else None
    recs = extract(texts, llm)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / "records.json").write_text(json.dumps([r.as_dict() for r in recs], indent=1))
    (out / "known_formulas.json").write_text(json.dumps(sorted(known_compounds(recs))))
    print(f"{len(texts)} texts -> {len(recs)} records -> {out/'records.json'}")


# -------------------------------------------------------------- prepare-dft
def cmd_prepare(a):
    root = Path(a.screen_dir)
    rows = read_csv(root / "screen.csv")
    targets = {}
    for r in rows:
        if r["is_altermagnet"]:
            targets.setdefault(r["candidate"], []).append(r)
    if a.max_candidates:
        targets = dict(list(targets.items())[: a.max_candidates])
    run_dirs = []
    for cand, rs in targets.items():
        c = Crystal.from_poscar(root / "candidates" / cand / "POSCAR")
        c.name = cand
        mags = c.magnetic_indices()
        fm = MagneticConfig({i: 1 for i in mags}, "FM")
        run_dirs.append(write_vasp(c, fm, root / "dft" / cand / "FM",
                                   moment=a.moment, potcar_dir=a.potcar_dir))
        for r in rs:
            spins = {int(k): v for k, v in json.loads(r["spins"]).items()}
            cfg = MagneticConfig(spins, r["config"])
            run_dirs.append(write_vasp(c, cfg, root / "dft" / cand / f"AFM_{r['config']}",
                                       moment=a.moment, potcar_dir=a.potcar_dir))
    scripts = []
    for k in range(0, len(run_dirs), a.per_job):
        chunk = run_dirs[k:k + a.per_job]
        scripts.append(write_slurm(chunk, root / "dft" / f"submit_{k // a.per_job:03d}.sh",
                                   job=f"msc{k // a.per_job:03d}", ntasks=a.ntasks,
                                   partition=a.partition, time=a.time))
    print(f"{len(targets)} candidates, {len(run_dirs)} VASP runs, {len(scripts)} SLURM scripts "
          f"in {root/'dft'}")


# ------------------------------------------------------------------ collect
def cmd_collect(a):
    root = Path(a.screen_dir)
    screen = read_csv(root / "screen.csv")
    meta = {r["candidate"]: r for r in screen if r["is_altermagnet"]}
    rows = []
    for cdir in sorted((root / "dft").glob("*/")):
        if not (cdir / "FM").exists():
            continue
        e_fm = read_energy(cdir / "FM")
        info = meta.get(cdir.name, {})
        for adir in sorted(cdir.glob("AFM_*")):
            e_afm = read_energy(adir)
            n_mag = info.get("n_mag") or 2
            row = {"candidate": cdir.name, "config": adir.name[4:],
                   "formula": info.get("formula"), "prototype": info.get("prototype"),
                   "wave": info.get("wave"), "is_altermagnet": True,
                   "novel": info.get("novel"), "E_FM": e_fm, "E_AFM": e_afm,
                   "AFM_ground": None, "T_N_K": None,
                   "net_mag": read_magnetization(adir),
                   "spin_split_eV": spin_splitting(adir)}
            if e_fm is not None and e_afm is not None:
                row["AFM_ground"] = e_afm < e_fm
                row["T_N_K"] = round(mean_field_TN(e_fm, e_afm, n_mag), 1)
                if row["AFM_ground"]:
                    handoff_manifest(adir)
            rows.append(row)
    write_csv(rows, root / "results.csv")
    print(f"{len(rows)} configurations parsed -> {root/'results.csv'}")


# --------------------------------------------------------------------- rank
def cmd_rank(a):
    rows = read_csv(Path(a.results))
    rows = [r for r in rows if r.get("AFM_ground") in (True, None)]
    w = Weights(hull_max=a.hull_max)
    ranked = rank(rows, w)
    write_csv(ranked, Path(a.out))
    print(f"{len(ranked)} ranked -> {a.out}")
    for r in ranked[: a.top]:
        print(f"  {r['score']:7.3f}  {r['candidate']:<24} {r.get('config',''):<6} "
              f"{r.get('wave') or '':<7} T_N~{r.get('T_N_K')}  split={r.get('spin_split_eV')}")
    if a.next_batch:
        nb = select_for_dft(ranked, a.next_batch)
        print("next DFT batch:", ", ".join(r["candidate"] for r in nb))


def main(argv=None):
    p = argparse.ArgumentParser("magscout", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("screen"); s.set_defaults(fn=cmd_screen)
    s.add_argument("-c", "--config"); s.add_argument("-o", "--out", default="run")
    s.add_argument("--poscar", nargs="*", help="screen user POSCARs instead of prototypes")
    s.add_argument("--known", help="known_formulas.json from `extract` (novelty flag)")
    s.add_argument("--supercell", help="e.g. 1x1x2 to allow orders that double the cell")

    s = sub.add_parser("extract"); s.set_defaults(fn=cmd_extract)
    s.add_argument("texts", nargs="+", help=".txt files or folders of them")
    s.add_argument("-o", "--out", default="literature")
    s.add_argument("--model", help="Ollama model, e.g. llama3.1:8b (omit for regex)")
    s.add_argument("--host", default="http://localhost:11434")

    s = sub.add_parser("prepare-dft"); s.set_defaults(fn=cmd_prepare)
    s.add_argument("screen_dir"); s.add_argument("--potcar-dir")
    s.add_argument("--moment", type=float, default=4.0)
    s.add_argument("--max-candidates", type=int)
    s.add_argument("--per-job", type=int, default=6)
    s.add_argument("--ntasks", type=int, default=40)
    s.add_argument("--partition", default="batch"); s.add_argument("--time", default="24:00:00")

    s = sub.add_parser("collect"); s.set_defaults(fn=cmd_collect)
    s.add_argument("screen_dir")

    s = sub.add_parser("rank"); s.set_defaults(fn=cmd_rank)
    s.add_argument("results"); s.add_argument("-o", "--out", default="ranked.csv")
    s.add_argument("--hull-max", type=float, default=0.2)
    s.add_argument("--top", type=int, default=20)
    s.add_argument("--next-batch", type=int, default=0)

    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
