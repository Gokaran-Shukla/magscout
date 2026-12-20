# magscout

An end-to-end pipeline that combines **ab-initio calculations, machine learning and natural-language processing** to discover new **altermagnets** across a large chemical space.

```
 literature (txt/abstracts) ──► [NLP]  local LLM (Ollama) → validated records ─┐ known compounds,
                                                                               │ experimental T_N
 prototypes × elements ──► [generate] charge-balanced, bond-length pre-scaled  │
                │                                                              ▼
                └──► [symmetry screen] spin-group classification ──► altermagnet? d/g/i-wave? novel?
                          │  (thousands of structures per minute, no DFT)
                          ▼
                     [MLIP] CHGNet / MACE relax + E_hull (optional)
                          ▼
                     [DFT]  VASP FM + AFM configs (SLURM)  ──► T_N proxy, spin splitting
                          ▼
                     [physics] wannagent → Wannier90 → magex (J, DMI, MAE, Monte Carlo T_N)
                          ▼
                     [rank + active learning] score, pick next DFT batch ──┐
                          ▲────────────────────────────────────────────────┘
```

## Core: the altermagnet classifier

For a collinear order {s_i = ±1} on the magnetic sites, every operation of the non-magnetic space group either keeps the order (subgroup **H**), reverses it (coset **A**, combined with a spin flip), or is broken by it. Then:

| condition | class |
|---|---|
| net moment ≠ 0 | ferro/ferrimagnet |
| some reversing operation is a pure translation (Tτ) or contains inversion (PT) | conventional AFM (Kramers degenerate) |
| reversing operations exist, none of the above | **altermagnet** |
| no reversing operations, zero net moment | compensated ferrimagnet |

The non-relativistic spin splitting Δ(k) satisfies Δ(Rk) = +Δ(k) for R ∈ H, −Δ(k) for R ∈ A, and Δ(k) = Δ(−k). The code projects homogeneous polynomials of degree l = 2, 4, 6 onto this representation. The lowest surviving l gives **d-, g- or i-wave**.

Validated against the known cases (see `tests/`):

| compound | result |
|---|---|
| RuO₂, MnF₂ (rutile) | altermagnet, d-wave |
| MnTe, CrSb (NiAs) | altermagnet, g-wave |
| corundum, 4 sites | α-Fe₂O₃-type order → altermagnet, g-wave; the other two (incl. Cr₂O₃-type) → PT-symmetric AFM |
| bcc two-site AFM | conventional (translation) |

The result does not depend on cell orientation or supercell choice.

## Install

```bash
pip install -e .            # numpy + spglib + pyyaml only
pip install -e .[mlip]      # + CHGNet / pymatgen for the MLIP stage
pytest -q
```

## Usage (Ibex)

```bash
# 1. literature -> known compounds + experimental ordering temperatures
ollama serve &                                   # on a GPU node
magscout extract papers/ -o literature --model llama3.1:8b
#    (without --model a regex baseline is used)

# 2. generate + symmetry screen (seconds for ~300 compounds)
magscout screen -c examples/config.yaml -o run --known literature/known_formulas.json
#    add --supercell 1x1x2 to allow orders that double the cell; --poscar *.vasp for your own structures

# 3. VASP inputs (FM reference + every altermagnetic order), DFT+U for ionic compounds
magscout prepare-dft run --potcar-dir /home/shuklagn/potpaw_PBE --per-job 6 --ntasks 40
for s in run/dft/submit_*.sh; do sbatch $s; done

# 4. parse: E_FM, E_AFM, mean-field T_N proxy, spin splitting near E_F;
#    writes handoff.json (wannagent / magex commands) for AFM-ground-state runs
magscout collect run

# 5. rank and choose the next batch
magscout rank run/results.csv -o ranked.csv --next-batch 10
```

The default `examples/config.yaml` (3 prototypes × 13 metals × 11 anions) yields 284 charge-balanced compounds and 738 configurations. Of these, 284 altermagnetic orders (99 d-wave rutile, 185 g-wave NiAs/corundum) pass to the DFT stage. The whole screen takes about 5 s on one core.

## Modules

| module | role |
|---|---|
| `structure.py` | light `Crystal` class, POSCAR I/O, primitive/supercell |
| `prototypes.py` | rutile, NiAs, corundum (+ bcc control); substitution, charge balance, lattice pre-scaling |
| `altermagnet.py` | configuration enumeration, symmetry-unique reduction, spin-group classification, d/g/i-wave |
| `nlp.py` | Ollama JSON-mode extraction, schema normalisation, °C→K, **evidence-in-text check against hallucination**, regex baseline |
| `mlip.py` | CHGNet / MACE relaxation, E_hull vs. user reference entries |
| `dft.py` | VASP inputs (MAGMOM, DFT+U, k-mesh), SLURM, OSZICAR/OUTCAR/EIGENVAL parsing, hand-off manifests |
| `rank.py` | multi-objective score, UCB batch selection for active learning |

## Caveats in v0.1

- The mean-field T_N is a ranking proxy (k_B T = ΔE/3 per magnetic atom, classical, overestimates). Shortlisted compounds get `magex` Monte Carlo.
- Spin splitting pairs up/down bands by index on the SCF k-mesh. For the paper figures, use a dense grid or band path away from the nodal planes.
- Enumeration is done within the given cell. Use `--supercell` for orders with a larger magnetic cell.
- The `wannagent`/`magex` command templates in `dft.handoff_manifest` should be matched to the current CLIs of those packages.

## Roadmap

1. More prototypes: perovskites, MnP, kagome 166, layered vdW (2D altermagnets), anti-perovskites; Materials Project / Alexandria structures as input.
2. GNN property models (moment, ΔE_FM−AFM, T_N) trained on DFT and NLP data, with ensemble uncertainty feeding `select_for_dft`.
3. SOC stage: anomalous Hall / spin-splitter conductivity tensors via SymPhase + Wannier.
4. LLM agent wrapping the CLI for unattended campaigns on Ibex/Shaheen.

MIT licence. Gokaran Shukla.

## Author

**Gokaran Shukla** — computational condensed matter physicist

[GitHub](https://github.com/Gokaran-Shukla) · [Website](https://gokaran-shukla.github.io) · [Google Scholar](https://scholar.google.com/citations?user=ChR9ktYAAAAJ) · [ORCID](https://orcid.org/0000-0001-9332-3332)
