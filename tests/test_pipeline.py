"""End-to-end CLI test with fake VASP outputs."""
import json
from pathlib import Path

from magscout.cli import main
from magscout.dft import mean_field_TN, spin_splitting
from magscout.rank import read_csv


def _fake_run(d: Path, e0: float, mag: float, split: float = 0.0):
    d.joinpath("OSZICAR").write_text(
        f"  1 F= {e0:.6f} E0= {e0:.6f}  d E =0.0  mag=   {mag:.4f}\n")
    d.joinpath("OUTCAR").write_text(" E-fermi :   5.0000     XC(G=0):  -1.0\n")
    lines = ["  4  4  1  2", "  x", "  x", "  x", "  x", "  16  2  3", ""]
    for k in range(2):
        lines.append(f"  0.0 0.0 {0.25 * k:.4f} 0.5")
        for b, e in enumerate([3.0, 5.0, 7.0]):
            s = split if (k == 1 and b == 1) else 0.0
            lines.append(f"  {b + 1}  {e + s / 2:.4f}  {e - s / 2:.4f}  1.0 1.0")
        lines.append("")
    d.joinpath("EIGENVAL").write_text("\n".join(lines))


def test_mean_field():
    # 2 magnetic atoms, AFM lower by 60 meV/cell -> 30 meV/atom -> ~116 K
    assert abs(mean_field_TN(-10.000, -10.060, 2) - 30 / (3 * 0.08617333262)) < 1e-6


def test_end_to_end(tmp_path, capsys):
    cfg = tmp_path / "c.yaml"
    cfg.write_text("prototypes: [rutile, NiAs]\nmetals: [Mn, Cr]\nanions: [F, Te, Sb]\n")
    known = tmp_path / "known.json"
    known.write_text(json.dumps(["MnTe"]))
    run = tmp_path / "run"
    main(["screen", "-c", str(cfg), "-o", str(run), "--known", str(known)])
    rows = read_csv(run / "screen.csv")
    am = {r["candidate"] for r in rows if r["is_altermagnet"]}
    assert {"MnF2-rutile", "MnTe-NiAs", "CrSb-NiAs"} <= am
    assert [r["novel"] for r in rows if r["candidate"] == "MnTe-NiAs"][0] is False

    main(["prepare-dft", str(run), "--per-job", "4"])
    incar = (run / "dft" / "MnF2-rutile" / "AFM_+-" / "INCAR").read_text()
    assert "MAGMOM = 4 -4 4*0" in incar and "LDAU = .TRUE." in incar
    assert list((run / "dft").glob("submit_*.sh"))

    for cand, (efm, eafm, split) in {"MnTe-NiAs": (-20.0, -20.2, 0.6),
                                      "CrSb-NiAs": (-30.0, -30.4, 0.9),
                                      "MnF2-rutile": (-40.0, -40.05, 0.1)}.items():
        _fake_run(run / "dft" / cand / "FM", efm, 8.0)
        _fake_run(run / "dft" / cand / "AFM_+-", eafm, 0.0, split)
    assert abs(spin_splitting(run / "dft" / "CrSb-NiAs" / "AFM_+-") - 0.9) < 1e-6

    main(["collect", str(run)])
    main(["rank", str(run / "results.csv"), "-o", str(tmp_path / "ranked.csv"),
          "--next-batch", "2"])
    ranked = read_csv(tmp_path / "ranked.csv")
    assert ranked[0]["candidate"] == "CrSb-NiAs"
    assert (run / "dft" / "CrSb-NiAs" / "AFM_+-" / "handoff.json").exists()
