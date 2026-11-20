import numpy as np
import pytest

from magscout.altermagnet import MagneticConfig, classify, screen_crystal
from magscout.prototypes import cscl_afm, corundum, generate_candidates, nias, rutile
from magscout.structure import Crystal


def _afm(c):
    res = [cl for cfg, cl in screen_crystal(c) if cfg.label != "FM"]
    assert len(res) >= 1
    return res


@pytest.mark.parametrize("c,wave", [
    (rutile(), "d-wave"),                                        # RuO2
    (rutile(M="Mn", X="F", a=4.873, c=3.310, u=0.305), "d-wave"),  # MnF2
    (nias(), "g-wave"),                                          # MnTe
    (nias(M="Cr", X="Sb", a=4.12, c=5.47), "g-wave"),            # CrSb
])
def test_known_altermagnets(c, wave):
    (cl,) = _afm(c)
    assert cl.is_altermagnet
    assert cl.wave == wave


def test_bcc_two_site_is_conventional():
    (cl,) = _afm(cscl_afm())
    assert cl.kind == "conventional_AFM" and "translation" in cl.reason


def test_corundum_hematite_vs_cr2o3():
    # Three compensated orders on 4 sites: one altermagnetic (alpha-Fe2O3 type,
    # g-wave), two PT-symmetric (incl. the magnetoelectric Cr2O3 type).
    res = _afm(corundum())
    kinds = sorted(cl.kind for cl in res)
    assert kinds == ["altermagnet", "conventional_AFM", "conventional_AFM"]
    am = [cl for cl in res if cl.is_altermagnet][0]
    assert am.wave == "g-wave"
    assert all("PT" in cl.reason for cl in res if not cl.is_altermagnet)


def test_ferro_and_ferri():
    c = rutile()
    m = c.magnetic_indices()
    assert classify(c, MagneticConfig({m[0]: 1, m[1]: 1})).kind == "ferromagnet"
    c3 = nias().supercell([1, 1, 2])
    mm = c3.magnetic_indices()
    cl = classify(c3, MagneticConfig(dict(zip(mm, [1, 1, 1, -1]))))
    assert cl.kind == "ferrimagnet"


def test_supercell_invariance():
    # A doubled MnTe cell must still contain the altermagnetic order.
    big = nias().supercell([1, 1, 2])
    kinds = {cl.kind for _, cl in screen_crystal(big)}
    assert "altermagnet" in kinds


def test_rotated_cell_same_answer():
    # Classification must not depend on the Cartesian orientation of the cell.
    c = rutile()
    th = 0.7
    Rz = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1]])
    c2 = Crystal(c.lattice @ Rz.T, c.frac, c.species)
    (cl,) = _afm(c2)
    assert cl.wave == "d-wave"


def test_generation_and_charge_balance():
    cands = list(generate_candidates(["rutile"], ["Mn", "Fe"], ["O", "F", "N"]))
    names = {c.formula for c in cands}
    assert "MnO2" in names and "FeF2" in names and "MnF2" in names
    assert not any("N" in c.species for c in cands)  # M(N)2 is never neutral


def test_poscar_roundtrip(tmp_path):
    c = corundum()
    p = tmp_path / "POSCAR"
    p.write_text(c.to_poscar())
    c2 = Crystal.from_poscar(p)
    assert c2.formula == c.formula
    assert np.allclose(c2.lattice, c.lattice, atol=1e-8)
