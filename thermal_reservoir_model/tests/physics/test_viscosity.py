"""
tests/test_viscosity.py
------------------------
Test E - Higher temperature must result in lower heavy-oil viscosity
(monotonically decreasing Arrhenius relationship).
"""
import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from conftest import make_config
from thermal_engine.viscosity import ViscosityModel, arrhenius_viscosity


def test_e_viscosity_decreases_with_temperature():
    cfg = make_config()
    visc_model = ViscosityModel(fluid=cfg.fluid)

    temps_K = [290, 300, 320, 350, 380, 420, 470]
    viscosities = [visc_model.mu(T) for T in temps_K]

    for i in range(len(viscosities) - 1):
        assert viscosities[i] > viscosities[i + 1], (
            f"Viscosity did not decrease from T={temps_K[i]}K to T={temps_K[i+1]}K")


def test_viscosity_positive_and_finite():
    mu = arrhenius_viscosity(400.0, mu_ref=2.0, T_ref_K=320.0, C=4200.0)
    assert mu > 0
    assert mu < 1e6  # sanity upper bound, not physically infinite
