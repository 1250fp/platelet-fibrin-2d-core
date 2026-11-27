"""A two-platelet force calibration; set TEST_CUDA=1 to exercise the GPU too."""
import os
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from program19_core.config import EQUATION_PROFILES, Program19Config
from program19_core.integrator import integrate_interval
from program19_core.state import SimulationState


def force_from_step(cfg, distance):
    # One distant, fixed node; no noise, arms or other mechanical interactions.
    state = SimulationState(
        nodes_um=np.array([[12., 12.]]), fixed_nodes=np.array([True]),
        platelets_um=np.array([[0., 0.], [distance, 0.]]),
        backbone_pairs=np.empty((0, 2), int), backbone_L0_um=np.empty(0),
        bending_triples=np.empty((0, 3), int), bending_phi0_rad=np.empty(0),
        bending_dual_L0_um=np.empty(0), node_fiber_ids=[frozenset({0})],
        incident_backbone=[[]], original_adjacency=[[]], filopodia=[[], []],
    )
    before = state.platelets_um.copy()
    diag = integrate_interval(state, cfg, np.random.default_rng(42), cfg.dt_s)
    assert diag.internal_substeps == 1
    return (state.platelets_um - before) * cfg.effective_platelet_drag_nN_s_per_um / cfg.dt_s


class PairEnergyTests(unittest.TestCase):
    def check_force(self, backend):
        for profile in EQUATION_PROFILES:
            cfg = Program19Config(equation_profile=profile, mechanics_backend=backend,
                                  brownian_motion=False, remove_global_translation=False)
            self.assertEqual(cfg.resolved_platelet_pair_energy_nN_um, 16.)
            # Expected from the native 3D code at F_PF=4 nN, radius=1.13 um.
            for r in (2.0, 2.034, 2.1, 2.27):
                with self.subTest(profile=profile, backend=backend, distance=r):
                    q = 2.034 / r
                    f = 12 * 4**2 * (q**12 - q**6) / r if r < 2.26 else 0.
                    np.testing.assert_allclose(force_from_step(cfg, r), [[-f, 0], [f, 0]],
                                               atol=1e-9, rtol=1e-10)
            # A replay/sensitivity override must also reach the actual force kernel.
            cfg.platelet_pair_energy_nN_um = 4.
            weak = force_from_step(cfg, 2.0)[1, 0]
            self.assertAlmostEqual(weak, 2.8263078886810735, places=8)

    def test_cpu_force_against_native(self):
        self.check_force("python")

    @unittest.skipUnless(os.environ.get("TEST_CUDA") == "1", "requires NVIDIA GPU and NVRTC")
    def test_cuda_force_against_native(self):
        self.check_force("cuda")

    def test_adhesion_not_filopodial_traction_sets_default(self):
        cfg = Program19Config(platelet_fibrin_force_nN=3., filopodia_f0_nN=0.)
        self.assertEqual(cfg.resolved_platelet_pair_energy_nN_um, 9.)
        cfg.filopodia_f0_nN = 4.466
        self.assertEqual(cfg.resolved_platelet_pair_energy_nN_um, 9.)

    def test_explicit_and_archived_configs(self):
        for profile in EQUATION_PROFILES:
            for key, expected in (("platelet_pair_energy_nN_um", 4.),
                                  ("platelet_platelet_force_parameter",
                                   16. if profile == "codeocean_literal" else 4.)):
                cfg = Program19Config.from_dict({"equation_profile": profile, key: 4.})
                copy = Program19Config.from_dict(cfg.to_dict())
                self.assertEqual(copy.resolved_platelet_pair_energy_nN_um, expected)
        with self.assertRaises(ValueError):
            Program19Config.from_dict({"platelet_pair_energy_nN_um": 16.,
                                       "platelet_platelet_force_parameter": 4.})
