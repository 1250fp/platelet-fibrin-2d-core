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
            # The literal profile remains an opt-in replay, independent of WLC.
            published = profile == "paper_consistent"
            zero = 1.81208799269745 if published else 2.034
            self.assertAlmostEqual(cfg.platelet_pair_zero_um, zero, places=14)
            for r in (1.8, zero, 1.9, 2.034, 2.1, 2.259, 2.26, 2.27):
                with self.subTest(profile=profile, backend=backend, distance=r):
                    q = zero / r
                    active = r < 2.26 or (not published and r == 2.26)
                    f = 12 * 4**2 * (q**12 - q**6) / r if active else 0.
                    np.testing.assert_allclose(force_from_step(cfg, r), [[-f, 0], [f, 0]],
                                               atol=1e-9, rtol=1e-10)
            # A replay/sensitivity override must also reach the actual force kernel.
            cfg.platelet_pair_energy_nN_um = 4.
            weak = force_from_step(cfg, 2.0)[1, 0]
            self.assertAlmostEqual(weak, -5.9320301559794 if published else 2.8263078886810735, places=8)
            # Explicit overrides can change contact without switching any other law.
            cfg.platelet_pair_law = "archived" if published else "published"
            expected = 2.8263078886810735 if published else -5.9320301559794
            self.assertAlmostEqual(force_from_step(cfg, 2.0)[1, 0], expected, places=8)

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

    def test_new_and_historical_defaults(self):
        cfg = Program19Config.from_dict({})
        cfg.platelet_radius_um = 1.5
        self.assertAlmostEqual(cfg.platelet_pair_zero_um, 2.7 / np.cbrt(2.)**.5)
        self.assertEqual(Program19Config.from_dict(cfg.to_dict()).resolved_platelet_pair_law, "published")
        old = cfg.to_dict()
        del old["platelet_pair_law"]
        for old_energy, expected in ((None, 16.), (4., 4.)):
            old["platelet_platelet_force_parameter"] = old_energy
            replay = Program19Config.from_dict(old)
            self.assertEqual(replay.resolved_platelet_pair_law, "archived")
            self.assertAlmostEqual(replay.platelet_pair_zero_um, 2.7)
            self.assertEqual(replay.resolved_platelet_pair_energy_nN_um, expected)
        with self.assertRaises(ValueError):
            Program19Config.from_dict({"platelet_pair_law": "typo"})
