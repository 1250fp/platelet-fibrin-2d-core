"""A two-platelet force calibration; set TEST_CUDA=1 to exercise the GPU too."""
import os
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from program19_core.config import Program19Config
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
        cfg = Program19Config(mechanics_backend=backend, brownian_motion=False,
                              remove_global_translation=False)
        self.assertEqual(cfg.resolved_platelet_pair_energy_nN_um, 16.)
        zero = 1.81208799269745
        self.assertAlmostEqual(cfg.platelet_pair_zero_um, zero, places=14)
        for r in (1.8, zero, 1.9, 2.034, 2.1, 2.259, 2.26, 2.27):
            with self.subTest(backend=backend, r=r):
                q = zero / r
                f = 192 * (q**12 - q**6) / r if r < 2.26 else 0.
                np.testing.assert_allclose(force_from_step(cfg, r), [[-f, 0], [f, 0]],
                                           atol=1e-9, rtol=1e-10)

    def test_cpu(self):
        self.check_force("python")

    @unittest.skipUnless(os.environ.get("TEST_CUDA") == "1", "requires NVIDIA GPU and NVRTC")
    def test_cuda(self):
        self.check_force("cuda")

    def test_traction_is_not_adhesion(self):
        cfg = Program19Config(filopodia_f0_nN=0.)
        cfg.platelet_fibrin_force_nN = 3.
        cfg.filopodia_f0_nN = 4.466
        self.assertEqual(cfg.resolved_platelet_pair_energy_nN_um, 9.)
