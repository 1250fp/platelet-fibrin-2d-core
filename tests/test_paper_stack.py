import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from program19_core import mechanical_runner as runner
from program19_core.geometry import junction_degree_targets


class PaperStackTests(unittest.TestCase):
    def test_design_and_schedule(self):
        records = []
        for m, platelets, count, frames, base in [(4, 14, 246, 28, 5000), (8, 9, 123, 68, 5100), (16, 6, 61, 68, 5200)]:
            for f0 in (runner.TRACTIONS if m == 8 else (2.233,)):
                for rep in range(1, runner.DESIGN[m][1] + 1):
                    records.append(m)
                    for slab in range(1, m+1):
                        c = runner.slab_config(m, rep, slab, f0)
                        c.validate()
                        self.assertEqual(c.seed, base + m*(rep-1) + slab-1)
                        self.assertEqual(c.platelet_count, platelets)
                        self.assertEqual(sum(junction_degree_targets(c).values()), count)
                        self.assertEqual(m*c.layer_spacing_um, 32.)
                        self.assertEqual(len(runner.schedule(c.duration_s)), frames)
            self.assertTrue(set((1, 2, 5, 10, 15, 20, 45)).issubset(runner.schedule(600)))
        self.assertEqual((len(records), sum(records)), (24, 204))

    def test_rejects_nonstudy_conditions(self):
        for m, rep, f0 in [(4, 1, 0.), (8, 0, 2.233), (8, 7, 2.233), (16, 4, 2.233)]:
            with self.assertRaises(ValueError):
                runner.slab_config(m, rep, 1, f0)

    @unittest.skipUnless(os.environ.get("TEST_CUDA") == "1", "requires NVIDIA GPU")
    def test_checkpoint_restart_and_archive_guard(self):
        c = runner.slab_config(8, 1, 1, 2.233)
        c.duration_s = .004
        integration = runner.integrate_interval_cuda
        def stop_after_checkpoint(state, *args):
            if state.step == 2:
                raise RuntimeError("test interruption")
            return integration(state, *args)
        with TemporaryDirectory() as tmp, patch.object(runner, "schedule", return_value=np.array([0., .002, .004])), patch.object(runner, "CHECKPOINT_SECONDS", .002):
            direct, resumed = (Path(tmp) / name for name in ("direct.npz", "resumed.npz"))
            args = (8, 1, 1, runner.provenance())
            runner.run_slab(c, direct, *args)
            with patch.object(runner, "integrate_interval_cuda", side_effect=stop_after_checkpoint), self.assertRaisesRegex(RuntimeError, "test interruption"):
                runner.run_slab(c, resumed, *args)
            self.assertFalse(resumed.exists())
            self.assertTrue(resumed.with_suffix(".ckpt.npz").exists())
            runner.run_slab(c, resumed, *args)
            with np.load(direct) as a, np.load(resumed) as b:
                self.assertEqual(int(b["frames_done"]), 3)
                self.assertEqual(int(b["state_step"]), 4)
                for key in ("backbone_pairs", "filopodia_node_ids", "cohesion_pairs", "frame_gpu_substeps"):
                    np.testing.assert_array_equal(a[key], b[key])
                for key in ("nodes_um", "platelets_um", "cohesion_L0_um"):
                    np.testing.assert_allclose(a[key], b[key], atol=1e-10, rtol=1e-10)
            with patch.object(runner, "integrate_interval_cuda", side_effect=AssertionError("reran finished slab")):
                runner.run_slab(c, resumed, *args)
            with self.assertRaisesRegex(ValueError, "Different run settings"):
                runner.run_slab(c, resumed, 8, 1, 1, {"core_sha256": "wrong"})
            legacy = Path(tmp) / "legacy.ckpt.npz"
            np.savez(legacy, seed=c.seed)
            with self.assertRaisesRegex(ValueError, "historical contact"):
                runner.run_slab(c, Path(tmp) / "legacy.npz", *args)
