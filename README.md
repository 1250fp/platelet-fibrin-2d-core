# PlanarClot — former standalone repository

**PlanarClot has moved to [platelet-fibrin-transport → `unified-layout/src/mechanics_2d`](https://github.com/1250fp/platelet-fibrin-transport/tree/unified-layout/src/mechanics_2d).** Use that component for new runs and development. This standalone code and the instructions below are retained for existing links and for completing checkpoints with the version that created them.

Generate **one independent stack per command** using the study's slab populations, seed blocks, traction conditions and snapshot schedule. The only change to the intended mechanics relative to the paper cohort is the corrected platelet–platelet contact described below.

On Windows with an NVIDIA GPU, install the dependencies once, then run:

```powershell
py -m pip install -r requirements.txt
py src/program19_3.py --m 8 --rep 1 --f0 2.233
```

The example is also the default. `--out PATH` is optional (default: `runs_corrected`). No config file, solver profile, or manually assigned seeds. Use the same command to resume or skip finished slabs. Use a fresh output directory for new code; the program refuses to mix incompatible or historical archives.

| Slabs (m) | Thickness | Platelets per slab | Replicas | Traction (nN) | Model time |
|---|---|---|---|---|---|
| 4 | 8 µm | 14 | 1–3 | 2.233 | 10 min |
| 8 | 4 µm | 9 | 1–6 | 0, 2.233, 4.466 | 30 min |
| 16 | 2 µm | 6 | 1–3 | 2.233 | 30 min |

At fixed m and replica, changing traction reuses the same initial geometry and arm counts. Thickness and element counts are derived, not extra choices. `src/program19_core/mechanical_runner.py` contains the study design, seed rule and snapshot schedule; `config.py` lists the physical constants in µm, nN and s.

The production integrator is CUDA: 1 ms outer steps, adaptive substeps, independent Gaussian increments, full force per attached arm, and permanent cohesive links. Snapshots: 0, every 30 s, plus 1, 2, 5, 10, 15, 20 and 45 s. Checkpoints: every 300 model seconds. [Reading one slab archive](TUTORIAL.md).

**Historical results:** new runs use the published platelet-pair force with zero at 1.81209 µm, energy 16 nN·µm and cutoff 2.26 µm. The original paper's planar runs had a 2.034 µm force zero and energy 4 nN·µm. Do not pool the two or continue an old checkpoint. The [former configurable implementation](https://github.com/1250fp/platelet-fibrin-2d-core/tree/cc0f7c6d4fd003372d59af7e48942dcc36e45c2e) is preserved in Git.

Developer checks (CPU reference plus GPU mechanics and restart):
```powershell
$env:TEST_CUDA = '1'
py -m unittest discover -s tests -v
```
