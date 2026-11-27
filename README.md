# platelet-fibrin-2d-core

Minimal, self-contained 2-D platelet-fibrin clot mechanics core (Program19.3).
Generates a 2-D planar clot slab and runs its overdamped mechanics on the CPU
(`--backend python`) or an NVIDIA GPU (`--backend cuda`).

* **Network generation** (`geometry.py`): platelets, junctions of degree 3–7 from the
  Michael & Pancaldi (2023) Code Ocean capsule sample 1 densities (`R = 24 um`,
  domain `48 um`), planar fiber pairing, and fiber subdivision.
* **Mechanics** (`cuda_mechanics.py` + `mechanics_kernel.cu` on GPU; `wlc.py`,
  `bending.py`, `cohesion.py`, `interactions.py`, `integrator.py`, `spatial.py` on CPU):
  Marko–Siggia WLC fibers (`N = 1100`), bending at interior and junction triples,
  permanent zero-at-birth fiber–fiber cohesion, platelet–fibrin and platelet–platelet
  contact forces, filopodia attachment/pulling, and adaptive Euler–Maruyama integration
  with Brownian noise.
* **Outputs**: `initial_state.npz`, `final_state.npz`, `trajectory.npz` (positions and
  cohesion/filopodia topology at each `output_interval_s`), `diagnostics.csv`,
  `layer_summary.json`, `layer_index.csv`, `run_metrics.json`, `manifest.json`, and
  `status.json`.

### Platelet–platelet contact energy

By default, both backends use Michael et al.'s numerical rule
`epsilon_PP = F_PF² × (1 µm/nN)` (Supplementary Note 1.1, Eq. 8 of
[Michael et al.](https://doi.org/10.1038/s42003-023-05240-z)).
The platelet–fibrin force `platelet_fibrin_force_nN = 4` therefore gives
**16 nN·µm**. The filopodial baseline `filopodia_f0_nN` is independent of this rule.
With the default radii the pair force matches the native CUDA implementation
inside its contact range; its zero is at 2.034 µm, not the 1.812 µm in the
printed parameterization.

Set `platelet_pair_energy_nN_um` in a JSON config to override the derived
value. The run manifest records the resolved energy. Earlier configs that
explicitly set `platelet_platelet_force_parameter` retain their original
profile-specific meaning: a legacy value of 4 gives 4 nN·µm in
`paper_consistent`, or 16 nN·µm in `codeocean_literal`. To apply the
correction to an old planar config, remove the legacy key; to reproduce an
older default run with no recorded pair setting, set that key to 4.

## Requirements

* `numpy` (always required)
* `scipy` (optional; used by `spatial.py` for KDTree neighbor search in `--backend python`)
* `nvidia-cuda-nvrtc-cu12` + NVIDIA driver on Windows (for `--backend cuda`)

```bash
python -m pip install -r requirements.txt
```

## Quickstart

Step-by-step guide (full M-slab clot, seeds, output files, loading with numpy): [TUTORIAL.md](TUTORIAL.md).

```bash
python scripts/slab_degree_targets.py --write-configs configs
python src/program19_3.py --config configs/slab_M3.json --layers 1 --duration 60 --backend cuda --output-root runs
```

Useful options: `--config FILE`, `--duration S`, `--dt S`, `--seed INT`, `--platelets INT`,
`--layers N`, `--layer-seed-stride INT`, `--backend {python,cuda}`,
`--equation-profile {paper_consistent,codeocean_literal}`, `--output-root DIR`,
`--self-test`, `--write-default-config FILE`.
