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

### Platelet–platelet contact

By default, both backends use Michael et al.'s numerical rule
`epsilon_PP = F_PF² × (1 µm/nN)` (Supplementary Note 1.1, Eq. 8 of
[Michael et al.](https://doi.org/10.1038/s42003-023-05240-z)).
The platelet–fibrin force `platelet_fibrin_force_nN = 4` therefore gives
**16 nN·µm**. The filopodial baseline `filopodia_f0_nN` is independent of this rule.
New default runs use the published radial force
`F(r) = 12 ε/r [(σ/r)^12 − (σ/r)^6]` for `0 < r < 2 R_p`, zero at and
beyond the cutoff. Here σ is the **force zero**: `2 R_p × core_fraction / 2^(1/6)`.
At the default radius (1.13 µm) and core fraction (0.90), this is **1.81209 µm**;
the cutoff is **2.26 µm**. Below σ the pair repels; above σ and below the cutoff it attracts.

The manifest records the resolved law, energy, force zero and cutoff. Set
`platelet_pair_energy_nN_um` to override the derived energy. The pair-law
setting is independent of WLC, filopodia and bending:

| Use | JSON settings |
|---|---|
| Corrected law, including when adapting an old config | Set `"platelet_pair_law": "published"`; remove both pair-energy overrides to derive ε from platelet–fibrin adhesion. |
| Archived planar study runs | `"platelet_pair_law": "archived", "platelet_pair_energy_nN_um": 4` with the original `paper_consistent` profile. Force zero 2.034 µm. |
| Energy-corrected runs before the length fix | Same archived law, energy 16 instead of 4. |

Old serialized configs containing the legacy `platelet_platelet_force_parameter`
key (even if null) retain their former law when loaded. A legacy value of 4
means energy 4 for `paper_consistent` or 16 for `codeocean_literal`. Without an
explicit pair-law setting, a fresh `codeocean_literal` profile keeps the archived
contact. An unversioned partial config with no pair keys cannot identify an old
run: set its historical law and energy explicitly for replay.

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
