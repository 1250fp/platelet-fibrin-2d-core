"""Print the initial populations implied by the paper's three slab counts."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from program19_core.geometry import junction_degree_targets
from program19_core.mechanical_runner import DESIGN, slab_config

if __name__ == "__main__":
    print("slabs  thickness_um  platelets  junctions")
    for m in DESIGN:
        cfg = slab_config(m, 1, 1, 2.233)
        print(m, cfg.layer_spacing_um, cfg.platelet_count, sum(junction_degree_targets(cfg).values()))
