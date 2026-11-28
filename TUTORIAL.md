# Reading a planar slab

One stack is one directory, for example `runs_corrected/m8/f2.233/rep01/`. It contains eight separately evolved slab archives, not eight clot replicas. Seeds 5100–5107 identify the slabs in this example. The same seeds are used for this replica at the other two tractions.

```python
import numpy as np

with np.load("runs_corrected/m8/f2.233/rep01/slab01_seed5100.npz", allow_pickle=False) as slab:
    k = int(slab["frames_done"])
    times = slab["times_s"][:k]               # seconds of mechanical evolution
    xy = slab["nodes_um"][:k]                 # frame, fibrin node, xy
    platelets = slab["platelets_um"][:k]       # frame, platelet, xy
    backbone = slab["backbone_pairs"]          # persistent endpoint indices
    last_links = slab["cohesion_pairs"][:int(slab["cohesion_count"][k-1])]
    print(times[[0, -1]], xy.shape, platelets.shape, slab["z_um"])
```

A `.ckpt.npz` file is a partial trajectory. Only the first `frames_done` times have coordinates. The restart state also stores arm attachments, cohesive links with rest lengths and birth times, the mechanical step, and the CUDA noise counter. Rerun the same command after an interruption; do not rename a checkpoint to mark it complete.
