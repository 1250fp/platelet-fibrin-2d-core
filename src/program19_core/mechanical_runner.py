"""One independently evolved planar stack, using the paper's sampling and archive layout."""
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import time

import numpy as np

from .config import CAPSULE_SAMPLE1_VOLUME_UM3, Program19Config
from .geometry import build_initial_state
from .cuda_mechanics import _Buffer, integrate_interval_cuda

# m -> first seed, number of replicas, observed horizon (seconds of model evolution).
DESIGN = {4: (5000, 3, 600), 8: (5100, 6, 1800), 16: (5200, 3, 1800)}
TRACTIONS = (0., 2.233, 4.466)
CHECKPOINT_SECONDS = 300.


def slab_config(m, rep, slab, f0):
    base, replicas, horizon = DESIGN[m]
    if not 1 <= rep <= replicas or not 1 <= slab <= m:
        raise ValueError(f"m={m}: replica must be 1..{replicas}, slab 1..{m}")
    if f0 not in TRACTIONS or (m != 8 and f0 != 2.233):
        raise ValueError("Only m=8 has a force sweep; m=4 and 16 use 2.233 nN")
    k = 32. / m
    platelets = round((2.2 + k) * (45 / CAPSULE_SAMPLE1_VOLUME_UM3) * math.pi * 24.**2)
    return Program19Config(seed=base + m*(rep-1) + slab-1, mechanical_layers=m,
        effective_thickness_um=k, layer_spacing_um=k, platelet_count=platelets,
        filopodia_f0_nN=f0, duration_s=horizon, output_interval_s=30., mechanics_backend="cuda")


def schedule(duration):
    regular = np.arange(0., duration, 30.)
    return np.unique(np.r_[regular, [t for t in (1, 2, 5, 10, 15, 20, 45) if t < duration], duration])


def provenance():
    core = Path(__file__).parent
    h = hashlib.sha256()
    for p in sorted((*core.glob("*.py"), *core.glob("*.cu"))):
        h.update(p.name.encode()); h.update(p.read_bytes())
    return {"core_sha256": h.hexdigest(), "pair_law": "published",
            "script_version": "paper-planar-corrected-1"}


def atomic_savez(path, **arrays):
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as f:
        np.savez_compressed(f, **arrays)
        f.flush(); os.fsync(f.fileno())
    os.replace(temporary, path)


@contextmanager
def stack_lock(folder):
    # The OS releases this lock even after a power cut. Never delete the lock file.
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".lock").open("a+b") as f:
        f.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError(f"Cannot lock {folder}; is this stack already running?") from exc
        yield


def filo_table(state, width):
    t = np.full((len(state.filopodia), width), -1, np.int32)
    for p, arms in enumerate(state.filopodia):
        for a, n in enumerate(arms):
            if n is not None:
                t[p, a] = n
    return t


def topology(state, cfg, M, rep, slab, prov):
    off, flat = [0], []
    for ids in state.node_fiber_ids:
        flat.extend(sorted(int(v) for v in ids)); off.append(len(flat))
    return dict(
        seed=np.int64(cfg.seed), M=np.int32(M), rep=np.int32(rep), slab=np.int32(slab),
        filopodia_f0_nN=np.float64(cfg.filopodia_f0_nN), k_um=np.float64(cfg.effective_thickness_um),
        z_um=np.float64((slab - 1 - 0.5 * (M - 1)) * cfg.layer_spacing_um),
        domain_size_um=np.float64(cfg.domain_size_um), platelet_count=np.int32(cfg.platelet_count),
        dt_s=np.float64(cfg.dt_s), duration_s=np.float64(cfg.duration_s),
        platelet_pair_zero_um=cfg.platelet_pair_zero_um,
        platelet_pair_energy_nN_um=cfg.resolved_platelet_pair_energy_nN_um,
        config_json=np.array(json.dumps(cfg.to_dict(), sort_keys=True, default=str)),
        **{k: np.array(v) for k, v in prov.items()},
        backbone_pairs=np.asarray(state.backbone_pairs, np.int32),
        backbone_L0_um=np.asarray(state.backbone_L0_um, np.float64),
        bending_triples=np.asarray(state.bending_triples, np.int32),
        bending_phi0_rad=np.asarray(state.bending_phi0_rad, np.float64),
        bending_dual_L0_um=np.asarray(state.bending_dual_L0_um, np.float64),
        node_fiber_id_offsets=np.asarray(off, np.int32), node_fiber_ids_flat=np.asarray(flat, np.int32),
        fixed_nodes=np.asarray(state.fixed_nodes, bool),
        filopodia_arm_counts=np.array([len(a) for a in state.filopodia], np.int16),
    )


def restore(state, ck):
    """Put a checkpoint's dynamic state back into a freshly built (same-seed) state."""
    if not np.array_equal(ck["backbone_pairs"], np.asarray(state.backbone_pairs, np.int32)):
        raise RuntimeError("checkpoint topology does not match the rebuilt geometry")
    state.nodes_um = ck["state_nodes_um"].copy()
    state.platelets_um = ck["state_platelets_um"].copy()
    state.filopodia, state.node_occupied_by = [], {}
    for p, (row, n_arms) in enumerate(zip(ck["state_filopodia"], ck["filopodia_arm_counts"])):
        arms = [None if int(x) < 0 else int(x) for x in row[:n_arms]]
        state.filopodia.append(arms)
        for a, n in enumerate(arms):
            if n is not None:
                state.node_occupied_by[n] = (p, a)
    pairs = [tuple(int(v) for v in r) for r in ck["cohesion_pairs"]]
    state.cohesion_pairs = pairs
    state.cohesion_L0_um = [float(x) for x in ck["cohesion_L0_um"]]
    state.cohesion_birth_time_s = [float(x) for x in ck["cohesion_birth_s"]]
    state.cohesion_pair_set = set(pairs)
    state.time_s = float(ck["state_time_s"])
    state.step = int(ck["state_step"])
    state.cuda_noise_substep = int(ck["cuda_noise_substep"])


def verify(ck, cfg, times, prov):
    if (str(ck.get("pair_law", "")) != "published" or
        str(ck.get("core_sha256", "")) != prov["core_sha256"] or
        json.loads(str(ck["config_json"])) != json.loads(json.dumps(cfg.to_dict())) or
        not np.array_equal(ck["times_s"], times)):
        raise ValueError("Different run settings, source or historical contact law; use a fresh output folder")
    k = int(ck["frames_done"])
    if not 0 < k <= len(times) or len(ck["nodes_um"]) != k:
        raise ValueError("Invalid saved frame count")
    return k


def run_slab(cfg, path, m, rep, slab, prov):
    times = schedule(cfg.duration_s)
    steps = np.rint(times / cfg.dt_s).astype(np.int64)
    if path.exists():
        with np.load(path, allow_pickle=False) as ck:
            if verify(ck, cfg, times, prov) != len(times) or int(ck["state_step"]) != steps[-1]:
                raise ValueError(f"Incomplete final archive: {path}")
        return
    ckpt = path.with_suffix(".ckpt.npz")
    state = build_initial_state(cfg)
    width = max(map(len, state.filopodia))
    topo = topology(state, cfg, m, rep, slab, prov)
    nodes, plts, filo, ncoh, wall, subs = [], [], [], [], [], []
    elapsed = 0.
    if ckpt.exists():
        with np.load(ckpt, allow_pickle=False) as ck:
            k = verify(ck, cfg, times, prov)
            restore(state, ck)
            if steps[k-1] != state.step:
                raise ValueError(f"Inconsistent restart frame: {ckpt}")
            nodes, plts, filo, ncoh, wall, subs = [list(ck[name][:k]) for name in
                ("nodes_um", "platelets_um", "filopodia_node_ids", "cohesion_count", "frame_wall_s", "frame_gpu_substeps")]
            elapsed = float(ck["wall_s"])
    t0 = time.perf_counter() - elapsed
    def snap():
        nodes.append(state.nodes_um.copy()); plts.append(state.platelets_um.copy())
        filo.append(filo_table(state, width)); ncoh.append(len(state.cohesion_pairs))
        wall.append(time.perf_counter() - t0); subs.append(int(getattr(state, "cuda_noise_substep", 0)))

    def save(target):
        k = len(nodes)
        atomic_savez(
            target, **topo, times_s=times, snapshot_steps=steps, frames_done=np.int32(k),
            nodes_um=np.asarray(nodes, np.float64).reshape(k, -1, 2),
            platelets_um=np.asarray(plts, np.float64).reshape(k, -1, 2),
            filopodia_node_ids=np.asarray(filo, np.int32).reshape(k, -1, width),
            cohesion_count=np.asarray(ncoh, np.int32),
            cohesion_pairs=np.asarray(state.cohesion_pairs, np.int32).reshape(-1, 2),
            cohesion_L0_um=np.asarray(state.cohesion_L0_um, np.float64),
            cohesion_birth_s=np.asarray(state.cohesion_birth_time_s, np.float64),
            state_nodes_um=np.asarray(state.nodes_um, np.float64),
            state_platelets_um=np.asarray(state.platelets_um, np.float64),
            state_filopodia=filo_table(state, width), state_time_s=np.float64(state.time_s),
            state_step=np.int64(state.step), cuda_noise_substep=np.int64(getattr(state, "cuda_noise_substep", 0)),
            frame_wall_s=np.asarray(wall, np.float64), frame_gpu_substeps=np.asarray(subs, np.int64),
            wall_s=np.float64(time.perf_counter() - t0))

    if state.step == 0:
        snap()
    try:
        for end in steps[len(nodes):]:
            while state.step < end:
                integrate_interval_cuda(state, cfg, None, cfg.dt_s)
            snap()
            if end < steps[-1] and end % round(CHECKPOINT_SECONDS / cfg.dt_s) == 0:
                save(ckpt)
        save(path)
        ckpt.unlink(missing_ok=True)
    finally:
        session = getattr(state, "_cuda_session", None)
        if session is not None:
            for buf in vars(session).values():
                if isinstance(buf, _Buffer) and buf.pointer:
                    session.runtime.free(buf.pointer)
                    buf.pointer = None


def run_stack(m, rep, f0, out):
    slab_config(m, rep, 1, f0)  # reject a non-paper combination before creating output
    folder = Path(out) / f"m{m}" / f"f{f0}" / f"rep{rep:02d}"
    prov = provenance()
    with stack_lock(folder):
        for slab in range(1, m + 1):
            cfg = slab_config(m, rep, slab, f0)
            cfg.validate()
            path = folder / f"slab{slab:02d}_seed{cfg.seed}.npz"
            print(f"[{slab}/{m}] {path}", flush=True)
            run_slab(cfg, path, m, rep, slab, prov)
    return folder
