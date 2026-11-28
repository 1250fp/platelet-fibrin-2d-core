"""Validated configuration for the Program19.3 2-D clot mechanics core.

All mechanics use micrometres (um), nanonewtons (nN), and seconds (s).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any
import math


MECHANICS_BACKENDS = ("python", "cuda")
DEFAULT_DOMAIN_SIZE_UM = 48.0

# Fibrin junction densities N_V (um^-3) by node degree, from Michael & Pancaldi
# (2023) Code Ocean capsule, simulations/ input XML of sample 1: junction count
# of each degree divided by the volume of the R = 24 um sphere, 4/3*pi*24^3 =
# 57,906 um^3. Degrees 0-2 (10 of 1,000 junctions) are excluded.
CAPSULE_SAMPLE1_VOLUME_UM3 = 4.0 / 3.0 * math.pi * 24.0**3
CAPSULE_SAMPLE1_DEGREE_COUNTS = {3: 416, 4: 289, 5: 102, 6: 95, 7: 80}
CAPSULE_SAMPLE1_DEGREE_DENSITY_UM3 = {
    degree: count / CAPSULE_SAMPLE1_VOLUME_UM3
    for degree, count in CAPSULE_SAMPLE1_DEGREE_COUNTS.items()
}


@dataclass
class Program19Config:
    # Run controls
    duration_s: float = 1800.0
    dt_s: float = 0.001
    output_interval_s: float = 30.0
    seed: int = 5100
    mechanics_backend: str = "cuda"

    # Initial planar clot geometry (default R = 24 um -> domain 48 um)
    domain_size_um: float = DEFAULT_DOMAIN_SIZE_UM
    effective_thickness_um: float = 4.0
    node_degrees: tuple[int, ...] = (3, 4, 5, 6, 7)
    node_degree_density_um3: dict[int, float] = field(
        default_factory=lambda: dict(CAPSULE_SAMPLE1_DEGREE_DENSITY_UM3)
    )
    node_degree_counts: dict[int, int] = field(default_factory=dict)
    main_node_min_spacing_um: float = 1.0
    segment_target_um: float = 0.30
    platelet_count: int = 9
    platelet_near_node_fraction: float = 0.50

    # WLC: gamma=(L-L0)/L0 and u=gamma/C
    temperature_K: float = 300.0
    persistence_length_um: float = 0.001074033502990
    contour_multiplier_C: float = 2.351243606987286
    monomers_in_parallel_N: float = 1100.0
    gamma_max: float = 2.0

    # Bending and cohesion
    bending_EI_nN_um2: float = 0.002262593420685
    cohesion_distance_um: float = 0.10
    cohesion_search_stride: int = 10
    cohesion_max_new_per_node_per_search: int = 4
    cohesion_max_total_neighbors: int = 4
    cohesion_exclude_same_fiber: bool = True
    cohesion_degree_includes_backbone: bool = False

    # Platelets and active Michael contact branches
    platelet_radius_um: float = 1.13
    platelet_core_fraction: float = 0.90
    fiber_radius_um: float = 0.05
    platelet_force_radius_um: float = 2.18
    platelet_fibrin_force_nN: float = 4.0
    filopodia_lognormal_mu: float = 1.85
    filopodia_lognormal_sigma: float = 0.27
    filopodia_min: int = 2
    filopodia_max: int = 13
    filopodia_f0_nN: float = 2.233
    filopodia_a: float = 61.0
    filopodia_b: float = 3.582
    filopodia_c: float = 131.8

    # Overdamped motion. The effective values are interpreted as nN*s/um.
    effective_node_drag_nN_s_per_um: float = 3.769911184308
    effective_platelet_drag_nN_s_per_um: float = 85.2
    brownian_motion: bool = True
    remove_global_translation: bool = True
    adaptive_substeps: bool = True
    adaptive_target_displacement_um: float = 0.01
    max_internal_substeps: int = 10_000
    abort_displacement_um: float = 1.0

    # Independent mechanical layers
    mechanical_layers: int = 8
    layer_spacing_um: float = 4.0

    def __post_init__(self) -> None:
        if self.domain_size_um is None:
            self.domain_size_um = DEFAULT_DOMAIN_SIZE_UM

    @property
    def platelet_pair_zero_um(self) -> float:
        core = 2.0 * self.platelet_radius_um * self.platelet_core_fraction
        return core / 2.0**(1.0/6.0)

    @property
    def resolved_platelet_pair_energy_nN_um(self) -> float:
        return self.platelet_fibrin_force_nN**2

    def validate(self) -> None:
        if not math.isfinite(self.platelet_fibrin_force_nN) or self.platelet_fibrin_force_nN < 0:
            raise ValueError("platelet_fibrin_force_nN must be finite and nonnegative")
        positive = {
            "duration_s": self.duration_s,
            "dt_s": self.dt_s,
            "output_interval_s": self.output_interval_s,
            "domain_size_um": self.domain_size_um,
            "segment_target_um": self.segment_target_um,
            "temperature_K": self.temperature_K,
            "persistence_length_um": self.persistence_length_um,
            "contour_multiplier_C": self.contour_multiplier_C,
            "platelet_radius_um": self.platelet_radius_um,
            "platelet_force_radius_um": self.platelet_force_radius_um,
            "adaptive_target_displacement_um": self.adaptive_target_displacement_um,
            "mechanical_layers": self.mechanical_layers,
            "layer_spacing_um": self.layer_spacing_um,
        }
        for name, value in positive.items():
            if not math.isfinite(float(value)) or float(value) <= 0.0:
                raise ValueError(f"{name} must be positive; received {value!r}")
        if self.mechanics_backend not in MECHANICS_BACKENDS:
            raise ValueError(f"mechanics_backend must be one of {MECHANICS_BACKENDS}")
        if self.dt_s > self.duration_s:
            raise ValueError("dt_s cannot exceed duration_s")
        if not 0.0 < self.gamma_max < self.contour_multiplier_C:
            raise ValueError("gamma_max must satisfy 0 < gamma_max < C")
        if self.platelet_count < 0:
            raise ValueError("platelet_count cannot be negative")
        if not self.node_degrees or len(set(self.node_degrees)) != len(self.node_degrees):
            raise ValueError("node_degrees must list distinct degrees")
        for degree in self.node_degrees:
            if int(degree) != degree or degree < 1:
                raise ValueError(f"node degree {degree!r} must be a positive integer")
            if degree not in self.node_degree_counts and degree not in self.node_degree_density_um3:
                raise ValueError(f"degree {degree} has no density or explicit count")
        if any(float(value) < 0.0 for value in self.node_degree_density_um3.values()):
            raise ValueError("node_degree_density_um3 values cannot be negative")
        if any(int(value) < 0 for value in self.node_degree_counts.values()):
            raise ValueError("node_degree_counts values cannot be negative")
        if not 0.0 <= self.platelet_near_node_fraction <= 1.0:
            raise ValueError("platelet_near_node_fraction must be in [0,1]")
        if not 0.0 < self.platelet_core_fraction <= 1.0:
            raise ValueError("platelet_core_fraction must be in (0,1]")
        if self.platelet_force_radius_um <= self.platelet_radius_um + self.fiber_radius_um:
            raise ValueError("platelet_force_radius_um must exceed the fibrin contact shell")
        if self.cohesion_search_stride < 1:
            raise ValueError("cohesion_search_stride must be at least 1")
        if self.cohesion_max_new_per_node_per_search < 0:
            raise ValueError("cohesion_max_new_per_node_per_search cannot be negative")
        if self.cohesion_max_total_neighbors < 0:
            raise ValueError("cohesion_max_total_neighbors cannot be negative")
        if self.max_internal_substeps < 1:
            raise ValueError("max_internal_substeps must be at least 1")

    def to_dict(self) -> dict[str, Any]:
        return dict(asdict(self), equation_profile="paper_consistent", platelet_pair_law="published",
                    mobility_model="effective_network", thermal_noise_model="gaussian_independent",
                    filopodia_count_model="lognormal_clipped_round", filopodia_selection_rule="nearest_free",
                    filopodia_force_distribution="full_per_arm", filopodia_handover_rule="global_reacquire",
                    filopodia_global_node_exclusivity=True)
