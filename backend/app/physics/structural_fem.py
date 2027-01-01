"""Linear tetrahedral thermoelastic FEM solver (small strain, isotropic material).

This solver is deliberately input-driven: it does not select turbine alloy
properties, infer support conditions, or label results as validated turbine
predictions. Coordinates are metres, temperatures kelvin, forces newtons,
stresses pascals, and displacements metres.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal
import warnings

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import MatrixRankWarning, spsolve

from app.geometry.gmsh_reader import (
    GmshTetrahedralMesh,
    read_gmsh_tetrahedral_mesh,
)
from app.physics.structural_loads import (
    CentrifugalLoadSpec,
    PressureLoadSpec,
    assemble_centrifugal_nodal_forces,
    assemble_pressure_nodal_forces,
)
from app.physics.structural_mechanics import (
    IsotropicMaterial,
    MaterialModel,
    TemperatureDependentIsotropicMaterial,
    isotropic_stiffness_matrix,
    von_mises_stress,
)


@dataclass(frozen=True)
class ThermoelasticFEMResult:
    """Nodal displacement and element-level stress results in SI units."""

    displacement_m: NDArray[np.float64]
    element_strain: NDArray[np.float64]
    element_stress_pa: NDArray[np.float64]
    element_von_mises_pa: NDArray[np.float64]
    element_volume_m3: NDArray[np.float64]
    free_dof_residual_n: float


@dataclass(frozen=True)
class StructuralSummary:
    """Aggregated SI displacement, stress, and equilibrium statistics."""

    node_count: int
    element_count: int
    total_volume_m3: float
    displacement_magnitude_m: NDArray[np.float64]
    max_displacement_m: float
    avg_displacement_m: float
    rms_displacement_m: float
    normal_stress_pa: NDArray[np.float64]
    shear_stress_pa: NDArray[np.float64]
    max_normal_stress_pa: dict[str, float]
    min_normal_stress_pa: dict[str, float]
    avg_normal_stress_pa: dict[str, float]
    max_abs_normal_stress_pa: float
    avg_abs_normal_stress_pa: float
    max_shear_stress_pa: dict[str, float]
    min_shear_stress_pa: dict[str, float]
    avg_shear_stress_pa: dict[str, float]
    max_abs_shear_stress_pa: float
    avg_abs_shear_stress_pa: float
    max_von_mises_pa: float
    min_von_mises_pa: float
    avg_von_mises_pa: float
    volume_weighted_avg_von_mises_pa: float
    free_dof_residual_n: float
    independent_internal_force_residual_n: float
    relative_equilibrium_residual: float
    free_dof_count: int
    constrained_dof_count: int

    def to_metrics_dict(self) -> dict[str, Any]:
        """Return JSON-serializable scalar statistics (excluding large arrays)."""
        return {
            "node_count": self.node_count,
            "element_count": self.element_count,
            "total_volume_m3": self.total_volume_m3,
            "max_displacement_m": self.max_displacement_m,
            "avg_displacement_m": self.avg_displacement_m,
            "rms_displacement_m": self.rms_displacement_m,
            "max_normal_stress_pa": self.max_normal_stress_pa,
            "min_normal_stress_pa": self.min_normal_stress_pa,
            "avg_normal_stress_pa": self.avg_normal_stress_pa,
            "max_abs_normal_stress_pa": self.max_abs_normal_stress_pa,
            "avg_abs_normal_stress_pa": self.avg_abs_normal_stress_pa,
            "max_shear_stress_pa": self.max_shear_stress_pa,
            "min_shear_stress_pa": self.min_shear_stress_pa,
            "avg_shear_stress_pa": self.avg_shear_stress_pa,
            "max_abs_shear_stress_pa": self.max_abs_shear_stress_pa,
            "avg_abs_shear_stress_pa": self.avg_abs_shear_stress_pa,
            "max_von_mises_pa": self.max_von_mises_pa,
            "min_von_mises_pa": self.min_von_mises_pa,
            "avg_von_mises_pa": self.avg_von_mises_pa,
            "volume_weighted_avg_von_mises_pa": self.volume_weighted_avg_von_mises_pa,
            "free_dof_residual_n": self.free_dof_residual_n,
            "independent_internal_force_residual_n": self.independent_internal_force_residual_n,
            "relative_equilibrium_residual": self.relative_equilibrium_residual,
            "free_dof_count": self.free_dof_count,
            "constrained_dof_count": self.constrained_dof_count,
        }


@dataclass(frozen=True)
class MeshThermoelasticSimulationResult:
    """Combined mesh, FEM solution, summary statistics, and explicit provenance."""

    mesh: GmshTetrahedralMesh
    fem_result: ThermoelasticFEMResult
    summary: StructuralSummary
    material: MaterialModel
    reference_temperature_k: float
    temperature_stats_k: dict[str, float]
    fixed_dofs: dict[int, float]
    provenance: dict[str, Any]
    load_metadata: dict[str, Any] | None = None


def _element_constitutive(
    material: MaterialModel,
    element_temp_k: float,
    reference_temperature_k: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return ``(D_6x6, eps_thermal_6)`` at an element temperature [K]."""
    if isinstance(material, TemperatureDependentIsotropicMaterial):
        mat_local = material.evaluate(element_temp_k)
        eps_scalar = material.integrated_thermal_strain_scalar(
            element_temp_k, reference_temperature_k
        )
    else:
        mat_local = material
        eps_scalar = material.thermal_expansion_per_k * (element_temp_k - reference_temperature_k)
    d_mat = isotropic_stiffness_matrix(mat_local)
    eps_th = np.array([eps_scalar, eps_scalar, eps_scalar, 0.0, 0.0, 0.0], dtype=np.float64)
    return d_mat, eps_th


def _tetra_kinematics(points: NDArray[np.float64]) -> tuple[float, NDArray[np.float64]]:
    """Return tetrahedron volume and engineering-strain B matrix."""
    coordinates = np.column_stack((np.ones(4), points))
    determinant = float(np.linalg.det(coordinates))
    volume = abs(determinant) / 6.0
    if not np.isfinite(volume) or volume <= 1e-18:
        raise ValueError("Mesh contains a degenerate or near-zero-volume tetrahedron.")

    # Columns of inv(A) contain the linear shape-function coefficients.
    gradients = np.linalg.inv(coordinates)[1:, :].T
    b = np.zeros((6, 12), dtype=float)
    for node, (dx, dy, dz) in enumerate(gradients):
        col = 3 * node
        b[0, col] = dx
        b[1, col + 1] = dy
        b[2, col + 2] = dz
        b[3, col] = dy
        b[3, col + 1] = dx
        b[4, col + 1] = dz
        b[4, col + 2] = dy
        b[5, col] = dz
        b[5, col + 2] = dx
    return volume, b


def solve_thermoelastic_tetra_fem(
    nodes_m: ArrayLike,
    tetrahedra: ArrayLike,
    material: MaterialModel,
    temperature_k: ArrayLike,
    reference_temperature_k: float,
    fixed_dofs: dict[int, float],
    nodal_forces_n: ArrayLike | None = None,
    body_force_density_n_m3: ArrayLike | None = None,
) -> ThermoelasticFEMResult:
    """Solve 3D small-strain linear thermoelastic equilibrium on P1 tets.

    Args:
        nodes_m: (N, 3) node coordinates in metres.
        tetrahedra: (M, 4) zero-based node indices.
        material: Explicit constant or temperature-dependent isotropic material.
        temperature_k: Scalar temperature or one temperature per node.
        reference_temperature_k: Stress-free reference temperature in kelvin.
        fixed_dofs: Mapping of global DOF index (3*node + component) to
            prescribed displacement in metres. Constraints must remove rigid
            body modes.
        nodal_forces_n: Optional (N, 3) externally applied nodal forces.
        body_force_density_n_m3: Optional constant (3,) or nodal (N, 3)
            distributed force density. Nodal values are averaged per element.

    Returns:
        Nodal displacement and constant-per-element strain/stress fields.

    Notes:
        This is a small-strain, isotropic, linear-elastic P1 tetrahedral solver.
        When ``TemperatureDependentIsotropicMaterial`` is supplied, properties
        ``E(T_e), nu(T_e)`` are evaluated at each element's mean temperature
        and thermal strain uses the exact integral of ``alpha(tau)`` from
        ``T_ref`` to ``T_e``. It does not implement contact, plasticity, creep,
        or orthotropic MA754.
    """
    nodes = np.asarray(nodes_m, dtype=float)
    elements = np.asarray(tetrahedra, dtype=np.int64)
    if nodes.ndim != 2 or nodes.shape[1] != 3 or len(nodes) < 4:
        raise ValueError("nodes_m must have shape (N, 3), with N >= 4.")
    if not np.all(np.isfinite(nodes)):
        raise ValueError("Node coordinates must be finite.")
    if elements.ndim != 2 or elements.shape[1] != 4 or len(elements) == 0:
        raise ValueError("tetrahedra must have shape (M, 4), with M >= 1.")
    if np.any(elements < 0) or np.any(elements >= len(nodes)):
        raise ValueError("Tetrahedron connectivity contains an invalid node index.")
    if any(len(set(row.tolist())) != 4 for row in elements):
        raise ValueError("Each tetrahedron must reference four distinct nodes.")
    if not np.isfinite(reference_temperature_k):
        raise ValueError("Reference temperature must be finite.")

    temperature = np.asarray(temperature_k, dtype=float)
    if temperature.ndim == 0:
        temperature = np.full(len(nodes), float(temperature))
    if temperature.shape != (len(nodes),) or not np.all(np.isfinite(temperature)):
        raise ValueError("temperature_k must be finite scalar or shape (N,).")

    n_dofs = 3 * len(nodes)
    if not fixed_dofs:
        raise ValueError("At least one mechanical constraint is required.")
    for dof, value in fixed_dofs.items():
        if not isinstance(dof, (int, np.integer)) or dof < 0 or dof >= n_dofs:
            raise ValueError(f"Fixed DOF index must be in [0, {n_dofs}).")
        if not np.isfinite(value):
            raise ValueError("Prescribed displacements must be finite.")

    forces = np.zeros((len(nodes), 3), dtype=float)
    if nodal_forces_n is not None:
        supplied = np.asarray(nodal_forces_n, dtype=float)
        if supplied.shape != forces.shape or not np.all(np.isfinite(supplied)):
            raise ValueError("nodal_forces_n must be finite with shape (N, 3).")
        forces += supplied

    body = None
    if body_force_density_n_m3 is not None:
        body = np.asarray(body_force_density_n_m3, dtype=float)
        if body.shape == (3,):
            body = np.broadcast_to(body, (len(nodes), 3))
        if body.shape != (len(nodes), 3) or not np.all(np.isfinite(body)):
            raise ValueError("body_force_density_n_m3 must have shape (3,) or (N, 3).")

    const_d_matrix = (
        None
        if isinstance(material, TemperatureDependentIsotropicMaterial)
        else isotropic_stiffness_matrix(material)
    )
    rows: list[int] = []
    cols: list[int] = []
    data: list[float] = []
    rhs = forces.reshape(-1).copy()
    element_kinematics: list[
        tuple[float, NDArray[np.float64], NDArray[np.int64], NDArray[np.float64], NDArray[np.float64]]
    ] = []

    for element in elements:
        volume, b_matrix = _tetra_kinematics(nodes[element])
        dofs = np.array([3 * int(node) + axis for node in element for axis in range(3)])
        elem_temp = float(np.mean(temperature[element]))
        if const_d_matrix is None:
            d_elem, thermal_strain_vector = _element_constitutive(
                material, elem_temp, reference_temperature_k
            )
        else:
            d_elem = const_d_matrix
            thermal_delta = elem_temp - reference_temperature_k
            thermal_strain_vector = np.array(
                [material.thermal_expansion_per_k * thermal_delta] * 3 + [0.0] * 3
            )
        ke = volume * (b_matrix.T @ d_elem @ b_matrix)
        rhs[dofs] += volume * (b_matrix.T @ d_elem @ thermal_strain_vector)

        if body is not None:
            mean_body = np.mean(body[element], axis=0)
            for global_node in element:
                rhs[3 * int(global_node):3 * int(global_node) + 3] += (
                    volume * mean_body / 4.0
                )

        rows.extend(np.repeat(dofs, 12).tolist())
        cols.extend(np.tile(dofs, 12).tolist())
        data.extend(ke.reshape(-1).tolist())
        element_kinematics.append((volume, b_matrix, dofs, d_elem, thermal_strain_vector))

    stiffness = coo_matrix((data, (rows, cols)), shape=(n_dofs, n_dofs)).tocsr()
    constrained = np.array(sorted(fixed_dofs), dtype=np.int64)
    free = np.setdiff1d(np.arange(n_dofs), constrained)
    prescribed = np.array([fixed_dofs[int(dof)] for dof in constrained], dtype=float)
    displacement = np.zeros(n_dofs, dtype=float)
    displacement[constrained] = prescribed

    if free.size:
        reduced_rhs = rhs[free] - stiffness[free][:, constrained] @ prescribed
        with warnings.catch_warnings():
            warnings.simplefilter("error", MatrixRankWarning)
            try:
                displacement[free] = spsolve(stiffness[free][:, free], reduced_rhs)
            except (MatrixRankWarning, RuntimeError) as exc:
                raise ValueError(
                    "Structural stiffness is singular; add constraints to remove rigid-body modes."
                ) from exc
        if not np.all(np.isfinite(displacement[free])):
            raise ValueError(
                "Structural solution is non-finite; check constraints and mesh connectivity."
            )
        residual = stiffness @ displacement - rhs
        residual_norm = float(np.linalg.norm(residual[free]))
    else:
        residual_norm = 0.0

    element_strain = np.empty((len(elements), 6), dtype=float)
    element_stress = np.empty_like(element_strain)
    volumes = np.empty(len(elements), dtype=float)
    for index, (volume, b_matrix, dofs, d_elem, thermal_vec) in enumerate(element_kinematics):
        strain = b_matrix @ displacement[dofs]
        element_strain[index] = strain
        element_stress[index] = d_elem @ (strain - thermal_vec)
        volumes[index] = volume

    return ThermoelasticFEMResult(
        displacement_m=displacement.reshape(-1, 3),
        element_strain=element_strain,
        element_stress_pa=element_stress,
        element_von_mises_pa=von_mises_stress(element_stress),
        element_volume_m3=volumes,
        free_dof_residual_n=residual_norm,
    )


def build_plane_fixed_dofs(
    nodes_m: ArrayLike,
    *,
    axis: int,
    coordinate_m: float,
    tolerance_m: float,
    dof_axes: tuple[int, ...] = (0, 1, 2),
    prescribed_displacement_m: float = 0.0,
) -> dict[int, float]:
    """Build fixed DOFs for all nodes within ``tolerance_m`` of a coordinate plane."""
    nodes = np.asarray(nodes_m, dtype=np.float64)
    if nodes.ndim != 2 or nodes.shape[1] != 3:
        raise ValueError("nodes_m must have shape (N, 3).")
    if axis not in (0, 1, 2):
        raise ValueError("axis must be 0 (x), 1 (y), or 2 (z).")
    if not np.isfinite(coordinate_m) or not np.isfinite(tolerance_m) or tolerance_m < 0.0:
        raise ValueError("coordinate_m and non-negative tolerance_m must be finite.")
    if not np.isfinite(prescribed_displacement_m):
        raise ValueError("prescribed_displacement_m must be finite.")
    if not dof_axes or any(ax not in (0, 1, 2) for ax in dof_axes):
        raise ValueError("dof_axes must be a non-empty tuple containing values from {0, 1, 2}.")

    mask = np.abs(nodes[:, axis] - coordinate_m) <= tolerance_m
    selected = np.nonzero(mask)[0]
    if selected.size == 0:
        raise ValueError(
            f"No nodes found within tolerance {tolerance_m} m of axis {axis} == {coordinate_m} m."
        )
    return {
        3 * int(node) + int(ax): float(prescribed_displacement_m)
        for node in selected
        for ax in dof_axes
    }


def build_radial_band_fixed_dofs(
    nodes_m: ArrayLike,
    *,
    radial_fraction: float,
    end: Literal["hub", "tip"],
    dof_axes: tuple[int, ...] = (0, 1, 2),
    prescribed_displacement_m: float = 0.0,
) -> tuple[dict[int, float], NDArray[np.int64]]:
    """Build configurable fixed DOFs on a hub or tip radial band (radius in y-z plane).

    The NASA EEE-HPT assembly uses ``x`` as the axial coordinate and
    ``r = sqrt(y^2 + z^2)`` as the radial coordinate.
    """
    nodes = np.asarray(nodes_m, dtype=np.float64)
    if nodes.ndim != 2 or nodes.shape[1] != 3:
        raise ValueError("nodes_m must have shape (N, 3).")
    if not (0.0 < radial_fraction <= 1.0):
        raise ValueError("radial_fraction must be in (0, 1].")
    if end not in ("hub", "tip"):
        raise ValueError("end must be 'hub' or 'tip'.")
    if not dof_axes or any(ax not in (0, 1, 2) for ax in dof_axes):
        raise ValueError("dof_axes must be a non-empty tuple containing values from {0, 1, 2}.")
    if not np.isfinite(prescribed_displacement_m):
        raise ValueError("prescribed_displacement_m must be finite.")

    radii = np.sqrt(nodes[:, 1] ** 2 + nodes[:, 2] ** 2)
    r_min = float(radii.min())
    r_max = float(radii.max())
    span = r_max - r_min
    if span <= 0.0:
        raise ValueError("Mesh radial span must be strictly positive.")

    if end == "hub":
        selected = np.nonzero(radii <= r_min + radial_fraction * span)[0].astype(np.int64)
    else:
        selected = np.nonzero(radii >= r_max - radial_fraction * span)[0].astype(np.int64)

    if selected.size == 0:
        raise ValueError(f"No nodes matched {end} radial band (fraction={radial_fraction}).")

    fixed_dofs = {
        3 * int(node) + int(ax): float(prescribed_displacement_m)
        for node in selected
        for ax in dof_axes
    }
    return fixed_dofs, selected


def compute_element_force_decomposition(
    nodes_m: ArrayLike,
    tetrahedra: ArrayLike,
    element_stress_pa: ArrayLike,
    *,
    material: MaterialModel | None = None,
    temperature_k: ArrayLike | None = None,
    reference_temperature_k: float | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Assemble total internal force ``sum_e V_e B_e^T sigma_e`` and thermal force scale.

    Returns ``(f_int, f_thermal)``, each of shape ``(N, 3)`` in newtons.
    When ``material``, ``temperature_k``, and ``reference_temperature_k`` are
    omitted, ``f_thermal`` is zeros.
    """
    nodes = np.asarray(nodes_m, dtype=np.float64)
    elements = np.asarray(tetrahedra, dtype=np.int64)
    stress = np.asarray(element_stress_pa, dtype=np.float64)
    if stress.shape != (len(elements), 6):
        raise ValueError("element_stress_pa must have shape (M, 6).")

    temp_arr: NDArray[np.float64] | None = None
    const_d_matrix: NDArray[np.float64] | None = None
    if material is not None and temperature_k is not None and reference_temperature_k is not None:
        t_raw = np.asarray(temperature_k, dtype=np.float64)
        temp_arr = np.full(len(nodes), float(t_raw)) if t_raw.ndim == 0 else t_raw
        if not isinstance(material, TemperatureDependentIsotropicMaterial):
            const_d_matrix = isotropic_stiffness_matrix(material)

    f_int = np.zeros(3 * len(nodes), dtype=np.float64)
    f_th = np.zeros(3 * len(nodes), dtype=np.float64)
    for elem_idx, element in enumerate(elements):
        volume, b_matrix = _tetra_kinematics(nodes[element])
        dofs = np.array([3 * int(node) + axis for node in element for axis in range(3)])
        f_int[dofs] += volume * (b_matrix.T @ stress[elem_idx])
        if material is not None and temp_arr is not None and reference_temperature_k is not None:
            elem_temp = float(np.mean(temp_arr[element]))
            if isinstance(material, TemperatureDependentIsotropicMaterial):
                d_elem, eps_th = _element_constitutive(
                    material, elem_temp, reference_temperature_k
                )
            else:
                assert const_d_matrix is not None
                d_elem = const_d_matrix
                delta_t = elem_temp - reference_temperature_k
                eps_th = np.array(
                    [material.thermal_expansion_per_k * delta_t] * 3 + [0.0] * 3,
                    dtype=np.float64,
                )
            f_th[dofs] += volume * (b_matrix.T @ (d_elem @ eps_th))
    return f_int.reshape(-1, 3), f_th.reshape(-1, 3)


def compute_element_internal_forces(
    nodes_m: ArrayLike,
    tetrahedra: ArrayLike,
    element_stress_pa: ArrayLike,
) -> NDArray[np.float64]:
    """Assemble nodal internal force vector ``sum_e V_e B_e^T sigma_e`` [N]."""
    f_int, _ = compute_element_force_decomposition(nodes_m, tetrahedra, element_stress_pa)
    return f_int


def _assemble_external_forces(
    nodes: NDArray[np.float64],
    elements: NDArray[np.int64],
    nodal_forces_n: ArrayLike | None,
    body_force_density_n_m3: ArrayLike | None,
) -> NDArray[np.float64]:
    """Assemble consistent external nodal force array ``(N, 3)`` in N."""
    forces = np.zeros((len(nodes), 3), dtype=np.float64)
    if nodal_forces_n is not None:
        supplied = np.asarray(nodal_forces_n, dtype=np.float64)
        if supplied.shape != forces.shape or not np.all(np.isfinite(supplied)):
            raise ValueError("nodal_forces_n must be finite with shape (N, 3).")
        forces += supplied
    if body_force_density_n_m3 is not None:
        body = np.asarray(body_force_density_n_m3, dtype=np.float64)
        if body.shape == (3,):
            body = np.broadcast_to(body, (len(nodes), 3))
        if body.shape != (len(nodes), 3) or not np.all(np.isfinite(body)):
            raise ValueError("body_force_density_n_m3 must have shape (3,) or (N, 3).")
        for element in elements:
            volume, _ = _tetra_kinematics(nodes[element])
            mean_body = np.mean(body[element], axis=0)
            for global_node in element:
                forces[int(global_node)] += volume * mean_body / 4.0
    return forces


def summarize_fem_result(
    nodes_m: ArrayLike,
    tetrahedra: ArrayLike,
    fem_result: ThermoelasticFEMResult,
    fixed_dofs: dict[int, float],
    *,
    material: MaterialModel | None = None,
    temperature_k: ArrayLike | None = None,
    reference_temperature_k: float | None = None,
    nodal_forces_n: ArrayLike | None = None,
    body_force_density_n_m3: ArrayLike | None = None,
) -> StructuralSummary:
    """Compute displacement, normal/shear/von Mises stress, and equilibrium stats."""
    nodes = np.asarray(nodes_m, dtype=np.float64)
    elements = np.asarray(tetrahedra, dtype=np.int64)
    disp = fem_result.displacement_m
    stress = fem_result.element_stress_pa
    vm = fem_result.element_von_mises_pa
    vols = fem_result.element_volume_m3
    total_vol = float(np.sum(vols))

    disp_mag = np.linalg.norm(disp, axis=1)
    normal = stress[:, :3]
    shear = stress[:, 3:]
    normal_names = ("sigma_xx", "sigma_yy", "sigma_zz")
    shear_names = ("tau_xy", "tau_yz", "tau_xz")

    n_dofs = 3 * len(nodes)
    constrained = np.array(sorted(fixed_dofs), dtype=np.int64)
    free = np.setdiff1d(np.arange(n_dofs), constrained)

    f_int_arr, f_th_arr = compute_element_force_decomposition(
        nodes,
        elements,
        stress,
        material=material,
        temperature_k=temperature_k,
        reference_temperature_k=reference_temperature_k,
    )
    f_int = f_int_arr.reshape(-1)
    f_th = f_th_arr.reshape(-1)
    f_ext = _assemble_external_forces(nodes, elements, nodal_forces_n, body_force_density_n_m3).reshape(-1)

    if free.size:
        indep_res_norm = float(np.linalg.norm(f_int[free] - f_ext[free]))
        # Use physical driving force scale (external + thermal eigenstress RHS)
        # so pure thermal-load cases with f_ext == 0 do not divide r / r = 1.0.
        rhs_physical_norm = float(np.linalg.norm(f_ext[free] + f_th[free]))
        f_ext_free_norm = float(np.linalg.norm(f_ext[free]))
        f_th_free_norm = float(np.linalg.norm(f_th[free]))
        f_int_mech_free_norm = float(np.linalg.norm(f_int[free] + f_th[free]))
        ref_scale = max(rhs_physical_norm, f_ext_free_norm, f_th_free_norm, f_int_mech_free_norm)
        if ref_scale == 0.0:
            rel_residual = 0.0 if indep_res_norm == 0.0 else indep_res_norm
        else:
            rel_residual = indep_res_norm / ref_scale
    else:
        indep_res_norm = 0.0
        rel_residual = 0.0

    return StructuralSummary(
        node_count=int(len(nodes)),
        element_count=int(len(elements)),
        total_volume_m3=total_vol,
        displacement_magnitude_m=disp_mag,
        max_displacement_m=float(disp_mag.max()),
        avg_displacement_m=float(disp_mag.mean()),
        rms_displacement_m=float(np.sqrt(np.mean(disp_mag ** 2))),
        normal_stress_pa=normal,
        shear_stress_pa=shear,
        max_normal_stress_pa={k: float(normal[:, i].max()) for i, k in enumerate(normal_names)},
        min_normal_stress_pa={k: float(normal[:, i].min()) for i, k in enumerate(normal_names)},
        avg_normal_stress_pa={k: float(normal[:, i].mean()) for i, k in enumerate(normal_names)},
        max_abs_normal_stress_pa=float(np.abs(normal).max()),
        avg_abs_normal_stress_pa=float(np.abs(normal).mean()),
        max_shear_stress_pa={k: float(shear[:, i].max()) for i, k in enumerate(shear_names)},
        min_shear_stress_pa={k: float(shear[:, i].min()) for i, k in enumerate(shear_names)},
        avg_shear_stress_pa={k: float(shear[:, i].mean()) for i, k in enumerate(shear_names)},
        max_abs_shear_stress_pa=float(np.abs(shear).max()),
        avg_abs_shear_stress_pa=float(np.abs(shear).mean()),
        max_von_mises_pa=float(vm.max()),
        min_von_mises_pa=float(vm.min()),
        avg_von_mises_pa=float(vm.mean()),
        volume_weighted_avg_von_mises_pa=float(np.sum(vm * vols) / max(total_vol, 1e-30)),
        free_dof_residual_n=float(fem_result.free_dof_residual_n),
        independent_internal_force_residual_n=indep_res_norm,
        relative_equilibrium_residual=float(rel_residual),
        free_dof_count=int(free.size),
        constrained_dof_count=int(constrained.size),
    )


def solve_thermoelastic_mesh(
    mesh: GmshTetrahedralMesh | str | Path,
    *,
    material: MaterialModel,
    temperature_k: ArrayLike,
    reference_temperature_k: float,
    fixed_dofs: dict[int, float],
    nodal_forces_n: ArrayLike | None = None,
    body_force_density_n_m3: ArrayLike | None = None,
    centrifugal_load: CentrifugalLoadSpec | None = None,
    pressure_load: PressureLoadSpec | None = None,
    source_unit: str = "m",
    allow_binary_v2: bool = True,
    material_label: str = "unspecified_explicit_isotropic_material",
    boundary_condition_label: str = "unspecified_explicit_fixed_dofs",
    thermal_case_label: str = "unspecified_explicit_temperature_field",
    load_case_name: str = "unspecified_load_case",
) -> MeshThermoelasticSimulationResult:
    """Connect a validated Gmsh tetrahedral mesh to the P1 thermoelastic FEM solver.

    Supports constant or temperature-dependent isotropic materials, thermal
    eigenstrain, nodal forces, body forces, centrifugal rotational body forces,
    and exterior boundary-face surface pressure tractions. All physical inputs
    must be provided explicitly by the caller.
    """
    if isinstance(mesh, GmshTetrahedralMesh):
        loaded_mesh = mesh
    else:
        loaded_mesh = read_gmsh_tetrahedral_mesh(
            mesh,
            source_unit=source_unit,
            allow_binary_v2=allow_binary_v2,
        )

    if not loaded_mesh.validation.is_valid:
        raise ValueError(
            "Cannot solve FEM on an invalid Gmsh tetrahedral mesh: "
            + "; ".join(loaded_mesh.validation.errors)
        )

    temp_arr = np.asarray(temperature_k, dtype=np.float64)
    if temp_arr.ndim == 0:
        temp_full = np.full(len(loaded_mesh.nodes_m), float(temp_arr), dtype=np.float64)
    else:
        temp_full = temp_arr

    combined_forces = np.zeros((len(loaded_mesh.nodes_m), 3), dtype=np.float64)
    has_nodal_forces = False
    if nodal_forces_n is not None:
        supplied_f = np.asarray(nodal_forces_n, dtype=np.float64)
        if supplied_f.shape != combined_forces.shape or not np.all(np.isfinite(supplied_f)):
            raise ValueError("nodal_forces_n must be finite with shape (N, 3).")
        combined_forces += supplied_f
        has_nodal_forces = True

    load_metadata: dict[str, Any] = {"load_case_name": load_case_name}
    if centrifugal_load is not None:
        elem_rho_override: NDArray[np.float64] | None = None
        if (
            centrifugal_load.density_kg_m3 is None
            and isinstance(material, TemperatureDependentIsotropicMaterial)
        ):
            elem_temps = np.mean(temp_full[loaded_mesh.tetrahedra], axis=1)
            elem_rho_override = material.density_at(elem_temps)
        f_cf, cf_meta = assemble_centrifugal_nodal_forces(
            loaded_mesh.nodes_m,
            loaded_mesh.tetrahedra,
            centrifugal_load,
            element_density_kg_m3=elem_rho_override,
        )
        combined_forces += f_cf
        load_metadata["centrifugal"] = cf_meta
        has_nodal_forces = True

    if pressure_load is not None:
        f_p, p_meta = assemble_pressure_nodal_forces(
            loaded_mesh.nodes_m,
            loaded_mesh.tetrahedra,
            pressure_load,
        )
        combined_forces += f_p
        load_metadata["pressure"] = p_meta
        has_nodal_forces = True

    effective_nodal_forces = combined_forces if has_nodal_forces else None

    fem_result = solve_thermoelastic_tetra_fem(
        nodes_m=loaded_mesh.nodes_m,
        tetrahedra=loaded_mesh.tetrahedra,
        material=material,
        temperature_k=temp_full,
        reference_temperature_k=reference_temperature_k,
        fixed_dofs=fixed_dofs,
        nodal_forces_n=effective_nodal_forces,
        body_force_density_n_m3=body_force_density_n_m3,
    )

    summary = summarize_fem_result(
        loaded_mesh.nodes_m,
        loaded_mesh.tetrahedra,
        fem_result,
        fixed_dofs,
        material=material,
        temperature_k=temp_full,
        reference_temperature_k=reference_temperature_k,
        nodal_forces_n=effective_nodal_forces,
        body_force_density_n_m3=body_force_density_n_m3,
    )

    temp_stats = {
        "T_min_k": float(temp_full.min()),
        "T_max_k": float(temp_full.max()),
        "T_mean_k": float(temp_full.mean()),
        "T_ref_k": float(reference_temperature_k),
        "delta_T_min_k": float(temp_full.min() - reference_temperature_k),
        "delta_T_max_k": float(temp_full.max() - reference_temperature_k),
    }

    if isinstance(material, TemperatureDependentIsotropicMaterial):
        constitutive_name = "small_strain_temperature_dependent_isotropic_P1"
        mat_meta: dict[str, Any] | None = material.to_metadata_dict()
    else:
        constitutive_name = "small_strain_isotropic_linear_thermoelastic_P1"
        mat_meta = None

    provenance: dict[str, Any] = {
        "mesh_source_path": loaded_mesh.source_path,
        "gmsh_version": loaded_mesh.gmsh_version,
        "gmsh_file_format": loaded_mesh.file_format,
        "coordinate_unit_si": "m",
        "source_unit": loaded_mesh.source_unit,
        "load_case_name": load_case_name,
        "material_label": material_label,
        "constitutive_model": constitutive_name,
        "material_table_metadata": mat_meta,
        "boundary_condition_label": boundary_condition_label,
        "thermal_case_label": thermal_case_label,
        "is_validated_turbine_prediction": False,
        "scientific_scope_note": (
            "Numerical P1 isotropic thermoelastic solution for the explicitly supplied "
            "inputs only; not a validated NASA EEE rotating-blade stress prediction."
        ),
    }

    return MeshThermoelasticSimulationResult(
        mesh=loaded_mesh,
        fem_result=fem_result,
        summary=summary,
        material=material,
        reference_temperature_k=float(reference_temperature_k),
        temperature_stats_k=temp_stats,
        fixed_dofs={int(k): float(v) for k, v in fixed_dofs.items()},
        provenance=provenance,
        load_metadata=load_metadata,
    )
