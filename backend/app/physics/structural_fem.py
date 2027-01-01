"""Linear tetrahedral thermoelastic FEM solver (small strain, isotropic material).

This solver is deliberately input-driven: it does not select turbine alloy
properties, infer support conditions, or label results as validated turbine
predictions. Coordinates are metres, temperatures kelvin, forces newtons,
stresses pascals, and displacements metres.
"""
from __future__ import annotations

from dataclasses import dataclass
import warnings

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.linalg import MatrixRankWarning, spsolve

from app.physics.structural_mechanics import (
    IsotropicMaterial,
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
    material: IsotropicMaterial,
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
        material: Explicit isotropic, constant-property material definition.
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
        It does not implement contact, plasticity, creep, temperature-dependent
        properties, orthotropic MA754, or a validated rotating-blade load case.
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

    d_matrix = isotropic_stiffness_matrix(material)
    rows: list[int] = []
    cols: list[int] = []
    data: list[float] = []
    rhs = forces.reshape(-1).copy()
    element_kinematics: list[tuple[float, NDArray[np.float64], NDArray[np.int64]]] = []

    for element in elements:
        volume, b_matrix = _tetra_kinematics(nodes[element])
        dofs = np.array([3 * int(node) + axis for node in element for axis in range(3)])
        ke = volume * (b_matrix.T @ d_matrix @ b_matrix)
        thermal_delta = float(np.mean(temperature[element]) - reference_temperature_k)
        thermal_strain_vector = np.array(
            [material.thermal_expansion_per_k * thermal_delta] * 3 + [0.0] * 3
        )
        rhs[dofs] += volume * (b_matrix.T @ d_matrix @ thermal_strain_vector)

        if body is not None:
            mean_body = np.mean(body[element], axis=0)
            for local_node, global_node in enumerate(element):
                rhs[3 * int(global_node):3 * int(global_node) + 3] += (
                    volume * mean_body / 4.0
                )

        rows.extend(np.repeat(dofs, 12).tolist())
        cols.extend(np.tile(dofs, 12).tolist())
        data.extend(ke.reshape(-1).tolist())
        element_kinematics.append((volume, b_matrix, dofs))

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
    for index, (volume, b_matrix, dofs) in enumerate(element_kinematics):
        strain = b_matrix @ displacement[dofs]
        delta_t = float(np.mean(temperature[elements[index]]) - reference_temperature_k)
        thermal = np.array([material.thermal_expansion_per_k * delta_t] * 3 + [0.0] * 3)
        element_strain[index] = strain
        element_stress[index] = d_matrix @ (strain - thermal)
        volumes[index] = volume

    return ThermoelasticFEMResult(
        displacement_m=displacement.reshape(-1, 3),
        element_strain=element_strain,
        element_stress_pa=element_stress,
        element_von_mises_pa=von_mises_stress(element_stress),
        element_volume_m3=volumes,
        free_dof_residual_n=residual_norm,
    )
