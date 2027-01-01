"""Independent closed-form analytical benchmarks for P1 thermoelastic FEM validation.

All reference displacement and stress solutions are derived analytically from
3D continuum linear elasticity / thermoelasticity (zero FEM code reuse as the
reference). Structured tetrahedral prism meshes are generated deterministically
using a positively oriented 6-tetrahedron Kuhn decomposition and can be
serialized to ASCII Gmsh 2.2 or 4.1 format for end-to-end validation through
``app.geometry.gmsh_reader``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from app.geometry.gmsh_reader import parse_gmsh_bytes
from app.physics.structural_fem import (
    build_plane_fixed_dofs,
    solve_thermoelastic_mesh,
)
from app.physics.structural_loads import (
    CentrifugalLoadSpec,
    PressureLoadSpec,
    assemble_centrifugal_nodal_forces,
    assemble_pressure_nodal_forces,
)
from app.physics.structural_mechanics import (
    IsotropicMaterial,
    TemperatureDependentIsotropicMaterial,
    von_mises_stress,
)


@dataclass(frozen=True)
class StructuredBarMesh:
    """Structured 3D rectangular prism tetrahedral mesh in SI metres."""

    nodes_m: NDArray[np.float64]
    tetrahedra: NDArray[np.int64]
    length_x_m: float
    width_y_m: float
    height_z_m: float
    nx: int
    ny: int
    nz: int
    characteristic_h_m: float


def generate_structured_bar_tet_mesh(
    length_x_m: float,
    width_y_m: float,
    height_z_m: float,
    nx: int,
    ny: int,
    nz: int,
) -> StructuredBarMesh:
    """Generate a positively oriented 6-tet-per-hex prism mesh in SI metres."""
    if min(length_x_m, width_y_m, height_z_m) <= 0.0:
        raise ValueError("Bar dimensions must be strictly positive.")
    if min(nx, ny, nz) < 1:
        raise ValueError("Grid subdivisions nx, ny, nz must be >= 1.")

    xs = np.linspace(0.0, length_x_m, nx + 1)
    ys = np.linspace(0.0, width_y_m, ny + 1)
    zs = np.linspace(0.0, height_z_m, nz + 1)

    def node_id(i: int, j: int, k: int) -> int:
        return (k * (ny + 1) + j) * (nx + 1) + i

    nodes = np.empty(((nx + 1) * (ny + 1) * (nz + 1), 3), dtype=np.float64)
    for k, z in enumerate(zs):
        for j, y in enumerate(ys):
            for i, x in enumerate(xs):
                nodes[node_id(i, j, k)] = [x, y, z]

    # Kuhn 6-tetrahedra decomposition of unit cube [0,1]^3; all det > 0.
    tets: list[tuple[int, int, int, int]] = []
    for k in range(nz):
        for j in range(ny):
            for i in range(nx):
                v000 = node_id(i, j, k)
                v100 = node_id(i + 1, j, k)
                v010 = node_id(i, j + 1, k)
                v110 = node_id(i + 1, j + 1, k)
                v001 = node_id(i, j, k + 1)
                v101 = node_id(i + 1, j, k + 1)
                v011 = node_id(i, j + 1, k + 1)
                v111 = node_id(i + 1, j + 1, k + 1)
                # Each path permutes (x, y, z): verified positive signed volume.
                # Verify: det([1,0,0],[1,1,0],[1,1,1]) = +1.
                tets.extend(
                    [
                        (v000, v100, v110, v111),  # +x, +y, +z -> +1
                        (v000, v110, v010, v111),  # swapped parity -> flip: (v000,v010,v110,v111) is -1
                        (v000, v010, v011, v111),  # +y, +z, +x -> +1
                        (v000, v011, v001, v111),  # swap -> +1
                        (v000, v001, v101, v111),  # +z, +x, +y -> +1
                        (v000, v101, v100, v111),  # swap -> +1
                    ]
                )

    tet_arr = np.asarray(tets, dtype=np.int64)
    # Double-check all signed volumes are strictly positive at creation time.
    p0, p1, p2, p3 = nodes[tet_arr[:, 0]], nodes[tet_arr[:, 1]], nodes[tet_arr[:, 2]], nodes[tet_arr[:, 3]]
    sv = np.einsum("ij,ij->i", p1 - p0, np.cross(p2 - p0, p3 - p0)) / 6.0
    if not np.all(sv > 0.0):
        raise RuntimeError("Internal error: generated Kuhn tetrahedron has non-positive volume.")

    dx = length_x_m / nx
    dy = width_y_m / ny
    dz = height_z_m / nz
    h_char = float(np.sqrt(dx**2 + dy**2 + dz**2))
    return StructuredBarMesh(
        nodes_m=nodes,
        tetrahedra=tet_arr,
        length_x_m=float(length_x_m),
        width_y_m=float(width_y_m),
        height_z_m=float(height_z_m),
        nx=int(nx),
        ny=int(ny),
        nz=int(nz),
        characteristic_h_m=h_char,
    )


def serialize_bar_mesh_to_gmsh_ascii(
    mesh: StructuredBarMesh,
    *,
    version: Literal["2.2", "4.1"] = "2.2",
) -> bytes:
    """Serialize a tetrahedral mesh to ASCII Gmsh 2.2 or 4.1 format."""
    n_nodes = len(mesh.nodes_m)
    n_elems = len(mesh.tetrahedra)
    lines: list[str] = ["$MeshFormat", f"{version} 0 8", "$EndMeshFormat"]

    if version == "2.2":
        lines.append("$Nodes")
        lines.append(str(n_nodes))
        for idx, (x, y, z) in enumerate(mesh.nodes_m, start=1):
            lines.append(f"{idx} {x:.17g} {y:.17g} {z:.17g}")
        lines.append("$EndNodes")
        lines.append("$Elements")
        lines.append(str(n_elems))
        for idx, (a, b, c, d) in enumerate(mesh.tetrahedra, start=1):
            lines.append(f"{idx} 4 2 0 1 {int(a) + 1} {int(b) + 1} {int(c) + 1} {int(d) + 1}")
        lines.append("$EndElements")
    elif version == "4.1":
        lines.append("$Nodes")
        lines.append(f"1 {n_nodes} 1 {n_nodes}")
        lines.append(f"3 1 0 {n_nodes}")
        for idx in range(1, n_nodes + 1):
            lines.append(str(idx))
        for x, y, z in mesh.nodes_m:
            lines.append(f"{x:.17g} {y:.17g} {z:.17g}")
        lines.append("$EndNodes")
        lines.append("$Elements")
        lines.append(f"1 {n_elems} 1 {n_elems}")
        lines.append(f"3 1 4 {n_elems}")
        for idx, (a, b, c, d) in enumerate(mesh.tetrahedra, start=1):
            lines.append(f"{idx} {int(a) + 1} {int(b) + 1} {int(c) + 1} {int(d) + 1}")
        lines.append("$EndElements")
    else:
        raise ValueError(f"Unsupported serialization version {version!r}.")

    return ("\n".join(lines) + "\n").encode("ascii")


def _assemble_face_traction_forces(
    nodes_m: NDArray[np.float64],
    tetrahedra: NDArray[np.int64],
    *,
    face_axis: int,
    face_coord_m: float,
    tolerance_m: float,
    traction_fn,
) -> NDArray[np.float64]:
    """Assemble exact P1 consistent nodal forces for linear traction on a planar face."""
    forces = np.zeros_like(nodes_m, dtype=np.float64)
    seen_faces: set[tuple[int, int, int]] = set()

    for a, b, c, d in tetrahedra:
        elem = (int(a), int(b), int(c), int(d))
        for face in (
            (elem[0], elem[1], elem[2]),
            (elem[0], elem[1], elem[3]),
            (elem[0], elem[2], elem[3]),
            (elem[1], elem[2], elem[3]),
        ):
            if np.all(np.abs(nodes_m[list(face), face_axis] - face_coord_m) <= tolerance_m):
                key = tuple(sorted(face))
                if key in seen_faces:
                    continue
                seen_faces.add(key)
                p0, p1, p2 = nodes_m[face[0]], nodes_m[face[1]], nodes_m[face[2]]
                area = 0.5 * float(np.linalg.norm(np.cross(p1 - p0, p2 - p0)))
                t0 = np.asarray(traction_fn(p0), dtype=np.float64)
                t1 = np.asarray(traction_fn(p1), dtype=np.float64)
                t2 = np.asarray(traction_fn(p2), dtype=np.float64)
                # Exact integral int_tri N_i (sum N_j t_j) dA = (A/12) * (2 t_i + sum_{j!=i} t_j)
                forces[face[0]] += (area / 12.0) * (2.0 * t0 + t1 + t2)
                forces[face[1]] += (area / 12.0) * (t0 + 2.0 * t1 + t2)
                forces[face[2]] += (area / 12.0) * (t0 + t1 + 2.0 * t2)

    if not seen_faces:
        raise ValueError(f"No boundary triangular faces found on axis {face_axis} == {face_coord_m}.")
    return forces


def _build_duffy_tet_quadrature(n_1d: int = 4) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return strictly positive Duffy-Gauss-Legendre rule ``(bary[Q, 4], w[Q])``.

    For ``n_1d=4``, exact for all polynomials up to total degree 5 on a tetrahedron
    with ``sum(w) == 1`` (so exact for continuous ``||u_h - u_exact||^2`` with
    quadratic ``u_exact`` and linear ``u_h``).
    """
    g, wg = np.polynomial.legendre.leggauss(n_1d)
    u = 0.5 * (g + 1.0)
    wu = 0.5 * wg
    bary: list[tuple[float, float, float, float]] = []
    weights: list[float] = []
    for r, wr in zip(u, wu):
        for s, ws in zip(u, wu):
            for t, wt in zip(u, wu):
                l1 = float(r)
                l2 = float(s * (1.0 - r))
                l3 = float(t * (1.0 - r) * (1.0 - s))
                l0 = 1.0 - l1 - l2 - l3
                w = float(6.0 * wr * ws * wt * ((1.0 - r) ** 2) * (1.0 - s))
                bary.append((l0, l1, l2, l3))
                weights.append(w)
    return np.asarray(bary, dtype=np.float64), np.asarray(weights, dtype=np.float64)


_TET_QUAD_BARY, _TET_QUAD_W = _build_duffy_tet_quadrature(4)


def _continuous_displacement_l2_error(
    nodes_m: NDArray[np.float64],
    tetrahedra: NDArray[np.int64],
    element_volumes_m3: NDArray[np.float64],
    fem_disp_m: NDArray[np.float64],
    exact_disp_fn,
) -> tuple[float, float]:
    """Return continuous ``(l2_err_m, rel_l2_err)`` integrated over all tets."""
    elem_pts = nodes_m[tetrahedra]          # (M, 4, 3)
    elem_u_fem = fem_disp_m[tetrahedra]     # (M, 4, 3)
    q_pts = np.einsum("qa,mad->mqd", _TET_QUAD_BARY, elem_pts)
    q_u_fem = np.einsum("qa,mad->mqd", _TET_QUAD_BARY, elem_u_fem)
    q_u_exact = np.asarray(exact_disp_fn(q_pts.reshape(-1, 3)), dtype=np.float64).reshape(q_pts.shape)

    err_sq_elem = np.einsum("q,mq->m", _TET_QUAD_W, np.sum((q_u_fem - q_u_exact) ** 2, axis=2))
    ex_sq_elem = np.einsum("q,mq->m", _TET_QUAD_W, np.sum(q_u_exact ** 2, axis=2))
    l2_err = float(np.sqrt(np.sum(element_volumes_m3 * err_sq_elem)))
    l2_exact = float(np.sqrt(np.sum(element_volumes_m3 * ex_sq_elem)))
    return l2_err, l2_err / max(l2_exact, 1e-30)


def _compare_to_analytical(
    *,
    name: str,
    level: str,
    mesh: StructuredBarMesh,
    fem_disp_m: NDArray[np.float64],
    exact_disp_m: NDArray[np.float64],
    exact_disp_fn,
    fem_stress_pa: NDArray[np.float64],
    exact_stress_pa: NDArray[np.float64],
    element_volumes_m3: NDArray[np.float64],
    free_dof_residual_n: float,
    independent_internal_force_residual_n: float,
    relative_equilibrium_residual: float,
) -> dict[str, Any]:
    disp_err = fem_disp_m - exact_disp_m
    disp_l2 = float(np.linalg.norm(disp_err))
    disp_exact_l2 = float(np.linalg.norm(exact_disp_m))
    disp_rel_l2 = disp_l2 / max(disp_exact_l2, 1e-30)
    disp_max_abs = float(np.linalg.norm(disp_err, axis=1).max())
    disp_exact_max = float(np.linalg.norm(exact_disp_m, axis=1).max())
    disp_cont_l2, disp_cont_rel_l2 = _continuous_displacement_l2_error(
        mesh.nodes_m, mesh.tetrahedra, element_volumes_m3, fem_disp_m, exact_disp_fn
    )

    stress_err = fem_stress_pa - exact_stress_pa
    total_vol = float(np.sum(element_volumes_m3))
    w = element_volumes_m3 / total_vol
    stress_l2_vol = float(np.sqrt(np.sum(w * np.sum(stress_err**2, axis=1))))
    stress_exact_l2_vol = float(np.sqrt(np.sum(w * np.sum(exact_stress_pa**2, axis=1))))
    stress_rel_l2_vol = stress_l2_vol / max(stress_exact_l2_vol, 1e-30)
    stress_max_comp_err = float(np.abs(stress_err).max())

    fem_vm = von_mises_stress(fem_stress_pa)
    exact_vm = von_mises_stress(exact_stress_pa)
    vm_l2_vol = float(np.sqrt(np.sum(w * (fem_vm - exact_vm) ** 2)))
    vm_exact_l2_vol = float(np.sqrt(np.sum(w * exact_vm**2)))
    vm_rel_l2_vol = vm_l2_vol / max(vm_exact_l2_vol, 1e-30)

    return {
        "benchmark": name,
        "mesh_level": level,
        "nx": mesh.nx,
        "ny": mesh.ny,
        "nz": mesh.nz,
        "characteristic_h_m": mesh.characteristic_h_m,
        "node_count": int(len(mesh.nodes_m)),
        "element_count": int(len(mesh.tetrahedra)),
        "total_volume_m3": total_vol,
        "analytical_max_displacement_m": disp_exact_max,
        "fem_max_displacement_m": float(np.linalg.norm(fem_disp_m, axis=1).max()),
        "displacement_l2_error_m": disp_l2,
        "displacement_relative_l2_error": disp_rel_l2,
        "displacement_continuous_l2_error_m": disp_cont_l2,
        "displacement_continuous_relative_l2_error": disp_cont_rel_l2,
        "displacement_max_abs_error_m": disp_max_abs,
        "analytical_rms_stress_pa": stress_exact_l2_vol,
        "fem_rms_stress_pa": float(np.sqrt(np.sum(w * np.sum(fem_stress_pa**2, axis=1)))),
        "stress_volume_l2_error_pa": stress_l2_vol,
        "stress_relative_l2_error": stress_rel_l2_vol,
        "stress_max_component_error_pa": stress_max_comp_err,
        "analytical_rms_von_mises_pa": vm_exact_l2_vol,
        "fem_rms_von_mises_pa": float(np.sqrt(np.sum(w * fem_vm**2))),
        "von_mises_relative_l2_error": vm_rel_l2_vol,
        "free_dof_residual_n": float(free_dof_residual_n),
        "independent_internal_force_residual_n": float(independent_internal_force_residual_n),
        "relative_equilibrium_residual": float(relative_equilibrium_residual),
    }


def _convergence_rate(e_coarse: float, e_fine: float, h_coarse: float, h_fine: float) -> float | None:
    if e_coarse <= 0.0 or e_fine <= 0.0 or h_coarse <= h_fine:
        return None
    return float(np.log(e_coarse / e_fine) / np.log(h_coarse / h_fine))


def run_uniaxial_tension_benchmark(
    *,
    material: IsotropicMaterial,
    applied_stress_pa: float = 100.0e6,
    length_x_m: float = 0.10,
    width_y_m: float = 0.02,
    height_z_m: float = 0.02,
    nx: int = 5,
    ny: int = 1,
    nz: int = 1,
    gmsh_version: Literal["2.2", "4.1"] = "2.2",
) -> dict[str, Any]:
    """Benchmark A: exact 3D uniaxial tension patch test with lateral Poisson contraction."""
    bar = generate_structured_bar_tet_mesh(length_x_m, width_y_m, height_z_m, nx, ny, nz)
    raw = serialize_bar_mesh_to_gmsh_ascii(bar, version=gmsh_version)
    gmsh_mesh = parse_gmsh_bytes(raw, source_unit="m", allow_binary_v2=False, source_path=f"in_memory_uniaxial_v{gmsh_version}.msh")

    tol = 1e-12
    fixed = {}
    fixed.update(build_plane_fixed_dofs(gmsh_mesh.nodes_m, axis=0, coordinate_m=0.0, tolerance_m=tol, dof_axes=(0,), prescribed_displacement_m=0.0))
    fixed.update(build_plane_fixed_dofs(gmsh_mesh.nodes_m, axis=1, coordinate_m=0.0, tolerance_m=tol, dof_axes=(1,), prescribed_displacement_m=0.0))
    fixed.update(build_plane_fixed_dofs(gmsh_mesh.nodes_m, axis=2, coordinate_m=0.0, tolerance_m=tol, dof_axes=(2,), prescribed_displacement_m=0.0))

    forces = _assemble_face_traction_forces(
        gmsh_mesh.nodes_m,
        gmsh_mesh.tetrahedra,
        face_axis=0,
        face_coord_m=length_x_m,
        tolerance_m=tol,
        traction_fn=lambda _p: np.array([applied_stress_pa, 0.0, 0.0]),
    )

    sim = solve_thermoelastic_mesh(
        gmsh_mesh,
        material=material,
        temperature_k=300.0,
        reference_temperature_k=300.0,
        fixed_dofs=fixed,
        nodal_forces_n=forces,
        material_label="synthetic_analytical_benchmark_material",
        boundary_condition_label="symmetry_rollers_x0_y0_z0_plus_uniform_end_traction",
        thermal_case_label="isothermal_T_eq_T_ref_300K",
    )

    e_mod, nu = material.youngs_modulus_pa, material.poisson_ratio

    def exact_disp_fn(pts: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.column_stack(
            [
                (applied_stress_pa / e_mod) * pts[:, 0],
                (-nu * applied_stress_pa / e_mod) * pts[:, 1],
                (-nu * applied_stress_pa / e_mod) * pts[:, 2],
            ]
        )

    exact_disp = exact_disp_fn(gmsh_mesh.nodes_m)
    exact_stress = np.zeros((len(gmsh_mesh.tetrahedra), 6), dtype=np.float64)
    exact_stress[:, 0] = applied_stress_pa

    return _compare_to_analytical(
        name="uniaxial_tension_patch_test",
        level="single",
        mesh=bar,
        fem_disp_m=sim.fem_result.displacement_m,
        exact_disp_m=exact_disp,
        exact_disp_fn=exact_disp_fn,
        fem_stress_pa=sim.fem_result.element_stress_pa,
        exact_stress_pa=exact_stress,
        element_volumes_m3=sim.fem_result.element_volume_m3,
        free_dof_residual_n=sim.summary.free_dof_residual_n,
        independent_internal_force_residual_n=sim.summary.independent_internal_force_residual_n,
        relative_equilibrium_residual=sim.summary.relative_equilibrium_residual,
    )


def run_thermoelastic_gradient_refinement_study(
    *,
    material: IsotropicMaterial,
    delta_t_k: float = 200.0,
    reference_temperature_k: float = 300.0,
    length_x_m: float = 0.10,
    width_y_m: float = 0.02,
    height_z_m: float = 0.02,
    levels: tuple[tuple[str, int, int, int], ...] = (
        ("coarse", 5, 1, 1),
        ("medium", 10, 2, 2),
        ("fine", 20, 4, 4),
    ),
    gmsh_version: Literal["2.2", "4.1"] = "4.1",
) -> dict[str, Any]:
    """Benchmark B: laterally confined bar with linear T(x), exact quadratic u_x(x).

    Analytical closed-form 3D continuum thermoelastic solution:
      T(x) = T_ref + delta_T * (x / L)
      u_x(x) = ((1 + nu) / (2 * (1 - nu))) * alpha * delta_T * x * (x - L) / L
      u_y = u_z = 0
      sigma_xx = -E * alpha * delta_T / (2 * (1 - 2 * nu))   (constant)
      sigma_yy(x) = sigma_zz(x) = -E * alpha * delta_T / (1 - nu) * (x / L)
                                   - nu * E * alpha * delta_T / (2 * (1 - nu) * (1 - 2 * nu))
      tau_xy = tau_yz = tau_xz = 0
    """
    e_mod = material.youngs_modulus_pa
    nu = material.poisson_ratio
    alpha = material.thermal_expansion_per_k
    tol = 1e-12
    results: list[dict[str, Any]] = []

    for level_name, nx, ny, nz in levels:
        bar = generate_structured_bar_tet_mesh(length_x_m, width_y_m, height_z_m, nx, ny, nz)
        raw = serialize_bar_mesh_to_gmsh_ascii(bar, version=gmsh_version)
        gmsh_mesh = parse_gmsh_bytes(
            raw,
            source_unit="m",
            allow_binary_v2=False,
            source_path=f"in_memory_thermo_grad_{level_name}_v{gmsh_version}.msh",
        )

        x = gmsh_mesh.nodes_m[:, 0]
        temp_k = reference_temperature_k + delta_t_k * (x / length_x_m)

        fixed: dict[int, float] = {}
        fixed.update(build_plane_fixed_dofs(gmsh_mesh.nodes_m, axis=0, coordinate_m=0.0, tolerance_m=tol, dof_axes=(0,)))
        fixed.update(build_plane_fixed_dofs(gmsh_mesh.nodes_m, axis=0, coordinate_m=length_x_m, tolerance_m=tol, dof_axes=(0,)))
        fixed.update(build_plane_fixed_dofs(gmsh_mesh.nodes_m, axis=1, coordinate_m=0.0, tolerance_m=tol, dof_axes=(1,)))
        fixed.update(build_plane_fixed_dofs(gmsh_mesh.nodes_m, axis=1, coordinate_m=width_y_m, tolerance_m=tol, dof_axes=(1,)))
        fixed.update(build_plane_fixed_dofs(gmsh_mesh.nodes_m, axis=2, coordinate_m=0.0, tolerance_m=tol, dof_axes=(2,)))
        fixed.update(build_plane_fixed_dofs(gmsh_mesh.nodes_m, axis=2, coordinate_m=height_z_m, tolerance_m=tol, dof_axes=(2,)))

        sim = solve_thermoelastic_mesh(
            gmsh_mesh,
            material=material,
            temperature_k=temp_k,
            reference_temperature_k=reference_temperature_k,
            fixed_dofs=fixed,
            material_label="synthetic_analytical_benchmark_material",
            boundary_condition_label="axially_and_laterally_confined_normal_rollers",
            thermal_case_label=f"linear_axial_gradient_dT_{delta_t_k}K",
        )

        def exact_disp_fn(pts: NDArray[np.float64]) -> NDArray[np.float64]:
            px = pts[:, 0]
            ux = ((1.0 + nu) / (2.0 * (1.0 - nu))) * alpha * delta_t_k * px * (px - length_x_m) / length_x_m
            return np.column_stack([ux, np.zeros_like(px), np.zeros_like(px)])

        exact_disp = exact_disp_fn(gmsh_mesh.nodes_m)

        centroids_x = gmsh_mesh.nodes_m[gmsh_mesh.tetrahedra, 0].mean(axis=1)
        sig_xx = -e_mod * alpha * delta_t_k / (2.0 * (1.0 - 2.0 * nu))
        sig_lat = (
            -(e_mod * alpha * delta_t_k / (1.0 - nu)) * (centroids_x / length_x_m)
            - (nu * e_mod * alpha * delta_t_k) / (2.0 * (1.0 - nu) * (1.0 - 2.0 * nu))
        )
        exact_stress = np.zeros((len(gmsh_mesh.tetrahedra), 6), dtype=np.float64)
        exact_stress[:, 0] = sig_xx
        exact_stress[:, 1] = sig_lat
        exact_stress[:, 2] = sig_lat

        results.append(
            _compare_to_analytical(
                name="thermoelastic_linear_gradient_bar",
                level=level_name,
                mesh=bar,
                fem_disp_m=sim.fem_result.displacement_m,
                exact_disp_m=exact_disp,
                exact_disp_fn=exact_disp_fn,
                fem_stress_pa=sim.fem_result.element_stress_pa,
                exact_stress_pa=exact_stress,
                element_volumes_m3=sim.fem_result.element_volume_m3,
                free_dof_residual_n=sim.summary.free_dof_residual_n,
                independent_internal_force_residual_n=sim.summary.independent_internal_force_residual_n,
                relative_equilibrium_residual=sim.summary.relative_equilibrium_residual,
            )
        )

    rates: list[dict[str, Any]] = []
    for coarse, fine in zip(results[:-1], results[1:]):
        rates.append(
            {
                "pair": f"{coarse['mesh_level']}_to_{fine['mesh_level']}",
                "h_ratio": coarse["characteristic_h_m"] / fine["characteristic_h_m"],
                "displacement_l2_order": _convergence_rate(
                    coarse["displacement_relative_l2_error"],
                    fine["displacement_relative_l2_error"],
                    coarse["characteristic_h_m"],
                    fine["characteristic_h_m"],
                ),
                "displacement_continuous_l2_order": _convergence_rate(
                    coarse["displacement_continuous_relative_l2_error"],
                    fine["displacement_continuous_relative_l2_error"],
                    coarse["characteristic_h_m"],
                    fine["characteristic_h_m"],
                ),
                "stress_l2_order": _convergence_rate(
                    coarse["stress_relative_l2_error"],
                    fine["stress_relative_l2_error"],
                    coarse["characteristic_h_m"],
                    fine["characteristic_h_m"],
                ),
                "von_mises_l2_order": _convergence_rate(
                    coarse["von_mises_relative_l2_error"],
                    fine["von_mises_relative_l2_error"],
                    coarse["characteristic_h_m"],
                    fine["characteristic_h_m"],
                ),
            }
        )

    return {
        "benchmark": "thermoelastic_linear_gradient_bar",
        "gmsh_ascii_version_roundtrip": gmsh_version,
        "parameters": {
            "length_x_m": length_x_m,
            "width_y_m": width_y_m,
            "height_z_m": height_z_m,
            "reference_temperature_k": reference_temperature_k,
            "delta_t_k": delta_t_k,
            "youngs_modulus_pa": e_mod,
            "poisson_ratio": nu,
            "thermal_expansion_per_k": alpha,
        },
        "levels": results,
        "observed_convergence_rates": rates,
    }


def run_pure_bending_refinement_study(
    *,
    material: IsotropicMaterial,
    curvature_per_m: float = 0.01,
    length_x_m: float = 0.10,
    width_y_m: float = 0.02,
    height_z_m: float = 0.02,
    levels: tuple[tuple[str, int, int, int], ...] = (
        ("coarse", 5, 1, 1),
        ("medium", 10, 2, 2),
        ("fine", 20, 4, 4),
    ),
    gmsh_version: Literal["2.2", "4.1"] = "2.2",
) -> dict[str, Any]:
    """Benchmark C: exact 3D Saint-Venant pure bending of a rectangular prism.

    In centered transverse coordinates ``yc = y - W/2``, ``zc = z - H/2``:
      u_x = -kappa * x * yc
      u_y = 0.5 * kappa * (x^2 + nu * (yc^2 - zc^2))
      u_z = nu * kappa * yc * zc
      sigma_xx = -E * kappa * yc   (all other 5 stress components == 0)
    """
    e_mod = material.youngs_modulus_pa
    nu = material.poisson_ratio
    tol = 1e-12
    yc0 = 0.5 * width_y_m
    zc0 = 0.5 * height_z_m
    results: list[dict[str, Any]] = []

    def exact_u_xyz(pts: NDArray[np.float64]) -> NDArray[np.float64]:
        x = pts[:, 0]
        yc = pts[:, 1] - yc0
        zc = pts[:, 2] - zc0
        return np.column_stack(
            [
                -curvature_per_m * x * yc,
                0.5 * curvature_per_m * (x**2 + nu * (yc**2 - zc**2)),
                nu * curvature_per_m * yc * zc,
            ]
        )

    for level_name, nx, ny, nz in levels:
        bar = generate_structured_bar_tet_mesh(length_x_m, width_y_m, height_z_m, nx, ny, nz)
        raw = serialize_bar_mesh_to_gmsh_ascii(bar, version=gmsh_version)
        gmsh_mesh = parse_gmsh_bytes(
            raw,
            source_unit="m",
            allow_binary_v2=False,
            source_path=f"in_memory_pure_bending_{level_name}_v{gmsh_version}.msh",
        )

        exact_disp = exact_u_xyz(gmsh_mesh.nodes_m)
        x0_nodes = np.nonzero(np.abs(gmsh_mesh.nodes_m[:, 0]) <= tol)[0]
        fixed = {
            3 * int(node) + ax: float(exact_disp[int(node), ax])
            for node in x0_nodes
            for ax in (0, 1, 2)
        }

        forces = _assemble_face_traction_forces(
            gmsh_mesh.nodes_m,
            gmsh_mesh.tetrahedra,
            face_axis=0,
            face_coord_m=length_x_m,
            tolerance_m=tol,
            traction_fn=lambda p: np.array([-e_mod * curvature_per_m * (p[1] - yc0), 0.0, 0.0]),
        )

        sim = solve_thermoelastic_mesh(
            gmsh_mesh,
            material=material,
            temperature_k=300.0,
            reference_temperature_k=300.0,
            fixed_dofs=fixed,
            nodal_forces_n=forces,
            material_label="synthetic_analytical_benchmark_material",
            boundary_condition_label="exact_saint_venant_displacement_x0_and_linear_traction_xL",
            thermal_case_label="isothermal_T_eq_T_ref_300K",
        )

        centroids_yc = gmsh_mesh.nodes_m[gmsh_mesh.tetrahedra, 1].mean(axis=1) - yc0
        exact_stress = np.zeros((len(gmsh_mesh.tetrahedra), 6), dtype=np.float64)
        exact_stress[:, 0] = -e_mod * curvature_per_m * centroids_yc

        results.append(
            _compare_to_analytical(
                name="saint_venant_pure_bending",
                level=level_name,
                mesh=bar,
                fem_disp_m=sim.fem_result.displacement_m,
                exact_disp_m=exact_disp,
                exact_disp_fn=exact_u_xyz,
                fem_stress_pa=sim.fem_result.element_stress_pa,
                exact_stress_pa=exact_stress,
                element_volumes_m3=sim.fem_result.element_volume_m3,
                free_dof_residual_n=sim.summary.free_dof_residual_n,
                independent_internal_force_residual_n=sim.summary.independent_internal_force_residual_n,
                relative_equilibrium_residual=sim.summary.relative_equilibrium_residual,
            )
        )

    rates: list[dict[str, Any]] = []
    for coarse, fine in zip(results[:-1], results[1:]):
        rates.append(
            {
                "pair": f"{coarse['mesh_level']}_to_{fine['mesh_level']}",
                "h_ratio": coarse["characteristic_h_m"] / fine["characteristic_h_m"],
                "displacement_l2_order": _convergence_rate(
                    coarse["displacement_relative_l2_error"],
                    fine["displacement_relative_l2_error"],
                    coarse["characteristic_h_m"],
                    fine["characteristic_h_m"],
                ),
                "displacement_continuous_l2_order": _convergence_rate(
                    coarse["displacement_continuous_relative_l2_error"],
                    fine["displacement_continuous_relative_l2_error"],
                    coarse["characteristic_h_m"],
                    fine["characteristic_h_m"],
                ),
                "stress_l2_order": _convergence_rate(
                    coarse["stress_relative_l2_error"],
                    fine["stress_relative_l2_error"],
                    coarse["characteristic_h_m"],
                    fine["characteristic_h_m"],
                ),
                "von_mises_l2_order": _convergence_rate(
                    coarse["von_mises_relative_l2_error"],
                    fine["von_mises_relative_l2_error"],
                    coarse["characteristic_h_m"],
                    fine["characteristic_h_m"],
                ),
            }
        )

    return {
        "benchmark": "saint_venant_pure_bending",
        "gmsh_ascii_version_roundtrip": gmsh_version,
        "parameters": {
            "length_x_m": length_x_m,
            "width_y_m": width_y_m,
            "height_z_m": height_z_m,
            "curvature_per_m": curvature_per_m,
            "youngs_modulus_pa": e_mod,
            "poisson_ratio": nu,
        },
        "levels": results,
        "observed_convergence_rates": rates,
    }


def run_centrifugal_bar_refinement_study(
    *,
    youngs_modulus_pa: float = 200.0e9,
    density_kg_m3: float = 8000.0,
    angular_velocity_rad_s: float = 500.0,
    r_inner_m: float = 0.30,
    length_x_m: float = 0.10,
    width_y_m: float = 0.02,
    height_z_m: float = 0.02,
    levels: tuple[tuple[str, int, int, int], ...] = (
        ("coarse", 4, 2, 1),
        ("medium", 8, 4, 2),
        ("fine", 16, 8, 4),
    ),
    gmsh_version: Literal["2.2", "4.1"] = "4.1",
) -> dict[str, Any]:
    """Benchmark D: exact 3D spinning bar under centrifugal body force (nu = 0).

    For a bar spanning ``x in [R_0, R_0 + L]``, ``y in [-W/2, +W/2]``,
    ``z in [0, H]`` rotating about the z-axis through the origin with ``nu = 0``,
    the exact 3D continuum elasticity solution is:
      u_x(x) = (rho * omega^2 / (2 E)) * (R_out^2 * (x - R_0) - (x^3 - R_0^3) / 3)
      u_y(y) = (rho * omega^2 / (2 E)) * ((W/2)^2 * y - y^3 / 3)
      u_z = 0
      sigma_xx(x) = (rho * omega^2 / 2) * (R_out^2 - x^2)
      sigma_yy(y) = (rho * omega^2 / 2) * ((W/2)^2 - y^2)
      sigma_zz = tau_xy = tau_yz = tau_xz = 0
    where ``R_out = R_0 + L`` and ``ny`` is even so ``y = 0`` is a mesh plane.
    """
    mat = IsotropicMaterial(
        youngs_modulus_pa=youngs_modulus_pa,
        poisson_ratio=0.0,
        thermal_expansion_per_k=0.0,
    )
    r_out = r_inner_m + length_x_m
    half_w = 0.5 * width_y_m
    tol = 1e-12
    results: list[dict[str, Any]] = []
    force_checks: list[dict[str, float]] = []

    for level_name, nx, ny, nz in levels:
        if ny % 2 != 0:
            raise ValueError("ny must be even so y = 0 lies on a mesh plane.")
        bar_local = generate_structured_bar_tet_mesh(length_x_m, width_y_m, height_z_m, nx, ny, nz)
        shifted_nodes = bar_local.nodes_m.copy()
        shifted_nodes[:, 0] += r_inner_m
        # Center y around the z rotation axis so centroid lies on y = 0 (exact F_y = 0).
        shifted_nodes[:, 1] -= half_w
        bar = StructuredBarMesh(
            nodes_m=shifted_nodes,
            tetrahedra=bar_local.tetrahedra,
            length_x_m=length_x_m,
            width_y_m=width_y_m,
            height_z_m=height_z_m,
            nx=nx,
            ny=ny,
            nz=nz,
            characteristic_h_m=bar_local.characteristic_h_m,
        )
        raw = serialize_bar_mesh_to_gmsh_ascii(bar, version=gmsh_version)
        gmsh_mesh = parse_gmsh_bytes(
            raw,
            source_unit="m",
            allow_binary_v2=False,
            source_path=f"in_memory_centrifugal_{level_name}_v{gmsh_version}.msh",
        )

        spec = CentrifugalLoadSpec(
            angular_velocity_rad_s=angular_velocity_rad_s,
            axis_direction=(0.0, 0.0, 1.0),
            axis_origin_m=(0.0, 0.0, 0.0),
            density_kg_m3=density_kg_m3,
            label="analytical_spinning_bar_benchmark",
        )
        _, cf_meta = assemble_centrifugal_nodal_forces(
            gmsh_mesh.nodes_m, gmsh_mesh.tetrahedra, spec
        )
        vol_exact = length_x_m * width_y_m * height_z_m
        r_centroid = r_inner_m + 0.5 * length_x_m
        exact_total_fx = density_kg_m3 * vol_exact * (angular_velocity_rad_s ** 2) * r_centroid
        force_rel_err = abs(cf_meta["total_force_vector_n"][0] - exact_total_fx) / max(exact_total_fx, 1e-30)
        force_checks.append(
            {
                "mesh_level": level_name,
                "exact_total_fx_n": exact_total_fx,
                "assembled_total_fx_n": float(cf_meta["total_force_vector_n"][0]),
                "relative_total_force_error": float(force_rel_err),
                "transverse_force_residual_n": float(
                    np.hypot(cf_meta["total_force_vector_n"][1], cf_meta["total_force_vector_n"][2])
                ),
            }
        )

        fixed: dict[int, float] = {}
        fixed.update(
            build_plane_fixed_dofs(
                gmsh_mesh.nodes_m, axis=0, coordinate_m=r_inner_m, tolerance_m=tol, dof_axes=(0,)
            )
        )
        fixed.update(
            build_plane_fixed_dofs(
                gmsh_mesh.nodes_m, axis=1, coordinate_m=0.0, tolerance_m=tol, dof_axes=(1,)
            )
        )
        fixed.update(
            build_plane_fixed_dofs(
                gmsh_mesh.nodes_m, axis=2, coordinate_m=0.0, tolerance_m=tol, dof_axes=(2,)
            )
        )

        sim = solve_thermoelastic_mesh(
            gmsh_mesh,
            material=mat,
            temperature_k=300.0,
            reference_temperature_k=300.0,
            fixed_dofs=fixed,
            centrifugal_load=spec,
            material_label="synthetic_analytical_benchmark_nu0",
            boundary_condition_label="symmetry_rollers_xR0_y0_z0",
            thermal_case_label="isothermal_300K",
            load_case_name=f"centrifugal_bar_{level_name}",
        )

        def exact_disp_fn(pts: NDArray[np.float64]) -> NDArray[np.float64]:
            px = pts[:, 0]
            py = pts[:, 1]
            factor = density_kg_m3 * (angular_velocity_rad_s ** 2) / (2.0 * youngs_modulus_pa)
            ux = factor * ((r_out ** 2) * (px - r_inner_m) - (px ** 3 - r_inner_m ** 3) / 3.0)
            uy = factor * ((half_w ** 2) * py - (py ** 3) / 3.0)
            return np.column_stack([ux, uy, np.zeros_like(px)])

        exact_disp = exact_disp_fn(gmsh_mesh.nodes_m)
        cx = gmsh_mesh.nodes_m[gmsh_mesh.tetrahedra, 0].mean(axis=1)
        cy = gmsh_mesh.nodes_m[gmsh_mesh.tetrahedra, 1].mean(axis=1)
        exact_stress = np.zeros((len(gmsh_mesh.tetrahedra), 6), dtype=np.float64)
        exact_stress[:, 0] = 0.5 * density_kg_m3 * (angular_velocity_rad_s ** 2) * (r_out ** 2 - cx ** 2)
        exact_stress[:, 1] = 0.5 * density_kg_m3 * (angular_velocity_rad_s ** 2) * (half_w ** 2 - cy ** 2)

        results.append(
            _compare_to_analytical(
                name="centrifugal_spinning_bar",
                level=level_name,
                mesh=bar,
                fem_disp_m=sim.fem_result.displacement_m,
                exact_disp_m=exact_disp,
                exact_disp_fn=exact_disp_fn,
                fem_stress_pa=sim.fem_result.element_stress_pa,
                exact_stress_pa=exact_stress,
                element_volumes_m3=sim.fem_result.element_volume_m3,
                free_dof_residual_n=sim.summary.free_dof_residual_n,
                independent_internal_force_residual_n=sim.summary.independent_internal_force_residual_n,
                relative_equilibrium_residual=sim.summary.relative_equilibrium_residual,
            )
        )

    rates: list[dict[str, Any]] = []
    for coarse, fine in zip(results[:-1], results[1:]):
        rates.append(
            {
                "pair": f"{coarse['mesh_level']}_to_{fine['mesh_level']}",
                "h_ratio": coarse["characteristic_h_m"] / fine["characteristic_h_m"],
                "displacement_l2_order": _convergence_rate(
                    coarse["displacement_relative_l2_error"],
                    fine["displacement_relative_l2_error"],
                    coarse["characteristic_h_m"],
                    fine["characteristic_h_m"],
                ),
                "displacement_continuous_l2_order": _convergence_rate(
                    coarse["displacement_continuous_relative_l2_error"],
                    fine["displacement_continuous_relative_l2_error"],
                    coarse["characteristic_h_m"],
                    fine["characteristic_h_m"],
                ),
                "stress_l2_order": _convergence_rate(
                    coarse["stress_relative_l2_error"],
                    fine["stress_relative_l2_error"],
                    coarse["characteristic_h_m"],
                    fine["characteristic_h_m"],
                ),
                "von_mises_l2_order": _convergence_rate(
                    coarse["von_mises_relative_l2_error"],
                    fine["von_mises_relative_l2_error"],
                    coarse["characteristic_h_m"],
                    fine["characteristic_h_m"],
                ),
            }
        )

    return {
        "benchmark": "centrifugal_spinning_bar",
        "gmsh_ascii_version_roundtrip": gmsh_version,
        "parameters": {
            "youngs_modulus_pa": youngs_modulus_pa,
            "poisson_ratio": 0.0,
            "density_kg_m3": density_kg_m3,
            "angular_velocity_rad_s": angular_velocity_rad_s,
            "r_inner_m": r_inner_m,
            "r_outer_m": r_out,
            "length_x_m": length_x_m,
            "width_y_m": width_y_m,
            "height_z_m": height_z_m,
        },
        "total_force_checks": force_checks,
        "levels": results,
        "observed_convergence_rates": rates,
    }


def run_pressure_validation_benchmarks(
    *,
    material: IsotropicMaterial,
    pressure_pa: float = 2.0e6,
    length_x_m: float = 0.08,
    width_y_m: float = 0.02,
    height_z_m: float = 0.02,
) -> dict[str, Any]:
    """Benchmark E: exact hydrostatic all-boundary pressure and one-sided compression."""
    bar = generate_structured_bar_tet_mesh(length_x_m, width_y_m, height_z_m, 4, 2, 2)
    gmsh_mesh = parse_gmsh_bytes(
        serialize_bar_mesh_to_gmsh_ascii(bar, version="2.2"),
        allow_binary_v2=False,
        source_path="in_memory_pressure_validation.msh",
    )
    tol = 1e-12
    e_mod, nu = material.youngs_modulus_pa, material.poisson_ratio

    # E1: Uniform inward pressure on ALL exterior boundary faces (closed surface -> net F == 0).
    p_all = PressureLoadSpec(
        pressure_pa=pressure_pa,
        direction="inward_normal",
        face_selector="all_boundary",
        label="hydrostatic_all_boundary_benchmark",
    )
    _, p_all_meta = assemble_pressure_nodal_forces(gmsh_mesh.nodes_m, gmsh_mesh.tetrahedra, p_all)

    fixed_hydro: dict[int, float] = {}
    fixed_hydro.update(
        build_plane_fixed_dofs(gmsh_mesh.nodes_m, axis=0, coordinate_m=0.0, tolerance_m=tol, dof_axes=(0,))
    )
    fixed_hydro.update(
        build_plane_fixed_dofs(gmsh_mesh.nodes_m, axis=1, coordinate_m=0.0, tolerance_m=tol, dof_axes=(1,))
    )
    fixed_hydro.update(
        build_plane_fixed_dofs(gmsh_mesh.nodes_m, axis=2, coordinate_m=0.0, tolerance_m=tol, dof_axes=(2,))
    )
    sim_hydro = solve_thermoelastic_mesh(
        gmsh_mesh,
        material=material,
        temperature_k=300.0,
        reference_temperature_k=300.0,
        fixed_dofs=fixed_hydro,
        pressure_load=p_all,
        material_label="synthetic_analytical_benchmark_material",
        boundary_condition_label="symmetry_rollers_x0_y0_z0",
        thermal_case_label="isothermal_300K",
        load_case_name="hydrostatic_pressure_patch_test",
    )

    hydro_strain = -pressure_pa * (1.0 - 2.0 * nu) / e_mod

    def exact_hydro_u(pts: NDArray[np.float64]) -> NDArray[np.float64]:
        return hydro_strain * pts

    exact_hydro_stress = np.zeros((len(gmsh_mesh.tetrahedra), 6), dtype=np.float64)
    exact_hydro_stress[:, :3] = -pressure_pa
    hydro_cmp = _compare_to_analytical(
        name="hydrostatic_all_boundary_pressure",
        level="single",
        mesh=bar,
        fem_disp_m=sim_hydro.fem_result.displacement_m,
        exact_disp_m=exact_hydro_u(gmsh_mesh.nodes_m),
        exact_disp_fn=exact_hydro_u,
        fem_stress_pa=sim_hydro.fem_result.element_stress_pa,
        exact_stress_pa=exact_hydro_stress,
        element_volumes_m3=sim_hydro.fem_result.element_volume_m3,
        free_dof_residual_n=sim_hydro.summary.free_dof_residual_n,
        independent_internal_force_residual_n=sim_hydro.summary.independent_internal_force_residual_n,
        relative_equilibrium_residual=sim_hydro.summary.relative_equilibrium_residual,
    )
    hydro_cmp["closed_surface_net_force_n"] = float(p_all_meta["net_force_magnitude_n"])
    hydro_cmp["closed_surface_force_balance_rel"] = float(
        p_all_meta["net_force_magnitude_n"] / max(p_all_meta["sum_abs_face_force_n"], 1e-30)
    )
    hydro_cmp["divergence_theorem_volume_rel_error"] = float(
        p_all_meta["divergence_theorem_volume_rel_error"]
    )
    hydro_cmp["max_von_mises_pa"] = sim_hydro.summary.max_von_mises_pa

    # E2: Uniform inward pressure on x == L face only -> exact uniaxial compression sigma_xx = -p.
    p_end = PressureLoadSpec(
        pressure_pa=pressure_pa,
        direction="inward_normal",
        face_selector="coordinate_band",
        coord_axis=0,
        coord_min_m=length_x_m - 1e-6,
        coord_max_m=length_x_m + 1e-6,
        label="end_face_compression_benchmark",
    )
    _, p_end_meta = assemble_pressure_nodal_forces(gmsh_mesh.nodes_m, gmsh_mesh.tetrahedra, p_end)
    sim_end = solve_thermoelastic_mesh(
        gmsh_mesh,
        material=material,
        temperature_k=300.0,
        reference_temperature_k=300.0,
        fixed_dofs=fixed_hydro,
        pressure_load=p_end,
        material_label="synthetic_analytical_benchmark_material",
        boundary_condition_label="symmetry_rollers_x0_y0_z0",
        thermal_case_label="isothermal_300K",
        load_case_name="one_sided_pressure_compression",
    )

    def exact_comp_u(pts: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.column_stack(
            [
                (-pressure_pa / e_mod) * pts[:, 0],
                (nu * pressure_pa / e_mod) * pts[:, 1],
                (nu * pressure_pa / e_mod) * pts[:, 2],
            ]
        )

    exact_comp_stress = np.zeros((len(gmsh_mesh.tetrahedra), 6), dtype=np.float64)
    exact_comp_stress[:, 0] = -pressure_pa
    comp_cmp = _compare_to_analytical(
        name="one_sided_face_pressure_compression",
        level="single",
        mesh=bar,
        fem_disp_m=sim_end.fem_result.displacement_m,
        exact_disp_m=exact_comp_u(gmsh_mesh.nodes_m),
        exact_disp_fn=exact_comp_u,
        fem_stress_pa=sim_end.fem_result.element_stress_pa,
        exact_stress_pa=exact_comp_stress,
        element_volumes_m3=sim_end.fem_result.element_volume_m3,
        free_dof_residual_n=sim_end.summary.free_dof_residual_n,
        independent_internal_force_residual_n=sim_end.summary.independent_internal_force_residual_n,
        relative_equilibrium_residual=sim_end.summary.relative_equilibrium_residual,
    )
    exact_end_fx = -pressure_pa * width_y_m * height_z_m
    comp_cmp["exact_net_fx_n"] = float(exact_end_fx)
    comp_cmp["assembled_net_fx_n"] = float(p_end_meta["net_force_vector_n"][0])
    comp_cmp["net_force_rel_error"] = float(
        abs(p_end_meta["net_force_vector_n"][0] - exact_end_fx) / max(abs(exact_end_fx), 1e-30)
    )
    comp_cmp["internal_faces_loaded"] = int(p_end_meta["internal_faces_loaded"])

    return {
        "hydrostatic_all_boundary": hydro_cmp,
        "one_sided_end_compression": comp_cmp,
    }


def run_temperature_dependent_material_benchmark() -> dict[str, Any]:
    """Benchmark F: exact T-dependent isotropic constitutive & free-expansion checks.

    Uses a synthetic linear table (NOT René 150 or MA754 data) where both exact
    integral thermal strain ``int alpha(tau) dtau`` and exact constrained
    hydrostatic stress ``-E(T)/(1-2 nu(T)) * eps_th(T)`` are known in closed form.
    """
    mat = TemperatureDependentIsotropicMaterial(
        temperatures_k=np.array([300.0, 700.0, 1100.0]),
        youngs_modulus_pa=np.array([210.0e9, 180.0e9, 150.0e9]),
        poisson_ratio=np.array([0.28, 0.30, 0.32]),
        thermal_expansion_per_k=np.array([10.0e-6, 14.0e-6, 18.0e-6]),
        density_kg_m3=np.array([8200.0, 8100.0, 8000.0]),
        name="synthetic_t_dependent_verification_table",
        provenance="SYNTHETIC_ANALYTICAL_TEST_TABLE_NOT_NASA_ALLOY",
        is_validated_alloy_data=False,
    )
    bar = generate_structured_bar_tet_mesh(0.05, 0.02, 0.02, 2, 1, 1)
    gmsh_mesh = parse_gmsh_bytes(
        serialize_bar_mesh_to_gmsh_ascii(bar, version="2.2"),
        allow_binary_v2=False,
        source_path="in_memory_t_dep_benchmark.msh",
    )
    t_ref = 300.0
    t_eval = 900.0  # Midpoint between 700 and 1100 K -> exact values known by hand.

    # Analytical exact values at T = 900 K:
    e_exact = 165.0e9
    nu_exact = 0.31
    rho_exact = 8050.0
    # int_300^700 (10e-6..14e-6) = 12e-6 * 400 = 4.8e-3
    # int_700^900 (14e-6..16e-6) = 15e-6 * 200 = 3.0e-3 -> total = 7.8e-3
    eps_th_exact = 7.8e-3
    sig_constrained_exact = -e_exact * eps_th_exact / (1.0 - 2.0 * nu_exact)

    fixed_all = {dof: 0.0 for dof in range(3 * len(gmsh_mesh.nodes_m))}
    sim_constrained = solve_thermoelastic_mesh(
        gmsh_mesh,
        material=mat,
        temperature_k=t_eval,
        reference_temperature_k=t_ref,
        fixed_dofs=fixed_all,
        material_label="synthetic_t_dependent_verification_table",
        boundary_condition_label="fully_constrained_all_dofs",
        thermal_case_label="uniform_900K_ref_300K",
        load_case_name="t_dependent_constrained_heating",
    )
    s_fem = sim_constrained.fem_result.element_stress_pa
    normal_err = float(np.abs(s_fem[:, :3] - sig_constrained_exact).max())
    shear_err = float(np.abs(s_fem[:, 3:]).max())

    # Unconstrained uniform heating at 900 K via 3 non-collinear anchor nodes.
    p0 = gmsh_mesh.nodes_m[0]
    n1 = int(np.argmax(np.linalg.norm(gmsh_mesh.nodes_m - p0, axis=1)))
    e1 = (gmsh_mesh.nodes_m[n1] - p0) / np.linalg.norm(gmsh_mesh.nodes_m[n1] - p0)
    n2 = int(np.argmax(np.linalg.norm(np.cross(gmsh_mesh.nodes_m - p0, e1), axis=1)))
    fixed_free = {
        3 * idx + ax: float(eps_th_exact * (gmsh_mesh.nodes_m[idx, ax] - p0[ax]))
        for idx in (0, n1, n2)
        for ax in (0, 1, 2)
    }
    sim_free = solve_thermoelastic_mesh(
        gmsh_mesh,
        material=mat,
        temperature_k=t_eval,
        reference_temperature_k=t_ref,
        fixed_dofs=fixed_free,
        material_label="synthetic_t_dependent_verification_table",
        boundary_condition_label="exact_free_expansion_3_node_anchor",
        thermal_case_label="uniform_900K_ref_300K",
        load_case_name="t_dependent_free_expansion",
    )
    exact_free_disp = eps_th_exact * (gmsh_mesh.nodes_m - p0)
    free_disp_err = float(np.linalg.norm(sim_free.fem_result.displacement_m - exact_free_disp, axis=1).max())

    return {
        "T_ref_k": t_ref,
        "T_eval_k": t_eval,
        "exact_E_pa": e_exact,
        "interpolated_E_pa": float(mat.evaluate(t_eval).youngs_modulus_pa),
        "exact_nu": nu_exact,
        "interpolated_nu": float(mat.evaluate(t_eval).poisson_ratio),
        "exact_rho_kg_m3": rho_exact,
        "interpolated_rho_kg_m3": float(mat.density_at(t_eval)),
        "exact_integrated_thermal_strain": eps_th_exact,
        "computed_integrated_thermal_strain": float(mat.integrated_thermal_strain_scalar(t_eval, t_ref)),
        "exact_constrained_stress_pa": sig_constrained_exact,
        "constrained_max_normal_stress_error_pa": normal_err,
        "constrained_relative_stress_error": normal_err / abs(sig_constrained_exact),
        "constrained_max_shear_stress_pa": shear_err,
        "constrained_max_von_mises_pa": sim_constrained.summary.max_von_mises_pa,
        "free_expansion_max_disp_error_m": free_disp_err,
        "free_expansion_max_von_mises_pa": sim_free.summary.max_von_mises_pa,
        "free_expansion_rel_eq_residual": sim_free.summary.relative_equilibrium_residual,
    }
