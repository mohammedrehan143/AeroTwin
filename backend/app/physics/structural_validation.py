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
from app.physics.structural_mechanics import IsotropicMaterial, von_mises_stress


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
