# Stage 5 — Thermoelastic Stress & Deformation Modelling

## Objective

Establish a defensible path from a temperature field to blade deformation and
stress. Stage 5 builds on the Stage 4 solid thermal work, but does not assume
that an analytical or illustrative benchmark is validation against real turbine
operating measurements.

## Implemented in this initial Stage 5 commit

- A 3D isotropic, small-strain linear-elastic constitutive matrix.
- Isotropic thermal strain from supplied temperature and reference temperature.
- Stress calculation from supplied total strain and temperature.
- Von Mises stress calculation.
- Input validation and SI-oriented property names (Pa, K, per K).
- Unit tests for stiffness symmetry/positive definiteness, free thermal
  expansion, constrained heating, von Mises stress and invalid inputs.

## Governing relations

For isotropic linear elasticity:

\[
\boldsymbol{\sigma}
= \mathbf{C} : (\boldsymbol{\epsilon}
- \boldsymbol{\epsilon}_{th})
\]

with isotropic thermal strain:

\[
\boldsymbol{\epsilon}_{th}
= \alpha (T-T_{ref})\mathbf{I}
\]

The implementation uses engineering-Voigt order
[xx, yy, zz, xy, yz, xz], with engineering shear strains.

## What this implementation does not claim

This is a constitutive calculation foundation, **not a structural FEM solver**.
It does not calculate displacement from geometry, solve equilibrium, apply
mechanical constraints, model centrifugal loading, or establish a real blade
stress field. The user must supply a physically consistent strain field and
temperature field. A zero-strain input is a fully constrained constitutive
test case only; it is not a claim about actual blade support conditions.

The NASA EEE surface dataset does not provide validated blade-alloy mechanical
properties or structural boundary conditions. No material constants are
hard-coded as project defaults. Values in unit tests are synthetic fixtures
only and must not be reused as turbine material data.

## Next implementation steps

1. Select a traceable blade alloy and record sources, temperature ranges and
   units for Young's modulus, Poisson's ratio and thermal expansion.
2. Define and justify the reference temperature and mechanical constraints.
3. Connect Stage 4 solid temperature fields only after provenance and
   coordinate mapping are verified.
4. Add a conformal solid-mesh structural discretization and solve
   \(\nabla\cdot\boldsymbol{\sigma}+\mathbf{b}=0\) with explicit loads
   and constraints.
5. Add centrifugal body force, thermal loading and mesh-convergence checks.
6. Validate against an independent FEM/reference solution before exposing
   stress/deformation as validated turbine predictions.
7. Add API/dashboard outputs only after the structural solver and validation
   gates are met.

## Acceptance gates

- Material properties have authoritative provenance and valid temperature ranges.
- Mesh, coordinate mapping, units and reference temperature are checked.
- Boundary conditions and loads are mechanically defensible.
- Solver equilibrium and mesh convergence are demonstrated.
- Results are compared with an independent reference.
- Dashboard labels distinguish computed, illustrative and validated quantities.

Until these gates pass, stress and deformation outputs must be labelled
experimental or unavailable rather than real-turbine validated results.
