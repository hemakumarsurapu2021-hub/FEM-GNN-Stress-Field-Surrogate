# Dataset Generation (MATLAB + Gmsh)

MATLAB code that generates the FEM datasets used to train the GNN models in this repository.

It is built on the Q4 FEM solver from my [FEM-Stress-Concentration-Pipeline](https://github.com/hemakumarsurapu2021-hub/FEM-Stress-Concentration-Pipeline). That solver was extended with random sampling of geometry, material and loading, general (normal + shear) edge traction, and export of every case as graph data (nodes, edges, features, nodal results).

---

## Problem

Quarter model of a plate with an elliptical hole, plane stress, 4-node quadrilateral (Q4) elements.

```text
  y
  ▲
H ┌──────────────────────┐
  │                      │
  │                      │ ◄── traction (tx, ty) on the right edge x = W
  │                      │      tx: normal, ty: tangential (shear)
b ┤╮                     │
  │ ╲                    │
  │  │  ellipse a × b    │
  └──┴───────────────────┘──► x
  0  a                   W

  left edge  (x = 0): ux = 0   (symmetry)
  bottom edge (y = 0): uy = 0   (symmetry)
```

## Sampled parameters

Every case draws new values, uniformly within these ranges (`sampleDatasetParameters.m`):

| Parameter | Symbol | Range | Unit |
|---|---|---|---|
| Ellipse semi-axis in x | `a` | 20 – 35 | mm |
| Ellipse semi-axis in y | `b` | 35 – 60 | mm |
| Plate width | `W` | 200 – 300 | mm |
| Plate height | `H` | 200 – 300 | mm |
| Young's modulus | `E` | 50,000 – 210,000 | MPa |
| Poisson's ratio | `ν` | 0.25 – 0.40 | – |
| Thickness | `t` | 3 – 8 | mm |
| Normal traction | `tx` | 5 – 20 | MPa |
| Shear traction | `ty` | 0 – 15 | MPa |
| Far-field element size | `lc` | fine 2 – 6, medium 6 – 12, coarse 12 – 20 | mm |

Gmsh refines the mesh near the hole down to `lc/5` (`Elliptical_Hole_quad.geo`). The three datasets in this project differ **only** in the `lc` range.

---

## Requirements

- MATLAB R2020a or newer (`writetable` with `WriteMode`, `writematrix`); no toolboxes needed
- [Gmsh](https://gmsh.info/) 4.x (tested with 4.15.2)

---

## How To Run

1. Open MATLAB and set the current folder to `dataset_generation/`.
2. In `generateFEMDataset.m`, set:
   - `cfg.gmshPath`: path to your Gmsh executable
   - `cfg.numCases`: number of cases
   - `cfg.outputRoot`: e.g. `../data/medium_mesh`
   - `cfg.seed`: random seed
3. In `sampleDatasetParameters.m`, set the `lc` range for the mesh resolution you want.
4. Run:

```matlab
generateFEMDataset
```

Every case prints its parameters, a timing summary and `CASE SUCCESSFUL` or `CASE FAILED`. A failed case is skipped and the run continues, so case numbers can have gaps. The Python side also checks every case and excludes broken ones (`reports/invalid_cases.csv`).

**To create the same geometries at several mesh resolutions**, run the generator once per `lc` range with the **same** `cfg.seed` and a different `cfg.outputRoot`. Each case draws the same number of random numbers, so `case_000001` then has identical geometry, material and loads on every mesh; only the mesh changes.

---

## What Happens For Each Case

`runDatasetCase.m` runs these steps:

| Step | Function | What it does |
|---|---|---|
| 1 | `modifyGeoParameters.m` | Writes a case `.geo` file from the template with the sampled `a, b, W, H, lc` |
| 2 | `runGmsh.m` | Calls Gmsh to mesh it (2D, quad-dominant, `.msh` v2 format) |
| 3 | `meshParserQ4.m` | Reads node coordinates and Q4 connectivity from the `.msh` file |
| 4 | `solveFEM_Q4_QuarterPlate.m` | Assembles K (`assembleGlobalStiffnessQ4.m`, `Q4elementStiffness.m`), applies consistent traction loads and symmetry BCs, solves KU = F |
| 5 | `computeStressQ4.m` | Stresses and strains at 2×2 Gauss points, averaged to the nodes |
| 6 | `computeHoopStressEllipseQ4.m`, `countElemsOnEllipse.m` | Hoop stress along the hole edge, number of elements at the hole |
| 7 | `saveFieldData.m` | Writes nodal fields and graph CSV files |
| 8 | `appendDatasetRow.m` | Appends one row of scalar results to `fem_dataset.csv` |

Helper: `ensureDir.m` creates folders.

---

## Output

```text
<outputRoot>/
    fem_dataset.csv            one row per case: parameters, nNodes, nElements,
                               max hoop stress, max von Mises, max displacement, runtimes
    fields/
        case_000001/
        case_000002/
        ...
```

Files in every case folder (no header rows):

| File | Shape | Content | Used by the GNN |
|---|---|---|---|
| `node_features.csv` | [N, 9] | `x, y, E, ν, t, tx, ty, BCx, BCy` | Yes (input) |
| `coordinates.csv` | [N, 2] | Node coordinates | Yes (plots) |
| `edge_index.csv` | [E, 2] | Mesh edges in both directions, 1-based node numbers | Yes |
| `edge_features.csv` | [E, 3] | `dx, dy, length` of every edge | Yes (input) |
| `Ux.csv`, `Uy.csv` | [N] | Nodal displacements (mm) | Yes (target) |
| `sigma_xx.csv`, `sigma_yy.csv`, `tau_xy.csv` | [N] | Nodal stresses (MPa) | Yes (target) |
| `von_mises.csv` | [N] | Von Mises stress from the nodal stresses (MPa) | Yes (target) |
| `elements.csv` | [nElem, 4] | Q4 connectivity | No |
| `epsilon_xx.csv`, `epsilon_yy.csv`, `epsilon_xy.csv` | [N] | Nodal strains | No |
| `results.mat` | – | All FEM data incl. K, F, Gauss-point stresses, hoop stress | No |
| `case_XXXXXX.geo`, `.msh` | – | Geometry and mesh | No |
| `runtime.txt` | – | Mesh / solve / post-processing time | No |

`BCx = 1` marks nodes on the left edge (x = 0), `BCy = 1` nodes on the bottom edge (y = 0).

`results.mat` stores the global stiffness matrix, so it is the largest file per case. Remove it from the `save` call in `runDatasetCase.m` if disk space matters for large runs.

---

## Modelling Notes

- **Nodal stresses are averaged.** Stresses are computed at the 4 Gauss points, averaged per element, then averaged over all elements sharing a node. This smooths stress peaks, more on coarse meshes, so the stress at the hole edge is under-estimated on coarse meshes.
- **Shear traction and symmetry BCs.** With `ty ≠ 0`, the quarter model no longer represents a uniformly loaded full plate: mirrored across the symmetry line y = 0, the shear traction changes sign. At the bottom-right corner the traction `ty` acts on a node that is held at `uy = 0`, which produces a local stress peak there. The result is a valid boundary-value problem for training a surrogate, but not a classical stress-concentration benchmark.
- **Analytical reference.** `SCF` and `analyticalHoopStress` in `fem_dataset.csv` are only computed for `ty = 0` (pure uniaxial tension, σ_max = tx (1 + 2b/a)). Because `ty` is sampled continuously, they are `NaN` for practically every case.
- **Quad-only mesh.** `meshParserQ4.m` keeps only quadrilateral elements, so it assumes Gmsh returns a fully recombined quad mesh (`Mesh.RecombineAll = 1`).
