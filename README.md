# Fuel Rod Thermal-Hydraulics

A Python solver for a nuclear fuel rod cooled by natural convection. The rod (UO₂ pellet and cladding) and the surrounding coolant are modelled in two dimensions, axisymmetric in (r, z), and advanced in time together. They exchange temperature and heat flux at every time step.

*Fluid dynamics project (3 ECTS) at DIAEE, Sapienza University of Rome, under the supervision of my Fluid Dynamics lecturer (October 2026 – present).*

## Highlights

- **Conjugate heat transfer**: transient conduction in a two-material rod, two-way coupled to the coolant at every time step
- **Natural convection**: incompressible Navier–Stokes with the Boussinesq approximation, solved with **Chorin's projection method**
- **Finite differences on a staggered grid**, explicit time integration, ghost cells for the boundary conditions
- **Shared-memory parallelism**: loops compiled with **Numba** and run with the **OpenMP** threading layer
- **Checkpoint/restart** from the VTK output, so long runs can be split into several shorter ones
- Output for **ParaView**

## Results: reactor start-up

At *t* = 0 the rod and the coolant are at a uniform 560 K; heat generation in the pellet is then switched on. The run covers 200,000 time steps on a 32 × 32 coolant grid, about 126 s of physical time, until steady state.

| Initial condition (iteration 0) | Steady state (iteration 200,000, *t* ≈ 126 s) |
|:---:|:---:|
| ![Uniform initial temperature at iteration 0](docs/figures/temperature_000000.png) | ![Steady-state temperature and velocity at iteration 200,000](docs/figures/temperature_200000.png) |

*Each figure shows a meridional (r, z) section: the fuel rod on the left, with its axis at the left edge, and the coolant on the right. Colour: dimensionless temperature θ, from blue (cold) to red (hot). Arrows: coolant velocity. At steady state the rod is at or above the top of the colour range.*

At steady state the coolant forms a single recirculation cell. It rises along the hot cladding, crosses the top of the cavity, and sinks along the cold outer wall. The thermal boundary layer on the cladding thickens towards the top.

| Quantity at iteration 200,000 | Value |
|---|---|
| Mean heat flux from the cladding into the coolant | 4765 W/m² |
| Heat flux generated in the pellet (analytical) | 4783 W/m² |
| Ratio | 99.6 % |
| Maximum pellet temperature | 580.4 K |

Almost all of the heat generated in the pellet leaves through the cladding into the coolant, which confirms that the run has reached steady state.

## Physical model

### Fuel rod (dimensional, SI units)

Transient heat conduction in the pellet (with a uniform volumetric source *q‴*) and in the cladding (without one):

```math
\rho c\,\frac{\partial T}{\partial t} = k\left[\frac{1}{r}\frac{\partial}{\partial r}\left(r\,\frac{\partial T}{\partial r}\right) + \frac{\partial^2 T}{\partial z^2}\right] + q'''
```

At the pellet–cladding interface, the heat flux comes from the two half-cell thermal resistances in series, $R = \Delta r_p/(2k_p) + \Delta r_c/(2k_c)$.

### Coolant (dimensionless)

Incompressible flow with the Boussinesq approximation, in the annular cavity between the cladding and the outer wall:

```math
\nabla\cdot\mathbf{u} = 0, \qquad
\frac{\partial \mathbf{u}}{\partial t} + \nabla\cdot(\mathbf{u}\mathbf{u}) = -\nabla p + \frac{1}{Re}\nabla^2\mathbf{u} + \frac{Gr}{Re^2}\,\theta\,\mathbf{e}_z, \qquad
\frac{\partial \theta}{\partial t} + \nabla\cdot(\mathbf{u}\,\theta) = \frac{1}{Re\,Pr}\nabla^2\theta
```

The operators are written in cylindrical coordinates, including the $-u_r/r^2$ term in the radial momentum equation.

### Reference scales

The scales follow from the heat flux that the pellet delivers to the cladding surface:

| Scale | Definition | Value |
|---|---|---|
| Wall heat flux | $q_w = q''' R_p^2 / (2 R_c)$ | 4783 W/m² |
| Length | $\ell_0 = R_{out} - R_c$ (cavity gap) | 4.6 mm |
| Temperature difference | $\Delta T = q_w \ell_0 / k_f$ | 36.7 K |
| Velocity | $u_0 = \sqrt{g \beta \Delta T \ell_0}$ (buoyancy) | 18.2 mm/s |
| Time | $\ell_0 / u_0$ | 0.253 s |

so that $T = T_\infty + \Delta T\,\theta$ and, with this choice of velocity scale, $Gr/Re^2 = 1$.

### Coupling at the cladding surface

At every time step:

1. the coolant takes its wall temperature from the outermost cladding cell, $\theta_w = (T_{clad} - T_\infty)/\Delta T$;
2. the cladding receives the heat flux that the coolant conducts away from the wall, $q = 2 k_f \Delta T\,(\theta_w - \theta_1)/(\ell_0\,\Delta r)$.

This assumes that the cladding conducts heat much better than the coolant ($k_{clad} \gg k_f$).

### Boundary conditions

| Boundary | Temperature | Velocity |
|---|---|---|
| Rod axis (*r* = 0) | symmetry | – |
| Pellet–cladding interface | continuous heat flux | – |
| Cladding surface | coupled to the coolant (see above) | no slip |
| Outer wall | fixed, *T* = 560 K | no slip |
| Top and bottom | adiabatic (rod and coolant) | no slip |

## Numerical method

| Aspect | Choice |
|---|---|
| Spatial discretisation | Second-order finite differences on a staggered (MAC) grid: temperature and pressure at cell centres, velocities on cell faces |
| Time integration | Explicit Euler, the same time step for the rod and the coolant |
| Pressure–velocity coupling | Chorin's projection: predictor → pressure Poisson equation → velocity correction |
| Poisson solver | Gauss–Seidel with a five-point stencil, warm-started from the previous time step |
| Boundary conditions | Ghost cells |
| Parallelism | `@njit(parallel=True)` with `prange` on the outer loop of each finite-difference kernel; the Gauss–Seidel sweep stays serial because every cell uses its freshly updated neighbours |

Order of operations in one time step: momentum predictor → wall temperature from the cladding → wall heat flux → coolant temperature → rod temperature → Poisson equation and projection.

## Parameters of the study case

| Parameter | Value |
|---|---|
| Pellet radius / cladding outer radius / cavity outer radius | 4.0 / 4.6 / 9.2 mm |
| Height of the domain | 4.6 mm |
| Volumetric heat source in the pellet | 2.75 MW/m³ |
| Thermal conductivity: UO₂ / cladding / coolant | 2.3 / 16 / 0.6 W/(m·K) |
| Volumetric heat capacity: UO₂ / cladding | 3.29 / 2.16 MJ/(m³·K) |
| Coolant temperature at the outer wall | 560 K |
| Prandtl / Grashof / Rayleigh / Reynolds number | 0.7 / 1.43 × 10⁴ / 1.0 × 10⁴ / 120 |
| Grid (radial × axial) | coolant 32 × 32, pellet 20 × 32, cladding 3 × 32 |
| Dimensionless time step | 0.0025 (6.3 × 10⁻⁴ s) |

These are model values chosen to study the coupled problem, not the operating conditions of a power reactor.

## Getting started

Requirements: Python 3 with NumPy, Numba and VTK.

```bash
git clone https://github.com/f-mitrea/fuel-rod-thermal-hydraulics.git
cd fuel-rod-thermal-hydraulics
pip install -r requirements.txt
python main.py
```

All physical and numerical parameters are set at the top of `main.py`. The run prints one line per time step, for example:

```
iteration 1000, time = 0.63 s, Poisson iterations = ..., max div u = ..., mean wall heat flux = ... W/m^2, max pellet temperature = ... K
```

Every `save_every` iterations (default 500) it writes two files to `output/`:

- `fields_XXXXXX.vtk`: coolant temperature `theta` and `velocity`
- `rod_XXXXXX.vtk`: rod temperature, both as `theta` and as `temperature` in K

### Long runs and restarts

By default the run stops at `nt = 30000`. To continue from a saved step, set in `main.py` for example

```python
restart_step = 30000
nt = 200000
```

and run `python main.py` again. The solver reads `fields_030000.vtk` and `rod_030000.vtk` and carries on as if it had never stopped. The run shown above was produced in three pieces this way (0 → 30,000 → 60,000 → 200,000).

> **Note:** with `restart_step = 0` the solver deletes the existing `.vtk` files in `output/` before starting.

### Visualisation in ParaView

1. Open both file series, `fields_..vtk` and `rod_..vtk`, and click **Apply**.
2. Switch to a 2D view and colour both by `theta`, with the same colour range.
3. Add a **Glyph** filter on `velocity` to show the flow.

There is a thin empty strip between the rod and the coolant: the data are stored at cell centres, so neither part reaches the shared wall.

## Repository structure

```
fuel-rod-thermal-hydraulics/
├── main.py              input data, reference scales, initial condition or restart
├── coolant/             coolant (dimensionless)
│   ├── grid.py          staggered grid
│   ├── boundary.py      ghost-cell boundary conditions for theta and velocity
│   ├── momentum.py      momentum predictor (convection, diffusion, buoyancy)
│   ├── temperature.py   energy equation
│   ├── poisson.py       Poisson matrix and Gauss–Seidel solver
│   ├── projection.py    divergence and velocity correction
│   ├── solver.py        time loop
│   └── output_vtk.py    coolant VTK output
├── rod/                 fuel rod (dimensional, SI)
│   ├── grid.py          radial grid
│   ├── boundary.py      axis, pellet–cladding interface, adiabatic ends
│   └── temperature.py   heat conduction
├── coupling/
│   ├── scales.py        wall heat flux, reference scales, dimensionless numbers
│   ├── interface.py     wall temperature and wall heat flux exchange
│   ├── output_vtk.py    rod VTK output
│   └── input_vtk.py     restart from VTK files
├── docs/figures/        figures used in this README
└── requirements.txt
```

## Limitations and future work

- Constant material properties; no gap conductance between pellet and cladding
- Explicit time integration, so the time step is limited by stability
- Serial Gauss–Seidel Poisson solver, which limits the parallel speed-up (a red–black ordering or SOR would help)
- To do: add the automated verification tests (analytical conduction profiles, energy balance, restart, natural-convection cavity benchmark) and a grid-convergence study
