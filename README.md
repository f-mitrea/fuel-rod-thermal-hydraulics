# Fuel Rod Thermal-Hydraulics

A Python solver for a heated nuclear fuel rod (UO₂ pellet and cladding) cooled by natural convection. The model is axisymmetric (r, z), time-dependent, and couples the rod and the coolant at every time step.

Applied physics project, carried out under the supervision of my Fluid Dynamics professor.

## Results

Reactor start-up: everything is initially at 560 K, then heat generation in the pellet is switched on. Grid 32 × 32 in the coolant, dimensionless time step 0.0025.

| Initial condition (iteration 0) | Steady state (iteration 200,000, about 126 s) |
|:---:|:---:|
| ![Uniform initial temperature at iteration 0](docs/figures/temperature_000000.png) | ![Steady-state temperature and velocity at iteration 200,000](docs/figures/temperature_200000.png) |

In each figure the fuel rod is on the left (axis at the left edge) and the coolant is on the right. Colours show the dimensionless temperature, from blue (cold) to red (hot); arrows show the coolant velocity. At steady state the whole rod is at or above the top of the colour range.

At iteration 200,000:

| Quantity | Value |
|---|---|
| Mean heat flux from the cladding to the coolant | 4765 W/m² (99.6 % of the 4783 W/m² generated in the pellet) |
| Maximum pellet temperature | 580.4 K |

The flow forms a recirculation cell: the coolant rises along the hot cladding and sinks along the cold outer wall.

## Model

**Fuel rod** (dimensional, SI units): transient heat conduction in the pellet and cladding, with a volumetric source in the pellet:

$$\rho c \,\frac{\partial T}{\partial t} = k \left[ \frac{1}{r}\frac{\partial}{\partial r}\left(r \frac{\partial T}{\partial r}\right) + \frac{\partial^2 T}{\partial z^2} \right] + q'''$$

**Coolant** (dimensionless): incompressible Navier–Stokes and energy equations with the Boussinesq approximation, in an annular cavity around the rod.

**Coupling:** the coolant takes its wall temperature from the outermost cladding cell; the cladding receives the resulting wall heat flux. This assumes that the cladding conducts heat much better than the coolant.

**Boundary conditions**

| Boundary | Temperature | Velocity |
|---|---|---|
| Rod axis | symmetry | – |
| Pellet–cladding interface | continuous heat flux (two thermal resistances in series) | – |
| Cladding surface | coupled to the coolant | no slip |
| Outer wall | fixed at 560 K | no slip |
| Top and bottom | adiabatic | no slip (coolant) |

## Numerical method

- Finite differences on a staggered grid
- Explicit Euler time integration
- Chorin's projection method for the pressure–velocity coupling
- Gauss–Seidel iterations for the Poisson equation
- Loops parallelised with Numba using the OpenMP threading layer (the Gauss–Seidel sweep remains serial)
- Restart from saved VTK files

## Parameters

| Parameter | Value |
|---|---|
| Pellet radius / cladding outer radius / cavity outer radius | 4.0 / 4.6 / 9.2 mm |
| Height | 4.6 mm |
| Volumetric heat source | 2.75 MW/m³ |
| Thermal conductivity: UO₂ / cladding / coolant | 2.3 / 16 / 0.6 W/(m K) |
| Prandtl / Rayleigh number | 0.7 / about 1.0 × 10⁴ |
| Grid (radial × axial) | coolant 32 × 32, pellet 20 × 32, cladding 3 × 32 |

These are model values for a study case, not the operating conditions of a real reactor.

## Getting started

```bash
git clone https://github.com/f-mitrea/fuel-rod-thermal-hydraulics.git
cd fuel-rod-thermal-hydraulics
pip install -r requirements.txt
python main.py
```

All settings are in `main.py`. Results are written to `output/` every 500 iterations: `fields_*.vtk` (coolant) and `rod_*.vtk` (rod).

**Restarting.** By default the run stops at iteration 30,000. To continue, set `restart_step = 30000` and a larger `nt`, then run again. Note that starting with `restart_step = 0` deletes the existing `.vtk` files in `output/`.

**Visualisation.** Open both file series in ParaView and colour them by `theta`, using the same colour range. Glyphs on `velocity` show the flow.

## Repository structure

```
main.py        input data and entry point
coolant/       grid, boundary conditions, momentum, temperature, Poisson, projection, time loop, VTK output
rod/           grid, boundary conditions, conduction
coupling/      reference scales, interface exchange, rod VTK output, restart
```

## Limitations and next steps

- Constant material properties
- Explicit time integration, so the time step is limited by stability
- Serial Poisson solver, which limits the parallel speed-up
- Verification tests and a grid comparison still to be added
