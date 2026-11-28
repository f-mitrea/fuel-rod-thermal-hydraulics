import os

import numpy as np
import vtk
from vtk.util import numpy_support


def read_vtk_array(filename, name):
    reader = vtk.vtkStructuredGridReader()
    reader.SetFileName(filename)
    reader.ReadAllScalarsOn()
    reader.ReadAllVectorsOn()
    reader.Update()
    return numpy_support.vtk_to_numpy(reader.GetOutput().GetPointData().GetArray(name))


def read_restart(folder, step, nr, nz, nr_pellet, nr_clad):
    fields_file = os.path.join(folder, f"fields_{step:06d}.vtk")
    rod_file = os.path.join(folder, f"rod_{step:06d}.vtk")

    theta_in = read_vtk_array(fields_file, "theta")
    velocity = read_vtk_array(fields_file, "velocity")
    T_in = read_vtk_array(rod_file, "temperature")

    nr_rod = nr_pellet + nr_clad

    theta = np.zeros((nr + 2, nz + 2))
    u_r = np.zeros((nr + 2, nz + 2))
    u_z = np.zeros((nr + 2, nz + 2))
    T_pellet = np.zeros((nr_pellet + 2, nz + 2))
    T_clad = np.zeros((nr_clad + 2, nz + 2))

    for j in range(1, nz + 1):
        for i in range(1, nr + 1):
            p = (j - 1) * nr + (i - 1)
            theta[i, j] = theta_in[p]

    for j in range(1, nz + 1):
        for i in range(1, nr):
            p = (j - 1) * nr + (i - 1)
            u_r[i, j] = 2 * velocity[p, 0] - u_r[i - 1, j]

    for i in range(1, nr + 1):
        for j in range(1, nz):
            p = (j - 1) * nr + (i - 1)
            u_z[i, j] = 2 * velocity[p, 1] - u_z[i, j - 1]

    for j in range(1, nz + 1):
        for i in range(1, nr_pellet + 1):
            p = (j - 1) * nr_rod + (i - 1)
            T_pellet[i, j] = T_in[p]
        for i in range(1, nr_clad + 1):
            p = (j - 1) * nr_rod + (nr_pellet + i - 1)
            T_clad[i, j] = T_in[p]

    return theta, u_r, u_z, T_pellet, T_clad