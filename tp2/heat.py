#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Dec  8 16:19:00 2026

@author: frocha
"""


import numpy as np
import matplotlib.pyplot as plt

def transform_to_2d_field(U):
    Nx = int(np.sqrt(len(U))) + 2
    Ny = Nx
    # Reconstruction de la solution 2D
    u2d = np.zeros((Nx, Ny))
    u2d[1:-1, 1:-1] = U.reshape(Nx-2, Ny-2)
    
    return u2d 

def get_grid(L,N):
    # Maillage
    x = np.linspace(0, L, N+2)
    y = np.linspace(0, L, N+2)
    X, Y = np.meshgrid(x, y)
    return X, Y 

# finite difference solver for stationary heat equation with exponential source
def solver_FDM(L, N, r, Fmax, x0, y0):
    h = L / (N + 1)
    
    X, Y = get_grid(L, N)
    # Source exponentielle
    F = Fmax*np.exp(-((X-x0)**2 + (Y-y0)**2)/r**2)
    
    # Matrice du système
    A = np.zeros((N*N, N*N))
    b = np.zeros(N*N)
    
    # Construction de la matrice
    for j in range(N):
        for i in range(N):
            k = j*N + i
            A[k, k] = 4
            if i > 0:
                A[k, k-1] = -1
    
            if i < N-1:
                A[k, k+1] = -1
    
            if j > 0:
                A[k, k-N] = -1
    
            if j < N-1:
                A[k, k+N] = -1
    
            b[k] = h**2 * F[j+1, i+1]
    
    # Résolution
    U = np.linalg.solve(A, b)
    
    return U

if __name__ == "__main__":
    # Paramètres
    N = 50
    r = 0.1
    Fmax = 1.0
    x0 = 0.5
    y0 = 0.5
    L = 1.0
    
    U = solver_FDM(L, N, r, Fmax, x0, y0)
    X, Y = get_grid(L, N)
    u = transform_to_2d_field(U)
    
    
    
    # Affichage de la solution
    fig = plt.figure(figsize=(12, 5))
    
    ax1 = fig.add_subplot(121, projection='3d')
    ax1.plot_surface(X, Y, u, cmap='viridis')
    ax1.set_title("Solution stationnaire u(x,y)")
    ax1.set_xlabel("x")
    ax1.set_ylabel("y")
    ax1.set_zlabel("u")
    
    ax2 = fig.add_subplot(122)
    cont = ax2.contourf(X, Y, u, levels=30, cmap='viridis')
    plt.colorbar(cont, ax=ax2)
    ax2.set_title("Lignes de niveau de u(x,y)")
    ax2.set_xlabel("x")
    ax2.set_ylabel("y")
    
    plt.tight_layout()
    plt.show()
