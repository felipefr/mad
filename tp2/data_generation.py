#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Dec  8 16:33:23 2026

@author: frocha
"""

from heat import solver_FDM
import numpy as np
import matplotlib.pyplot as plt

# Nombre d'échantillons souhaités
Ns = 100

np.random.seed(78)
# Intervalles des 4 paramètres
ranges = [
    (0.1, 0.2),       # rayon 
    (1., 2.),        # Fmax
    (0.3, 0.7),    # x0
    (0.3, 0.7)        # y0
]


# Échantillonnage aléatoire uniforme
samples = np.zeros((Ns, 4))

for i in range(4):
    a, b = ranges[i]
    samples[:, i] = np.random.uniform(a, b, Ns)


N = 20
L = 1.0

data = np.zeros((Ns, N*N))

for i in range(Ns):
    print('simulation cas ', i)
    r, Fmax, x0, y0 = samples[i,:]
    data[i,:] = solver_FDM(L, N, r, Fmax, x0, y0)

np.savetxt("parameters1.txt", samples)    
np.savetxt("temperature1.txt", data)