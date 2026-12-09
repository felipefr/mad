#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Dec  8 17:50:10 2026

@author: frocha
"""

#!/usr/bin/env python3
from heat import transform_to_2d_field, get_grid
import numpy as np
import matplotlib.pyplot as plt


def PCA_eig(X, n_components=5):

    # Reshape: (number of simulations, spatial points)
    Ns, m = X.shape

    # Center the data
    X_mean = np.mean(X, axis=0)
    X_centered = X - X_mean

    # Covariance matrix (snapshot method)
    C = X_centered @ X_centered.T / Ns

    # Eigenvalue decomposition
    eigenvalues, eigenvectors = np.linalg.eigh(C)

    # Sort eigenvalues
    idx = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[idx]
    eigenvectors = eigenvectors[:, idx]

    # Keep first principal components
    eigenvalues = eigenvalues[:n_components]
    eigenvectors = eigenvectors[:, :n_components]

    # Calculate spatial modes
    modes = X_centered.T @ eigenvectors
    modes /= np.sqrt(Ns * eigenvalues)

    # PCA coefficients
    scores = X_centered @ modes

    # Explained variance
    variance = eigenvalues / np.sum(np.linalg.eigvalsh(C))

    return modes, scores, variance


def PCA_SVD(X, n_components=5):

    # Reshape simulation results
    Ns, m = X.shape
    
    # Center the data
    X_mean = np.mean(X, axis=0)
    X_centered = X - X_mean

    # Singular Value Decomposition
    U, S, Vt = np.linalg.svd(X_centered)

    print(U.shape, S.shape, Vt.shape)
    # Principal modes
    modes = Vt.T[:,:n_components]
    scores = X_centered @ modes
    variance = S[:n_components]**2 / np.sum(S**2)
    
    return modes, scores, variance
# Nombre d'échantillons souhaités
Ns = 100

samples = np.loadtxt("parameters1.txt")
data = np.loadtxt("temperature1.txt")


modes, scores, variance = PCA_SVD(data, 5)

plt.figure(1)
plt.plot(scores[:,0], scores[:,1], 'o')
plt.show()

plt.figure(2)
plt.imshow(transform_to_2d_field(data[0,:]))