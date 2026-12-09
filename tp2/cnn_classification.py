#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Dec  8 21:20:54 2026

@author: frocha
"""

import numpy as np
from heat import transform_to_2d_field
import torch
import torch.nn as nn
import torch.optim as optim

# Load data
data = np.loadtxt("data_total.txt")
labels = np.loadtxt("flag_total.txt")


data_ext = np.array( [transform_to_2d_field(u) for u in data] )
Nx, Ny = data_ext.shape[1], data_ext.shape[2]

# Le facteur 1000 ajouté juste pour améliorer l'échelle des valeurs
X = torch.tensor(data_ext.reshape(-1, 1, Nx, Ny)*1000 , dtype=torch.float32)

# Labels: (N, 1)
y = torch.tensor(labels.reshape(-1, 1), dtype=torch.float32)


class SimpleCNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.conv = nn.Conv2d(1, 8, kernel_size=4, padding=1)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool2d(2)

        self.fc = nn.Linear(8 * 10 * 10, 1)

    def forward(self, x):
        x = self.pool(self.relu(self.conv(x)))
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x

model = SimpleCNN()


criterion = nn.BCEWithLogitsLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

for epoch in range(100):

    model.train()

    outputs = model(X)
    loss = criterion(outputs, y)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if (epoch + 1) % 10 == 0:
        print(f"Epoch {epoch+1}, Loss: {loss.item():.4f}")
        
        
model.eval()

with torch.no_grad():
    outputs = model(X)
    probabilities = torch.sigmoid(outputs)
    predictions = (probabilities >= 0.5).float()

accuracy = (predictions == y).float().mean()

print("Accuracy:", accuracy.item())