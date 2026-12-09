#!/usr/bin/env python3
from pca import PCA_SVD
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report



samples1 = np.loadtxt("samples.txt")
data1 = np.loadtxt("data_heat.txt")

samples2 = np.loadtxt("samples2.txt")
data2 = np.loadtxt("data_heat2.txt")

data = np.concatenate((data1, data2), axis = 0)
samples = np.concatenate((samples1, samples2), axis = 0)
flag = np.zeros(len(data), dtype = 'int')
flag[0:len(data1)] = 0
flag[len(data1):] = 1

ii = np.arange(len(data))
np.random.shuffle(ii)

data = data[ii, :]
flag = flag[ii]

np.savetxt("data_total.txt" , data)
np.savetxt("sample_total.txt", samples)
np.savetxt("flag_total.txt", flag)

modes, scores, variance = PCA_SVD(data, 50)

plt.figure(1)
plt.scatter(scores[:,0], scores[:,1], c = flag)
plt.show()

# Two PCA scores
X = scores[:, :50]*variance

# K-means clustering (3 clusters)
kmeans = KMeans(n_clusters=2, random_state=42, n_init=10    )
labels = kmeans.fit_predict(X)

# Plot clusters
plt.figure(2, figsize=(7, 5))

plt.scatter(X[:, 0], X[:, 1], c=labels, cmap='viridis')
plt.scatter(
    kmeans.cluster_centers_[:, 0],
    kmeans.cluster_centers_[:, 1],
    color='red', marker='X', s=200, label='Centroids'
)

plt.xlabel("PCA Score 1")
plt.ylabel("PCA Score 2")
plt.title("K-means clustering of PCA scores")
plt.legend()
plt.grid()
plt.show()


accuracy = accuracy_score(flag, labels)
cm = confusion_matrix(flag, labels)
print("Accuracy:", accuracy)
print("Confusion Matrix:\n", cm)

np.savetxt("modes.txt", modes)
np.savetxt("scores_pca.txt", scores)
np.savetxt("variance_pca.txt", variance)
