import numpy as np

cov_matrix = np.array([[4, 2],
                       [2, 3]])

eigenvalues, eigenvectors = np.linalg.eig(cov_matrix)

idx = np.argsort(eigenvalues)[::-1]
eigenvalues = eigenvalues[idx]
eigenvectors = eigenvectors[:, idx]

variance_explained = eigenvalues / np.sum(eigenvalues)
cumulative_variance = np.cumsum(variance_explained)

threshold = 0.90
k = np.argmax(cumulative_variance >= threshold) + 1

principal_components = eigenvectors[:, :k]

print("Eigenvalues:", eigenvalues)
print("Variance Explained:", variance_explained)
print("Cumulative Variance:", cumulative_variance)
print(f"Number of Components Selected (k): {k}")
print("Top k Principal Components:\n", principal_components)

