import numpy as np
# Step 1: Define the link matrix (L)
L = np.array([[0, 1, 1],
[1, 0, 1],
[1, 1, 0]])
# Step 2: Compute eigenvalues and eigenvectors
eigenvalues, eigenvectors = np.linalg.eig(L)
eigenvalues_rounded = np.round(eigenvalues, 3)     # round to 3 decimal places
eigenvectors_rounded = np.round(eigenvectors, 3)   # round to 3 decimal places
# Step 3: Display results
print("Eigenvalues:\n", eigenvalues_rounded)
print("\nEigenvectors:\n", eigenvectors_rounded)
# Step 4: Extract and analyze the principal eigenvector (corresponding to the largest eigenvalue)
principal_eigenvector = eigenvectors_rounded[:, np.argmax(eigenvalues)]
# Step 5: Display importance ranking
print("\nImportance Ranking of Pages:", principal_eigenvector)