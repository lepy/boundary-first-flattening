"""
Einfaches Dreieck flattening.
"""
import bff
import numpy as np

# Einfaches Dreieck
vertices = np.array([
    [0, 0, 0],
    [1, 0, 0],
    [0.5, 0.866, 0]
], dtype=np.float64)

faces = np.array([[0, 1, 2]], dtype=np.int32)

result = bff.flatten(vertices, faces)

print("Status:", result['status'])
print("UVs shape:", result['uvs'].shape)
print("UVs:\n", result['uvs'])
