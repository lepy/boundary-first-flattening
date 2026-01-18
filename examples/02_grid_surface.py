"""
Gewölbtes Grid - offene Fläche mit Rand.
Vergleich: flatten() vs flatten_to_disk()
"""
import bff
import numpy as np

# Grid erzeugen
n = 10
x = np.linspace(0, 1, n)
y = np.linspace(0, 1, n)
X, Y = np.meshgrid(x, y)
Z = np.sin(X * np.pi) * np.sin(Y * np.pi) * 0.3  # gewölbt

vertices = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()]).astype(np.float64)

# Dreiecke erzeugen
faces = []
for i in range(n - 1):
    for j in range(n - 1):
        v0 = i * n + j
        v1 = v0 + 1
        v2 = v0 + n
        v3 = v2 + 1
        faces.append([v0, v1, v2])
        faces.append([v1, v3, v2])
faces = np.array(faces, dtype=np.int32)

print(f"Grid: {len(vertices)} Vertices, {len(faces)} Faces")

# Methode 1: Standard flatten (minimale Verzerrung)
result1 = bff.flatten(vertices, faces)
print("\n=== flatten() ===")
print(f"Status: {result1['status']}")
print(f"UV Bereich: U [{result1['uvs'][:,0].min():.3f}, {result1['uvs'][:,0].max():.3f}]")
print(f"            V [{result1['uvs'][:,1].min():.3f}, {result1['uvs'][:,1].max():.3f}]")

# Methode 2: Flatten to disk (Rand auf Kreis)
result2 = bff.flatten_to_disk(vertices, faces)
print("\n=== flatten_to_disk() ===")
print(f"Status: {result2['status']}")
print(f"UV Bereich: U [{result2['uvs'][:,0].min():.3f}, {result2['uvs'][:,0].max():.3f}]")
print(f"            V [{result2['uvs'][:,1].min():.3f}, {result2['uvs'][:,1].max():.3f}]")
