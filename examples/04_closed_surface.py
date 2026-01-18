"""
Geschlossene Fläche (Tetraeder) - benötigt Cones oder Sphere-Mapping.
"""
import bff
import numpy as np

# Tetraeder (geschlossene Fläche)
vertices = np.array([
    [0, 0, 0],
    [1, 0, 0],
    [0.5, 0.866, 0],
    [0.5, 0.289, 0.816]
], dtype=np.float64)

faces = np.array([
    [0, 1, 2],
    [0, 2, 3],
    [0, 3, 1],
    [1, 3, 2]
], dtype=np.int32)

print(f"Tetraeder: {len(vertices)} Vertices, {len(faces)} Faces")

# Methode 1: Mit Cones (für Ebenen-Abbildung)
result1 = bff.flatten(vertices, faces, n_cones=4)
print("\n=== flatten(n_cones=4) ===")
print(f"Status: {result1['status']}")
print(f"Is closed: {result1['is_closed']}")
print(f"Cone vertices: {result1['cone_vertices']}")
print(f"UVs:\n{result1['uvs']}")

# Methode 2: Sphere mapping (konform auf Kugel)
result2 = bff.map_to_sphere(vertices, faces)
print("\n=== map_to_sphere() ===")
print(f"Status: {result2['status']}")
print(f"Is closed: {result2['is_closed']}")
print(f"UVs (Kugelkoordinaten):\n{result2['uvs']}")
