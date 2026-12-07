"""
Pure Python BFF - Kein C++ Backend erforderlich.

Verwendet nur NumPy und SciPy.
"""
import numpy as np

# Pure Python Import (funktioniert auch ohne kompiliertes bff_core)
from bff.pure_python import flatten, flatten_to_disk


def create_grid(n=10, amplitude=0.3):
    """Erzeugt ein gewelltes Grid."""
    x = np.linspace(0, 1, n)
    y = np.linspace(0, 1, n)
    X, Y = np.meshgrid(x, y)
    Z = np.sin(X * np.pi) * np.sin(Y * np.pi) * amplitude

    vertices = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()]).astype(np.float64)

    faces = []
    for i in range(n - 1):
        for j in range(n - 1):
            v0 = i * n + j
            faces.append([v0, v0 + 1, v0 + n])
            faces.append([v0 + 1, v0 + n + 1, v0 + n])
    faces = np.array(faces, dtype=np.int32)

    return vertices, faces


if __name__ == "__main__":
    print("=== Pure Python BFF ===\n")

    # Grid erzeugen
    vertices, faces = create_grid(n=15)
    print(f"Mesh: {len(vertices)} Vertices, {len(faces)} Faces")

    # Methode 1: LSCM (Standard)
    print("\n--- Method: LSCM ---")
    result1 = flatten(vertices, faces, method='lscm')
    print(f"Status: {result1['status']}")
    if result1['uvs'] is not None:
        uvs = result1['uvs']
        print(f"UV Bereich: U [{uvs[:,0].min():.3f}, {uvs[:,0].max():.3f}]")
        print(f"            V [{uvs[:,1].min():.3f}, {uvs[:,1].max():.3f}]")

    # Methode 2: BFF
    print("\n--- Method: BFF ---")
    result2 = flatten(vertices, faces, method='bff')
    print(f"Status: {result2['status']}")
    if result2['uvs'] is not None:
        uvs = result2['uvs']
        print(f"UV Bereich: U [{uvs[:,0].min():.3f}, {uvs[:,0].max():.3f}]")
        print(f"            V [{uvs[:,1].min():.3f}, {uvs[:,1].max():.3f}]")

    # Methode 3: Tutte
    print("\n--- Method: Tutte ---")
    result3 = flatten(vertices, faces, method='tutte')
    print(f"Status: {result3['status']}")
    if result3['uvs'] is not None:
        uvs = result3['uvs']
        print(f"UV Bereich: U [{uvs[:,0].min():.3f}, {uvs[:,0].max():.3f}]")
        print(f"            V [{uvs[:,1].min():.3f}, {uvs[:,1].max():.3f}]")

    # Flatten to disk
    print("\n--- flatten_to_disk ---")
    result4 = flatten_to_disk(vertices, faces)
    print(f"Status: {result4['status']}")
    if result4['uvs'] is not None:
        uvs = result4['uvs']
        # Check if boundary is on unit circle
        boundary_r = np.sqrt(uvs[:,0]**2 + uvs[:,1]**2)
        print(f"UV Bereich: U [{uvs[:,0].min():.3f}, {uvs[:,0].max():.3f}]")
        print(f"            V [{uvs[:,1].min():.3f}, {uvs[:,1].max():.3f}]")
