"""
Halbkugel - offene Fläche mit kreisförmigem Rand.
Kein Cone nötig da Mesh einen Rand hat.
"""
import bff
import numpy as np

def create_hemisphere(n_rings=10, n_sectors=20):
    """Erzeugt eine Halbkugel mit offenem Rand."""
    vertices = []

    # Nordpol
    vertices.append([0, 0, 1])

    # Ringe von Pol zum Äquator
    for i in range(1, n_rings + 1):
        phi = np.pi / 2 * i / n_rings  # 0 bis 90 Grad
        for j in range(n_sectors):
            theta = 2 * np.pi * j / n_sectors
            x = np.sin(phi) * np.cos(theta)
            y = np.sin(phi) * np.sin(theta)
            z = np.cos(phi)
            vertices.append([x, y, z])

    vertices = np.array(vertices, dtype=np.float64)

    # Dreiecke
    faces = []

    # Pol-Dreiecke (Fächer am Nordpol)
    for j in range(n_sectors):
        faces.append([0, 1 + j, 1 + (j + 1) % n_sectors])

    # Ring-Dreiecke
    for i in range(n_rings - 1):
        for j in range(n_sectors):
            v0 = 1 + i * n_sectors + j
            v1 = 1 + i * n_sectors + (j + 1) % n_sectors
            v2 = 1 + (i + 1) * n_sectors + j
            v3 = 1 + (i + 1) * n_sectors + (j + 1) % n_sectors
            faces.append([v0, v1, v2])
            faces.append([v1, v3, v2])

    faces = np.array(faces, dtype=np.int32)
    return vertices, faces


if __name__ == "__main__":
    vertices, faces = create_hemisphere(n_rings=15, n_sectors=30)
    print(f"Halbkugel: {len(vertices)} Vertices, {len(faces)} Faces")

    # Flatten ohne Cones (funktioniert weil Mesh Rand hat)
    result = bff.flatten(vertices, faces)

    print(f"\nStatus: {result['status']}")
    print(f"Is closed: {result['is_closed']}")
    print(f"Cones: {result['cone_vertices']}")

    uvs = result['uvs']
    print(f"\nUV Bereich:")
    print(f"  U: [{uvs[:,0].min():.3f}, {uvs[:,0].max():.3f}]")
    print(f"  V: [{uvs[:,1].min():.3f}, {uvs[:,1].max():.3f}]")
