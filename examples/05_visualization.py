"""
UV-Layout Visualisierung mit Matplotlib.
"""
import bff
import numpy as np

try:
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False
    print("Matplotlib nicht installiert. Nur Text-Ausgabe.")


def create_wavy_grid(n=15):
    """Erzeugt ein gewelltes Grid."""
    x = np.linspace(0, 2, n)
    y = np.linspace(0, 2, n)
    X, Y = np.meshgrid(x, y)
    Z = 0.2 * np.sin(2 * np.pi * X) * np.cos(2 * np.pi * Y)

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
    vertices, faces = create_wavy_grid(n=20)
    print(f"Mesh: {len(vertices)} Vertices, {len(faces)} Faces")

    result = bff.flatten(vertices, faces)
    print(f"Status: {result['status']}")

    uvs = result['uvs']

    if HAS_MATPLOTLIB:
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        # Original Mesh (Top-View)
        ax1 = axes[0]
        ax1.set_title("Original Mesh (Top View)")
        ax1.triplot(vertices[:, 0], vertices[:, 1], faces, 'b-', lw=0.3)
        ax1.set_aspect('equal')
        ax1.set_xlabel('X')
        ax1.set_ylabel('Y')

        # UV Layout
        ax2 = axes[1]
        ax2.set_title("UV Layout (Flattened)")
        ax2.triplot(uvs[:, 0], uvs[:, 1], faces, 'r-', lw=0.3)
        ax2.set_aspect('equal')
        ax2.set_xlabel('U')
        ax2.set_ylabel('V')

        plt.tight_layout()
        plt.savefig('uv_layout.png', dpi=150)
        print("\nGespeichert: uv_layout.png")
        plt.show()
    else:
        print(f"\nUV Bereich:")
        print(f"  U: [{uvs[:,0].min():.3f}, {uvs[:,0].max():.3f}]")
        print(f"  V: [{uvs[:,1].min():.3f}, {uvs[:,1].max():.3f}]")
