# BFF Python Bindings

Python bindings for **Boundary First Flattening** - a fast algorithm for conformal mesh parameterization.

## Requirements

- Python >= 3.8
- NumPy >= 1.20
- CMake >= 3.12
- C++11 compiler (GCC, Clang, MSVC)
- SuiteSparse (CHOLMOD)

### Installing SuiteSparse

**Ubuntu/Debian:**
```bash
sudo apt-get install libsuitesparse-dev
```

**macOS:**
```bash
brew install suite-sparse
```

**Windows:**
Use vcpkg or build from source.

## Installation

### Option 1: pip install (recommended)

```bash
cd boundary-first-flattening
pip install ./python
```

### Option 2: CMake build

```bash
cd boundary-first-flattening
mkdir build && cd build
cmake .. -DBFF_BUILD_PYTHON=ON -DBFF_BUILD_CLI=OFF -DBFF_BUILD_GUI=OFF
make -j4

# Copy the module to the package directory
cp python/bff/bff_core*.so ../python/bff/

# Install in development mode
cd ../python
pip install -e .
```

## Usage

### Basic Flattening

```python
import bff
import numpy as np

# Define a simple mesh (triangle)
vertices = np.array([
    [0.0, 0.0, 0.0],
    [1.0, 0.0, 0.0],
    [0.5, 0.866, 0.0]
], dtype=np.float64)

faces = np.array([
    [0, 1, 2]
], dtype=np.int32)

# Flatten the mesh
result = bff.flatten(vertices, faces)

print(result['status'])  # 'ok'
print(result['uvs'])     # (3, 2) array of UV coordinates
```

### Flattening Options

```python
# Automatic flattening (minimal area distortion)
result = bff.flatten(vertices, faces)

# Flatten to unit disk (boundary mapped to circle)
result = bff.flatten_to_disk(vertices, faces)

# Flatten with cone singularities (for closed or complex surfaces)
result = bff.flatten(vertices, faces, n_cones=8)

# Map closed surface to sphere
result = bff.map_to_sphere(vertices, faces)
```

### Working with Closed Surfaces

Closed surfaces (like a sphere or torus) require either cone singularities or sphere mapping:

```python
# Tetrahedron (closed surface)
vertices = np.array([
    [0.0, 0.0, 0.0],
    [1.0, 0.0, 0.0],
    [0.5, 0.866, 0.0],
    [0.5, 0.289, 0.816]
], dtype=np.float64)

faces = np.array([
    [0, 1, 2],
    [0, 2, 3],
    [0, 3, 1],
    [1, 3, 2]
], dtype=np.int32)

# Option 1: Use cone singularities
result = bff.flatten(vertices, faces, n_cones=4)

# Option 2: Map to sphere
result = bff.map_to_sphere(vertices, faces)
```

### Loading Meshes from Files

Using trimesh:

```python
import trimesh
import bff
import numpy as np

# Load mesh
mesh = trimesh.load('model.obj')
vertices = np.array(mesh.vertices, dtype=np.float64)
faces = np.array(mesh.faces, dtype=np.int32)

# Flatten
result = bff.flatten(vertices, faces)

if result['status'] == 'ok':
    uvs = result['uvs']
    # Use UVs for texturing, etc.
```

### Complete Example with Visualization

```python
import bff
import numpy as np
import matplotlib.pyplot as plt

# Create a grid mesh
n = 10
x = np.linspace(0, 1, n)
y = np.linspace(0, 1, n)
X, Y = np.meshgrid(x, y)
Z = np.sin(X * np.pi) * np.sin(Y * np.pi) * 0.3  # Add some height variation

# Create vertices
vertices = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()]).astype(np.float64)

# Create faces (two triangles per grid cell)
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

# Flatten
result = bff.flatten(vertices, faces)

if result['status'] == 'ok':
    uvs = result['uvs']

    # Plot original mesh and UV layout
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    ax1.set_title('Original Mesh (top view)')
    ax1.triplot(vertices[:, 0], vertices[:, 1], faces, 'b-', lw=0.5)
    ax1.set_aspect('equal')

    ax2.set_title('UV Layout (flattened)')
    ax2.triplot(uvs[:, 0], uvs[:, 1], faces, 'r-', lw=0.5)
    ax2.set_aspect('equal')

    plt.tight_layout()
    plt.show()
```

## API Reference

### `bff.flatten(vertices, faces, n_cones=0, flatten_to_disk=False, map_to_sphere=False)`

Main flattening function.

**Parameters:**
- `vertices` : array_like, shape (N, 3) - Vertex positions (float64)
- `faces` : array_like, shape (M, 3) - Triangle indices (int32)
- `n_cones` : int - Number of cone singularities (0 = automatic for closed surfaces)
- `flatten_to_disk` : bool - Map boundary to unit circle
- `map_to_sphere` : bool - Map closed genus-0 surface to sphere

**Returns:** dict
- `'uvs'` : ndarray, shape (N, 2) - Per-vertex UV coordinates
- `'status'` : str - 'ok' or error message
- `'is_closed'` : bool - Whether the surface was closed
- `'cone_vertices'` : list - Indices of cone singularity vertices

### `bff.flatten_to_disk(vertices, faces)`

Convenience function for disk parameterization. Maps the boundary to a unit circle.

### `bff.map_to_sphere(vertices, faces)`

Maps a closed genus-0 surface conformally to a sphere.

### `bff.flatten_with_cones(vertices, faces, cone_angles)`

Flatten with prescribed cone angles.

**Parameters:**
- `vertices` : array_like, shape (N, 3)
- `faces` : array_like, shape (M, 3)
- `cone_angles` : array_like, shape (K,) - Cone angles for interior vertices (radians)

## Troubleshooting

### "Surface is closed. Specify n_cones or use map_to_sphere=True"

Your mesh has no boundary. Use one of:
```python
result = bff.flatten(vertices, faces, n_cones=8)
# or
result = bff.map_to_sphere(vertices, faces)
```

### "Factorization failed"

The linear system could not be solved. This may happen with:
- Degenerate triangles (zero area)
- Very poor mesh quality
- Numerical precision issues

### Empty or zero UVs

Check that:
1. Your mesh is manifold (no non-manifold edges/vertices)
2. All vertices are connected (no isolated vertices)
3. Face indices are valid (within vertex array bounds)

## References

- Sawhney, R., & Crane, K. (2017). Boundary First Flattening. ACM Transactions on Graphics.
- [Project Homepage](https://geometrycollective.github.io/boundary-first-flattening/)
- [GitHub Repository](https://github.com/GeometryCollective/boundary-first-flattening)
