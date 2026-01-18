# BFF - Boundary First Flattening

Python bindings for the Boundary First Flattening algorithm for conformal mesh parameterization.

## Installation

```bash
pip install .
```

## Usage

```python
import bff
import numpy as np

# Create a simple mesh (triangle)
vertices = np.array([
    [0, 0, 0],
    [1, 0, 0],
    [0.5, 0.866, 0]
], dtype=np.float64)

faces = np.array([
    [0, 1, 2]
], dtype=np.int32)

# Flatten the mesh
result = bff.flatten(vertices, faces)

print(result['status'])  # 'ok'
print(result['uvs'])     # (N, 2) UV coordinates
```

## API

### `bff.flatten(vertices, faces, n_cones=0, flatten_to_disk=False, map_to_sphere=False)`

Main flattening function.

- `vertices`: (N, 3) float64 array of vertex positions
- `faces`: (M, 3) int32 array of triangle indices
- `n_cones`: Number of cone singularities (0 = automatic)
- `flatten_to_disk`: Map boundary to unit circle
- `map_to_sphere`: Map closed surface to sphere

Returns dict with `uvs`, `status`, `is_closed`, `cone_vertices`.

### `bff.flatten_to_disk(vertices, faces)`

Convenience function for disk parameterization.

### `bff.map_to_sphere(vertices, faces)`

Convenience function for sphere mapping.

### `bff.flatten_with_cones(vertices, faces, cone_angles)`

Flatten with prescribed cone angles.
