"""
Boundary First Flattening - Python bindings

High-level interface for conformal mesh parameterization.

Example
-------
>>> import bff
>>> import numpy as np
>>> vertices = np.array([[0,0,0], [1,0,0], [0.5,0.866,0]], dtype=np.float64)
>>> faces = np.array([[0,1,2]], dtype=np.int32)
>>> result = bff.flatten(vertices, faces)
>>> print(result['uvs'].shape)
(3, 2)

Pure Python (no C++ dependency):
>>> from bff.pure_python import flatten as flatten_py
>>> result = flatten_py(vertices, faces, method='lscm')
"""

try:
    from .bff_core import flatten as _flatten_core
    from .bff_core import flatten_with_cones as _flatten_with_cones_core
    HAS_CPP_BACKEND = True
except ImportError:
    HAS_CPP_BACKEND = False
    _flatten_core = None
    _flatten_with_cones_core = None

# Pure Python implementation (always available)
from .pure_python import flatten as flatten_py
from .pure_python import flatten_to_disk as flatten_to_disk_py

import numpy as np

__version__ = "1.0.0"


def flatten(vertices, faces, n_cones=0, flatten_to_disk=False, map_to_sphere=False):
    """
    Flatten a triangle mesh using Boundary First Flattening.

    Parameters
    ----------
    vertices : array_like, shape (N, 3)
        Vertex positions as float64.
    faces : array_like, shape (M, 3)
        Triangle face indices as int32.
    n_cones : int, optional
        Number of cone singularities to place. Default 0 uses automatic
        placement for closed surfaces (8 cones).
    flatten_to_disk : bool, optional
        Map boundary to unit circle. Default False.
    map_to_sphere : bool, optional
        Map closed genus-0 surface to sphere. Default False.

    Returns
    -------
    dict
        Result dictionary containing:
        - 'uvs': (N, 2) per-vertex UV coordinates as float64
        - 'is_closed': bool, whether input was closed
        - 'cone_vertices': list of cone vertex indices
        - 'status': 'ok' or error message

    Raises
    ------
    ValueError
        If input arrays have invalid shapes.

    Examples
    --------
    >>> import bff
    >>> import numpy as np
    >>> # Simple triangle
    >>> v = np.array([[0, 0, 0], [1, 0, 0], [0.5, 0.866, 0]], dtype=np.float64)
    >>> f = np.array([[0, 1, 2]], dtype=np.int32)
    >>> result = bff.flatten(v, f)
    >>> result['status']
    'ok'
    >>> result['uvs'].shape
    (3, 2)

    >>> # Closed surface (tetrahedron)
    >>> v = np.array([[0, 0, 0], [1, 0, 0], [0.5, 0.866, 0], [0.5, 0.289, 0.816]], dtype=np.float64)
    >>> f = np.array([[0, 1, 2], [0, 2, 3], [0, 3, 1], [1, 3, 2]], dtype=np.int32)
    >>> result = bff.flatten(v, f, n_cones=4)
    >>> result['status']
    'ok'
    """
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int32)

    if vertices.ndim != 2 or vertices.shape[1] != 3:
        raise ValueError(f"vertices must have shape (N, 3), got {vertices.shape}")
    if faces.ndim != 2 or faces.shape[1] != 3:
        raise ValueError(f"faces must have shape (M, 3), got {faces.shape}")

    # Ensure contiguous arrays
    vertices = np.ascontiguousarray(vertices)
    faces = np.ascontiguousarray(faces)

    # Use C++ backend if available, otherwise fall back to pure Python
    if not HAS_CPP_BACKEND:
        if map_to_sphere:
            return {'uvs': None, 'status': 'map_to_sphere requires C++ backend', 'is_closed': True}
        if n_cones > 0:
            return {'uvs': None, 'status': 'n_cones requires C++ backend', 'is_closed': True}
        if flatten_to_disk:
            return flatten_to_disk_py(vertices, faces)
        return flatten_py(vertices, faces, method='lscm')

    result = _flatten_core(vertices, faces, n_cones, flatten_to_disk, map_to_sphere)

    if result['status'] != 'ok':
        import warnings
        warnings.warn(f"BFF: {result['status']}")

    return result


def flatten_to_disk(vertices, faces):
    """
    Flatten a mesh with boundary to a unit disk.

    This maps the boundary to a unit circle with uniform spacing.

    Parameters
    ----------
    vertices : array_like, shape (N, 3)
        Vertex positions as float64.
    faces : array_like, shape (M, 3)
        Triangle face indices as int32.

    Returns
    -------
    dict
        Result dictionary (same as flatten).
    """
    return flatten(vertices, faces, flatten_to_disk=True)


def map_to_sphere(vertices, faces):
    """
    Map a closed genus-0 surface to a sphere.

    Parameters
    ----------
    vertices : array_like, shape (N, 3)
        Vertex positions as float64.
    faces : array_like, shape (M, 3)
        Triangle face indices as int32.

    Returns
    -------
    dict
        Result dictionary. For sphere mapping, 'uvs' contains
        spherical coordinates (theta, phi) or the 3D sphere positions.
    """
    return flatten(vertices, faces, map_to_sphere=True)


def flatten_with_cones(vertices, faces, cone_angles):
    """
    Flatten a mesh with prescribed cone angles.

    Parameters
    ----------
    vertices : array_like, shape (N, 3)
        Vertex positions as float64.
    faces : array_like, shape (M, 3)
        Triangle face indices as int32.
    cone_angles : array_like, shape (K,)
        Cone angles for interior vertices in radians.
        These specify the target angle sum around each interior vertex.

    Returns
    -------
    dict
        Result dictionary (same as flatten).
    """
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int32)
    cone_angles = np.asarray(cone_angles, dtype=np.float64)

    if vertices.ndim != 2 or vertices.shape[1] != 3:
        raise ValueError(f"vertices must have shape (N, 3), got {vertices.shape}")
    if faces.ndim != 2 or faces.shape[1] != 3:
        raise ValueError(f"faces must have shape (M, 3), got {faces.shape}")
    if cone_angles.ndim != 1:
        raise ValueError(f"cone_angles must be 1D array, got {cone_angles.ndim}D")

    # Ensure contiguous arrays
    vertices = np.ascontiguousarray(vertices)
    faces = np.ascontiguousarray(faces)
    cone_angles = np.ascontiguousarray(cone_angles)

    if not HAS_CPP_BACKEND:
        return {'uvs': None, 'status': 'flatten_with_cones requires C++ backend', 'is_closed': False}

    result = _flatten_with_cones_core(vertices, faces, cone_angles)

    if result['status'] != 'ok':
        import warnings
        warnings.warn(f"BFF: {result['status']}")

    return result
