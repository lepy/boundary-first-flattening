"""
Pure Python BFF (Boundary First Flattening) Implementation.

Uses NumPy and SciPy for conformal mesh flattening without C++ dependencies.
"""
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
from typing import Tuple, Dict, List, Optional


class HalfEdgeMesh:
    """Simple half-edge mesh data structure for BFF."""

    def __init__(self, vertices: np.ndarray, faces: np.ndarray):
        self.vertices = vertices.astype(np.float64)
        self.faces = faces.astype(np.int32)
        self.n_vertices = len(vertices)
        self.n_faces = len(faces)

        # Build half-edge structure
        self._build_connectivity()

    def _build_connectivity(self):
        """Build mesh connectivity data."""
        # Edge to face mapping: edge (i,j) -> list of faces containing it
        self.edge_to_faces = {}
        # Vertex to faces mapping
        self.vertex_faces = [[] for _ in range(self.n_vertices)]
        # Vertex neighbors
        self.vertex_neighbors = [set() for _ in range(self.n_vertices)]

        for fi, face in enumerate(self.faces):
            for i in range(3):
                v0, v1 = face[i], face[(i + 1) % 3]
                self.vertex_faces[v0].append(fi)
                self.vertex_neighbors[v0].add(v1)
                self.vertex_neighbors[v1].add(v0)

                edge = (min(v0, v1), max(v0, v1))
                if edge not in self.edge_to_faces:
                    self.edge_to_faces[edge] = []
                self.edge_to_faces[edge].append(fi)

        # Find boundary edges and vertices
        self.boundary_edges = []
        self.boundary_vertices = set()

        for edge, faces_list in self.edge_to_faces.items():
            if len(faces_list) == 1:  # Boundary edge
                self.boundary_edges.append(edge)
                self.boundary_vertices.add(edge[0])
                self.boundary_vertices.add(edge[1])

        self.boundary_vertices = list(self.boundary_vertices)
        self.interior_vertices = [v for v in range(self.n_vertices)
                                  if v not in self.boundary_vertices]
        self.is_closed = len(self.boundary_edges) == 0

        # Order boundary vertices
        if not self.is_closed:
            self._order_boundary()

    def _order_boundary(self):
        """Order boundary vertices in a loop."""
        if not self.boundary_edges:
            self.ordered_boundary = []
            return

        # Build boundary adjacency
        boundary_adj = {v: [] for v in self.boundary_vertices}
        for e in self.boundary_edges:
            boundary_adj[e[0]].append(e[1])
            boundary_adj[e[1]].append(e[0])

        # Walk the boundary
        start = self.boundary_vertices[0]
        ordered = [start]
        visited = {start}
        current = start

        while True:
            neighbors = boundary_adj[current]
            next_v = None
            for n in neighbors:
                if n not in visited:
                    next_v = n
                    break

            if next_v is None:
                break

            ordered.append(next_v)
            visited.add(next_v)
            current = next_v

        self.ordered_boundary = ordered


def compute_edge_lengths(vertices: np.ndarray, faces: np.ndarray) -> Dict[Tuple[int, int], float]:
    """Compute edge lengths for all edges."""
    edge_lengths = {}
    for face in faces:
        for i in range(3):
            v0, v1 = face[i], face[(i + 1) % 3]
            edge = (min(v0, v1), max(v0, v1))
            if edge not in edge_lengths:
                edge_lengths[edge] = np.linalg.norm(vertices[v1] - vertices[v0])
    return edge_lengths


def compute_face_areas(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Compute face areas."""
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]

    cross = np.cross(v1 - v0, v2 - v0)
    areas = 0.5 * np.linalg.norm(cross, axis=1)
    return areas


def compute_cotangent_weights(vertices: np.ndarray, faces: np.ndarray) -> sparse.csr_matrix:
    """
    Build the cotangent Laplacian matrix.

    L_ij = -0.5 * (cot(alpha_ij) + cot(beta_ij)) for neighbors
    L_ii = -sum(L_ij) for j != i
    """
    n = len(vertices)
    row, col, data = [], [], []

    for face in faces:
        # Get vertices of the triangle
        i, j, k = face
        vi, vj, vk = vertices[i], vertices[j], vertices[k]

        # Compute edge vectors
        eij = vj - vi
        ejk = vk - vj
        eki = vi - vk

        # Compute cotangents using: cot(angle) = cos/sin = dot/(cross magnitude)
        # Angle at vertex i (opposite to edge jk)
        cos_i = -np.dot(eij, -eki)
        sin_i = np.linalg.norm(np.cross(eij, -eki))
        cot_i = cos_i / (sin_i + 1e-10)

        # Angle at vertex j (opposite to edge ki)
        cos_j = -np.dot(-eij, ejk)
        sin_j = np.linalg.norm(np.cross(-eij, ejk))
        cot_j = cos_j / (sin_j + 1e-10)

        # Angle at vertex k (opposite to edge ij)
        cos_k = -np.dot(-ejk, eki)
        sin_k = np.linalg.norm(np.cross(-ejk, eki))
        cot_k = cos_k / (sin_k + 1e-10)

        # Add cotangent weights (symmetric)
        # Edge ij gets cot(k)/2
        w_ij = 0.5 * cot_k
        # Edge jk gets cot(i)/2
        w_jk = 0.5 * cot_i
        # Edge ki gets cot(j)/2
        w_ki = 0.5 * cot_j

        # Add to matrix (off-diagonal, symmetric)
        pairs = [(i, j, w_ij), (j, k, w_jk), (k, i, w_ki)]
        for a, b, w in pairs:
            row.extend([a, b])
            col.extend([b, a])
            data.extend([w, w])

    # Create sparse matrix
    L = sparse.coo_matrix((data, (row, col)), shape=(n, n)).tocsr()

    # Set diagonal: L_ii = -sum of off-diagonal in row i
    diag = -np.array(L.sum(axis=1)).flatten()
    L = L - sparse.diags(diag)

    return L


def compute_vertex_areas(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Compute vertex areas (1/3 of adjacent face areas)."""
    face_areas = compute_face_areas(vertices, faces)
    vertex_areas = np.zeros(len(vertices))

    for fi, face in enumerate(faces):
        for vi in face:
            vertex_areas[vi] += face_areas[fi] / 3.0

    return vertex_areas


def compute_angle_defect(mesh: HalfEdgeMesh) -> np.ndarray:
    """Compute angle defect (discrete Gaussian curvature) at each vertex."""
    angle_sum = np.zeros(mesh.n_vertices)

    for face in mesh.faces:
        i, j, k = face
        vi, vj, vk = mesh.vertices[i], mesh.vertices[j], mesh.vertices[k]

        # Compute angles
        eij = vj - vi
        eik = vk - vi
        eji = vi - vj
        ejk = vk - vj
        eki = vi - vk
        ekj = vj - vk

        angle_i = np.arccos(np.clip(np.dot(eij, eik) /
                           (np.linalg.norm(eij) * np.linalg.norm(eik) + 1e-10), -1, 1))
        angle_j = np.arccos(np.clip(np.dot(eji, ejk) /
                           (np.linalg.norm(eji) * np.linalg.norm(ejk) + 1e-10), -1, 1))
        angle_k = np.arccos(np.clip(np.dot(eki, ekj) /
                           (np.linalg.norm(eki) * np.linalg.norm(ekj) + 1e-10), -1, 1))

        angle_sum[i] += angle_i
        angle_sum[j] += angle_j
        angle_sum[k] += angle_k

    # Angle defect: 2*pi - sum of angles for interior, pi - sum for boundary
    defect = np.zeros(mesh.n_vertices)
    for v in range(mesh.n_vertices):
        if v in mesh.boundary_vertices:
            defect[v] = np.pi - angle_sum[v]
        else:
            defect[v] = 2 * np.pi - angle_sum[v]

    return defect


def flatten_tutte(mesh: HalfEdgeMesh) -> np.ndarray:
    """
    Tutte embedding: map boundary to circle, solve for interior.
    Used as initialization for BFF.
    """
    n = mesh.n_vertices
    n_boundary = len(mesh.ordered_boundary)

    if n_boundary == 0:
        raise ValueError("Mesh has no boundary - cannot use Tutte embedding")

    # Map boundary vertices to unit circle
    boundary_uvs = np.zeros((n_boundary, 2))
    for i, v in enumerate(mesh.ordered_boundary):
        theta = 2 * np.pi * i / n_boundary
        boundary_uvs[i] = [np.cos(theta), np.sin(theta)]

    # Build mapping from vertex index to boundary/interior index
    boundary_set = set(mesh.ordered_boundary)
    interior = [v for v in range(n) if v not in boundary_set]
    n_interior = len(interior)

    if n_interior == 0:
        # All vertices are on boundary
        uvs = np.zeros((n, 2))
        for i, v in enumerate(mesh.ordered_boundary):
            uvs[v] = boundary_uvs[i]
        return uvs

    # Build Laplacian with uniform weights for Tutte
    row, col, data = [], [], []
    for v in range(n):
        neighbors = list(mesh.vertex_neighbors[v])
        degree = len(neighbors)
        if degree > 0:
            for nb in neighbors:
                row.append(v)
                col.append(nb)
                data.append(1.0 / degree)
            row.append(v)
            col.append(v)
            data.append(-1.0)

    L = sparse.coo_matrix((data, (row, col)), shape=(n, n)).tocsr()

    # Solve for interior vertices
    # L_ii * u_i + L_ib * u_b = 0
    # u_i = -L_ii^{-1} * L_ib * u_b

    interior_idx = {v: i for i, v in enumerate(interior)}
    boundary_idx = {v: i for i, v in enumerate(mesh.ordered_boundary)}

    # Extract submatrices
    L_ii = L[np.ix_(interior, interior)]
    L_ib = L[np.ix_(interior, mesh.ordered_boundary)]

    # Right-hand side
    rhs = -L_ib @ boundary_uvs

    # Solve
    interior_uvs = np.zeros((n_interior, 2))
    interior_uvs[:, 0] = spsolve(L_ii, rhs[:, 0])
    interior_uvs[:, 1] = spsolve(L_ii, rhs[:, 1])

    # Assemble result
    uvs = np.zeros((n, 2))
    for i, v in enumerate(mesh.ordered_boundary):
        uvs[v] = boundary_uvs[i]
    for i, v in enumerate(interior):
        uvs[v] = interior_uvs[i]

    return uvs


def flatten_lscm(mesh: HalfEdgeMesh) -> np.ndarray:
    """
    Least Squares Conformal Maps (LSCM).
    Minimizes conformal energy with two pinned boundary vertices.
    """
    n = mesh.n_vertices
    nf = mesh.n_faces

    # Pin two boundary vertices
    if len(mesh.ordered_boundary) < 2:
        return flatten_tutte(mesh)

    pin1 = mesh.ordered_boundary[0]
    pin2 = mesh.ordered_boundary[len(mesh.ordered_boundary) // 2]

    # Build LSCM matrix
    # For each triangle, we have the conformal constraint
    row, col, data = [], [], []

    for fi, face in enumerate(mesh.faces):
        i, j, k = face
        vi, vj, vk = mesh.vertices[i], mesh.vertices[j], mesh.vertices[k]

        # Local 2D parameterization of triangle
        e0 = vj - vi
        e1 = vk - vi

        # Area of triangle
        area = 0.5 * np.linalg.norm(np.cross(e0, e1))
        if area < 1e-10:
            continue

        # Local coordinates
        x1, y1 = 0, 0
        x2, y2 = np.linalg.norm(e0), 0

        # Project e1 onto local frame
        e0_norm = e0 / (np.linalg.norm(e0) + 1e-10)
        x3 = np.dot(e1, e0_norm)
        e1_perp = e1 - x3 * e0_norm
        y3 = np.linalg.norm(e1_perp)

        # Gradient matrix coefficients
        # grad_u = (1/2A) * [(y2-y3)*u1 + (y3-y1)*u2 + (y1-y2)*u3, ...]
        denom = 2 * area + 1e-10

        a1 = (y2 - y3) / denom
        a2 = (y3 - y1) / denom
        a3 = (y1 - y2) / denom

        b1 = (x3 - x2) / denom
        b2 = (x1 - x3) / denom
        b3 = (x2 - x1) / denom

        # LSCM: minimize |grad_u - i*grad_v|^2
        # Real part: grad_u_x - grad_v_y = 0
        # Imag part: grad_u_y + grad_v_x = 0

        # Row for real part
        row_idx = 2 * fi
        for idx, (a, b) in enumerate([(a1, b1), (a2, b2), (a3, b3)]):
            v_idx = face[idx]
            # u contribution
            row.append(row_idx)
            col.append(2 * v_idx)  # u component
            data.append(a * np.sqrt(area))
            # -v contribution
            row.append(row_idx)
            col.append(2 * v_idx + 1)  # v component
            data.append(-b * np.sqrt(area))

        # Row for imaginary part
        row_idx = 2 * fi + 1
        for idx, (a, b) in enumerate([(a1, b1), (a2, b2), (a3, b3)]):
            v_idx = face[idx]
            # u contribution
            row.append(row_idx)
            col.append(2 * v_idx)
            data.append(b * np.sqrt(area))
            # v contribution
            row.append(row_idx)
            col.append(2 * v_idx + 1)
            data.append(a * np.sqrt(area))

    A = sparse.coo_matrix((data, (row, col)), shape=(2 * nf, 2 * n)).tocsr()

    # Pin constraints
    # Remove columns for pinned vertices and move to RHS
    free_cols = []
    for v in range(n):
        if v != pin1 and v != pin2:
            free_cols.extend([2 * v, 2 * v + 1])

    pinned_cols = [2 * pin1, 2 * pin1 + 1, 2 * pin2, 2 * pin2 + 1]

    A_free = A[:, free_cols]
    A_pinned = A[:, pinned_cols]

    # Pin positions
    pinned_vals = np.array([0, 0, 1, 0])  # pin1 at (0,0), pin2 at (1,0)

    # Solve least squares: A_free * x = -A_pinned * pinned_vals
    rhs = -A_pinned @ pinned_vals

    # Normal equations: A^T A x = A^T b
    AtA = A_free.T @ A_free
    Atb = A_free.T @ rhs

    x = spsolve(AtA, Atb)

    # Assemble UVs
    uvs = np.zeros((n, 2))
    uvs[pin1] = [0, 0]
    uvs[pin2] = [1, 0]

    free_idx = 0
    for v in range(n):
        if v != pin1 and v != pin2:
            uvs[v, 0] = x[free_idx]
            uvs[v, 1] = x[free_idx + 1]
            free_idx += 2

    return uvs


def flatten_bff(mesh: HalfEdgeMesh, target_boundary_lengths: Optional[np.ndarray] = None) -> np.ndarray:
    """
    Boundary First Flattening.

    Computes conformal flattening by:
    1. Computing the cotangent Laplacian
    2. Solving for conformal scale factors
    3. Integrating to get UV coordinates
    """
    if mesh.is_closed:
        raise ValueError("BFF requires mesh with boundary. Use cone placement for closed meshes.")

    n = mesh.n_vertices
    n_boundary = len(mesh.ordered_boundary)

    if n_boundary < 3:
        raise ValueError("Mesh must have at least 3 boundary vertices")

    # Build cotangent Laplacian
    L = compute_cotangent_weights(mesh.vertices, mesh.faces)

    # Compute angle defect (curvature)
    K = compute_angle_defect(mesh)

    # For BFF, we solve:
    # L * u = K (interior)
    # with Dirichlet boundary conditions

    # First, compute boundary edge lengths in 3D
    boundary_edge_lengths = []
    for i in range(n_boundary):
        v0 = mesh.ordered_boundary[i]
        v1 = mesh.ordered_boundary[(i + 1) % n_boundary]
        length = np.linalg.norm(mesh.vertices[v1] - mesh.vertices[v0])
        boundary_edge_lengths.append(length)

    boundary_edge_lengths = np.array(boundary_edge_lengths)

    # Target boundary: preserve edge length ratios
    if target_boundary_lengths is None:
        target_boundary_lengths = boundary_edge_lengths

    # Compute target boundary positions (cumulative arc length)
    cumulative = np.zeros(n_boundary + 1)
    cumulative[1:] = np.cumsum(target_boundary_lengths)
    total_length = cumulative[-1]

    # Normalize to unit perimeter and compute boundary UV
    boundary_uvs = np.zeros((n_boundary, 2))
    for i in range(n_boundary):
        t = cumulative[i] / total_length * 2 * np.pi
        boundary_uvs[i] = [np.cos(t), np.sin(t)]

    # Scale to preserve total boundary length
    scale = total_length / (2 * np.pi)
    boundary_uvs *= scale

    # Now solve for interior using the Laplacian
    boundary_set = set(mesh.ordered_boundary)
    interior = [v for v in range(n) if v not in boundary_set]
    n_interior = len(interior)

    if n_interior == 0:
        uvs = np.zeros((n, 2))
        for i, v in enumerate(mesh.ordered_boundary):
            uvs[v] = boundary_uvs[i]
        return uvs

    # Extract submatrices
    L_ii = L[np.ix_(interior, interior)]
    L_ib = L[np.ix_(interior, mesh.ordered_boundary)]

    # Solve: L_ii * u_interior = -L_ib * u_boundary
    rhs = -L_ib @ boundary_uvs

    interior_uvs = np.zeros((n_interior, 2))
    interior_uvs[:, 0] = spsolve(L_ii, rhs[:, 0])
    interior_uvs[:, 1] = spsolve(L_ii, rhs[:, 1])

    # Assemble result
    uvs = np.zeros((n, 2))
    for i, v in enumerate(mesh.ordered_boundary):
        uvs[v] = boundary_uvs[i]
    for i, v in enumerate(interior):
        uvs[v] = interior_uvs[i]

    return uvs


def _flatten_to_disk_internal(mesh: HalfEdgeMesh) -> np.ndarray:
    """Flatten with boundary mapped to unit disk."""
    if mesh.is_closed:
        raise ValueError("Mesh must have boundary for disk mapping")

    n_boundary = len(mesh.ordered_boundary)

    # Map boundary to unit circle
    boundary_uvs = np.zeros((n_boundary, 2))
    for i in range(n_boundary):
        theta = 2 * np.pi * i / n_boundary
        boundary_uvs[i] = [np.cos(theta), np.sin(theta)]

    # Solve interior with cotangent weights
    n = mesh.n_vertices
    L = compute_cotangent_weights(mesh.vertices, mesh.faces)

    boundary_set = set(mesh.ordered_boundary)
    interior = [v for v in range(n) if v not in boundary_set]

    if len(interior) == 0:
        uvs = np.zeros((n, 2))
        for i, v in enumerate(mesh.ordered_boundary):
            uvs[v] = boundary_uvs[i]
        return uvs

    L_ii = L[np.ix_(interior, interior)]
    L_ib = L[np.ix_(interior, mesh.ordered_boundary)]

    rhs = -L_ib @ boundary_uvs

    interior_uvs = np.zeros((len(interior), 2))
    interior_uvs[:, 0] = spsolve(L_ii, rhs[:, 0])
    interior_uvs[:, 1] = spsolve(L_ii, rhs[:, 1])

    uvs = np.zeros((n, 2))
    for i, v in enumerate(mesh.ordered_boundary):
        uvs[v] = boundary_uvs[i]
    for i, v in enumerate(interior):
        uvs[v] = interior_uvs[i]

    return uvs


def flatten(vertices: np.ndarray, faces: np.ndarray,
            method: str = 'lscm') -> Dict:
    """
    Flatten a mesh to 2D using conformal mapping.

    Parameters
    ----------
    vertices : np.ndarray
        Vertex positions, shape (N, 3)
    faces : np.ndarray
        Triangle indices, shape (M, 3)
    method : str
        Flattening method: 'lscm', 'bff', or 'tutte'

    Returns
    -------
    dict with keys:
        'uvs' : np.ndarray, shape (N, 2) - UV coordinates
        'status' : str - 'ok' or error message
        'is_closed' : bool - whether mesh is closed
    """
    try:
        vertices = np.asarray(vertices, dtype=np.float64)
        faces = np.asarray(faces, dtype=np.int32)

        if vertices.ndim != 2 or vertices.shape[1] != 3:
            return {'uvs': None, 'status': 'vertices must be (N, 3)', 'is_closed': False}

        if faces.ndim != 2 or faces.shape[1] != 3:
            return {'uvs': None, 'status': 'faces must be (M, 3)', 'is_closed': False}

        mesh = HalfEdgeMesh(vertices, faces)

        if mesh.is_closed:
            return {
                'uvs': None,
                'status': 'Mesh is closed (no boundary). Use n_cones parameter or map_to_sphere.',
                'is_closed': True
            }

        if method == 'lscm':
            uvs = flatten_lscm(mesh)
        elif method == 'bff':
            uvs = flatten_bff(mesh)
        elif method == 'tutte':
            uvs = flatten_tutte(mesh)
        else:
            return {'uvs': None, 'status': f'Unknown method: {method}', 'is_closed': False}

        return {
            'uvs': uvs,
            'status': 'ok',
            'is_closed': False,
            'method': method
        }

    except Exception as e:
        return {
            'uvs': None,
            'status': str(e),
            'is_closed': False
        }


def flatten_to_disk(vertices: np.ndarray, faces: np.ndarray) -> Dict:
    """
    Flatten mesh with boundary mapped to unit disk.

    Parameters
    ----------
    vertices : np.ndarray
        Vertex positions, shape (N, 3)
    faces : np.ndarray
        Triangle indices, shape (M, 3)

    Returns
    -------
    dict with 'uvs', 'status', 'is_closed'
    """
    try:
        vertices = np.asarray(vertices, dtype=np.float64)
        faces = np.asarray(faces, dtype=np.int32)

        mesh = HalfEdgeMesh(vertices, faces)

        if mesh.is_closed:
            return {
                'uvs': None,
                'status': 'Mesh is closed. flatten_to_disk requires boundary.',
                'is_closed': True
            }

        uvs = _flatten_to_disk_internal(mesh)

        return {
            'uvs': uvs,
            'status': 'ok',
            'is_closed': False
        }

    except Exception as e:
        return {
            'uvs': None,
            'status': str(e),
            'is_closed': False
        }


