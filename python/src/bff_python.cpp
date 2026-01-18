#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include "bff/project/Bff.h"
#include "bff/mesh/MeshIO.h"
#include "bff/project/HoleFiller.h"
#include "bff/project/Generators.h"
#include "bff/project/ConePlacement.h"
#include "bff/project/Cutter.h"

namespace py = pybind11;
using namespace bff;

// Convert numpy arrays to PolygonSoup
bool numpyToPolygonSoup(
    py::array_t<double> vertices,
    py::array_t<int32_t> faces,
    PolygonSoup& soup,
    std::string& error)
{
    auto v = vertices.unchecked<2>();
    auto f = faces.unchecked<2>();

    // Validate shapes
    if (v.shape(1) != 3) {
        error = "Vertices must have shape (N, 3)";
        return false;
    }
    if (f.shape(1) != 3) {
        error = "Faces must have shape (M, 3)";
        return false;
    }

    // Copy vertices
    soup.positions.clear();
    soup.positions.reserve(v.shape(0));
    for (ssize_t i = 0; i < v.shape(0); i++) {
        soup.positions.emplace_back(Vector(v(i, 0), v(i, 1), v(i, 2)));
    }

    // Copy face indices (flattened)
    soup.indices.clear();
    soup.indices.reserve(f.shape(0) * 3);
    for (ssize_t i = 0; i < f.shape(0); i++) {
        soup.indices.emplace_back(static_cast<int>(f(i, 0)));
        soup.indices.emplace_back(static_cast<int>(f(i, 1)));
        soup.indices.emplace_back(static_cast<int>(f(i, 2)));
    }

    return true;
}

// Extract per-vertex UVs from mesh
// For vertices with multiple UV values (at seams), uses the first found
py::array_t<double> extractVertexUVs(const Model& model, int nInputVertices)
{
    // Allocate output array
    py::array_t<double> uvs({static_cast<ssize_t>(nInputVertices), static_cast<ssize_t>(2)});
    auto uv_ptr = uvs.mutable_unchecked<2>();

    // Initialize with zeros
    for (ssize_t i = 0; i < nInputVertices; i++) {
        uv_ptr(i, 0) = 0.0;
        uv_ptr(i, 1) = 0.0;
    }

    // Track which vertices have been visited
    std::vector<bool> visited(nInputVertices, false);

    // Iterate through all meshes in the model
    for (int m = 0; m < model.size(); m++) {
        const Mesh& mesh = model[m];
        const std::vector<int>& meshToModel = model.meshToModelMap[m];

        // Iterate through all corners to get UV data
        for (CornerCIter c = mesh.corners.begin(); c != mesh.corners.end(); c++) {
            // Get the original vertex index
            int meshVertexIdx = c->vertex()->index;
            int modelVertexIdx = meshToModel[meshVertexIdx];

            if (modelVertexIdx >= 0 && modelVertexIdx < nInputVertices && !visited[modelVertexIdx]) {
                uv_ptr(modelVertexIdx, 0) = c->uv.x;
                uv_ptr(modelVertexIdx, 1) = c->uv.y;
                visited[modelVertexIdx] = true;
            }
        }
    }

    return uvs;
}

// Prepare mesh for flattening (hole filling, generators)
void prepareMesh(Mesh& mesh, bool& isSurfaceClosed)
{
    isSurfaceClosed = false;
    int nBoundaries = static_cast<int>(mesh.boundaries.size());

    if (nBoundaries >= 1) {
        int eulerPlusBoundaries = mesh.eulerCharacteristic() + nBoundaries;

        if (eulerPlusBoundaries == 2) {
            if (nBoundaries > 1) {
                if (HoleFiller::fill(mesh)) {
                    isSurfaceClosed = true;
                }
            }
        } else {
            HoleFiller::fill(mesh, true);
            Generators::compute(mesh);
        }
    } else if (nBoundaries == 0) {
        if (mesh.eulerCharacteristic() == 2) {
            isSurfaceClosed = true;
        } else {
            Generators::compute(mesh);
        }
    }
}

// Main flatten function
py::dict flatten_impl(
    py::array_t<double> vertices,
    py::array_t<int32_t> faces,
    int n_cones,
    bool flatten_to_disk,
    bool map_to_sphere)
{
    py::dict result;
    std::string error;

    int nInputVertices = static_cast<int>(vertices.shape(0));

    // Build mesh from numpy arrays
    PolygonSoup soup;
    if (!numpyToPolygonSoup(vertices, faces, soup, error)) {
        result["status"] = error;
        return result;
    }

    // Build model
    std::vector<std::pair<int, int>> uncuttableEdges;
    Model model;
    if (!MeshIO::buildModel(uncuttableEdges, soup, model, error)) {
        result["status"] = error;
        return result;
    }

    // Process and flatten each mesh component
    std::vector<uint8_t> isSurfaceClosedVec(model.size(), 0);
    std::vector<std::vector<int>> coneIndices(model.size());

    for (int i = 0; i < model.size(); i++) {
        Mesh& mesh = model[i];

        // Prepare mesh (hole filling, generators)
        bool isClosed = false;
        prepareMesh(mesh, isClosed);
        isSurfaceClosedVec[i] = isClosed ? 1 : 0;

        // Determine number of cones
        int nConesForMesh = n_cones;
        if (isSurfaceClosedVec[i] && !map_to_sphere && n_cones < 3) {
            nConesForMesh = 8;  // Default for closed surfaces
        }

        // Create BFF solver
        BFF bff(mesh);

        if (nConesForMesh > 0) {
            // Flatten with cones
            std::vector<VertexIter> cones;
            DenseMatrix coneAngles(bff.data->iN);
            int S = std::min(nConesForMesh, static_cast<int>(mesh.vertices.size()) - bff.data->bN);

            if (ConePlacement::findConesAndPrescribeAngles(S, cones, coneAngles, bff.data, mesh) ==
                ConePlacement::ErrorCode::ok) {
                if (!isSurfaceClosedVec[i] || cones.size() > 0) {
                    Cutter::cut(cones, mesh);
                    bff.flattenWithCones(coneAngles, true);
                }

                // Store cone indices
                for (auto& c : cones) {
                    coneIndices[i].push_back(model.meshToModelMap[i][c->index]);
                }
            }
        } else {
            if (isSurfaceClosedVec[i]) {
                if (map_to_sphere) {
                    bff.mapToSphere();
                } else {
                    result["status"] = "Surface is closed. Specify n_cones or use map_to_sphere=True";
                    return result;
                }
            } else {
                if (flatten_to_disk) {
                    bff.flattenToDisk();
                } else {
                    DenseMatrix u(bff.data->bN);
                    bff.flatten(u, true);
                }
                mesh.projectUvsToPcaAxis();
            }
        }

        // Check for errors
        if (bff.status != BFF::ErrorCode::ok) {
            result["status"] = "Factorization failed";
            return result;
        }
    }

    // Extract UVs
    result["uvs"] = extractVertexUVs(model, nInputVertices);
    result["is_closed"] = isSurfaceClosedVec.size() > 0 ? (isSurfaceClosedVec[0] != 0) : false;

    // Flatten cone indices from all components
    std::vector<int> allConeIndices;
    for (const auto& ci : coneIndices) {
        allConeIndices.insert(allConeIndices.end(), ci.begin(), ci.end());
    }
    result["cone_vertices"] = allConeIndices;
    result["status"] = "ok";

    return result;
}

// Flatten with custom cone angles
py::dict flatten_with_cones_impl(
    py::array_t<double> vertices,
    py::array_t<int32_t> faces,
    py::array_t<double> cone_angles)
{
    py::dict result;
    std::string error;

    int nInputVertices = static_cast<int>(vertices.shape(0));

    // Build mesh from numpy arrays
    PolygonSoup soup;
    if (!numpyToPolygonSoup(vertices, faces, soup, error)) {
        result["status"] = error;
        return result;
    }

    // Build model
    std::vector<std::pair<int, int>> uncuttableEdges;
    Model model;
    if (!MeshIO::buildModel(uncuttableEdges, soup, model, error)) {
        result["status"] = error;
        return result;
    }

    if (model.size() != 1) {
        result["status"] = "flatten_with_cones only supports single-component meshes";
        return result;
    }

    Mesh& mesh = model[0];
    bool isSurfaceClosed;
    prepareMesh(mesh, isSurfaceClosed);

    BFF bff(mesh);

    // Copy cone angles
    auto angles = cone_angles.unchecked<1>();
    DenseMatrix C(bff.data->iN);
    for (ssize_t i = 0; i < std::min(angles.shape(0), static_cast<ssize_t>(bff.data->iN)); i++) {
        C(i) = angles(i);
    }

    bff.flattenWithCones(C, true);

    if (bff.status != BFF::ErrorCode::ok) {
        result["status"] = "Factorization failed";
        return result;
    }

    mesh.projectUvsToPcaAxis();

    result["uvs"] = extractVertexUVs(model, nInputVertices);
    result["is_closed"] = isSurfaceClosed;
    result["cone_vertices"] = std::vector<int>();
    result["status"] = "ok";

    return result;
}

PYBIND11_MODULE(bff_core, m) {
    m.doc() = "Boundary First Flattening - Python bindings for conformal mesh parameterization";

    m.def("flatten", &flatten_impl,
          py::arg("vertices"),
          py::arg("faces"),
          py::arg("n_cones") = 0,
          py::arg("flatten_to_disk") = false,
          py::arg("map_to_sphere") = false,
          R"doc(
          Flatten a triangle mesh using Boundary First Flattening.

          Parameters
          ----------
          vertices : ndarray, shape (N, 3)
              Vertex positions as float64.
          faces : ndarray, shape (M, 3)
              Triangle face indices as int32.
          n_cones : int, optional
              Number of cone singularities to place. Default 0 uses automatic.
          flatten_to_disk : bool, optional
              Map boundary to unit circle. Default False.
          map_to_sphere : bool, optional
              Map closed genus-0 surface to sphere. Default False.

          Returns
          -------
          dict
              Result dictionary containing:
              - 'uvs': (N, 2) per-vertex UV coordinates
              - 'is_closed': bool, whether input was closed
              - 'cone_vertices': list of cone vertex indices
              - 'status': 'ok' or error message
          )doc");

    m.def("flatten_with_cones", &flatten_with_cones_impl,
          py::arg("vertices"),
          py::arg("faces"),
          py::arg("cone_angles"),
          R"doc(
          Flatten a triangle mesh with prescribed cone angles.

          Parameters
          ----------
          vertices : ndarray, shape (N, 3)
              Vertex positions as float64.
          faces : ndarray, shape (M, 3)
              Triangle face indices as int32.
          cone_angles : ndarray, shape (K,)
              Cone angles for interior vertices.

          Returns
          -------
          dict
              Result dictionary (same as flatten).
          )doc");
}
