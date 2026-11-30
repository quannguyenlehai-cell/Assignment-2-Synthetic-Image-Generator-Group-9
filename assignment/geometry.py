"""CPU geometry: indexed triangles with position, color, normal and UV attributes.

All generated meshes are centered near the origin. Y is up for solids; 2D
shapes and z=f(x,y) use the XY plane. No OpenGL calls belong in this module.
"""
from dataclasses import dataclass
import ast
import operator
from pathlib import Path
import numpy as np
import trimesh

def unit(v):
    v = np.asarray(v, dtype=np.float64)
    length = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(length, 1e-12)


def vertex_normals(vertices, faces):
    """Area-weighted average of adjacent triangle normals."""
    n = np.zeros_like(vertices, dtype=np.float64)
    p = vertices[faces]
    face_n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    for k in range(3):
        np.add.at(n, faces[:, k], face_n)
    missing = np.linalg.norm(n, axis=1) < 1e-12
    n[missing] = (0, 0, 1)
    return unit(n)


def planar_uv(vertices):
    """Fallback for imported models without UV: project onto two longest axes."""
    axes = np.argsort(np.ptp(vertices, axis=0))[-2:]
    xy = vertices[:, axes]
    return (xy - xy.min(axis=0)) / np.maximum(np.ptp(xy, axis=0), 1e-9)


@dataclass
class MeshData:
    positions: np.ndarray
    indices: np.ndarray
    normals: np.ndarray = None
    uvs: np.ndarray = None
    colors: np.ndarray = None

    def __post_init__(self):
        self.positions = np.ascontiguousarray(self.positions, dtype=np.float32)
        self.indices = np.ascontiguousarray(self.indices, dtype=np.uint32).reshape(-1, 3)
        p, f = self.positions, self.indices
        if p.ndim != 2 or p.shape[1] != 3 or len(p) < 3 or not len(f):
            raise ValueError('A mesh needs 3D vertices and triangle faces.')
        if not np.isfinite(p).all() or f.max() >= len(p):
            raise ValueError('Invalid vertex or face data.')
        if self.normals is None:
            self.normals = vertex_normals(p, f)
        if self.uvs is None:
            self.uvs = planar_uv(p)
        if self.colors is None:
            self.colors = 0.25 + 0.7 * (p - p.min(axis=0)) / np.maximum(np.ptp(p, axis=0), 1e-8)
        for name, width in [('normals', 3), ('uvs', 2), ('colors', 3)]:
            value = np.ascontiguousarray(getattr(self, name), dtype=np.float32)
            if value.shape != (len(p), width) or not np.isfinite(value).all():
                raise ValueError(f'Invalid {name}.')
            setattr(self, name, value)







def import_model(filename):
    """Load OBJ/PLY, bake scene transforms, retain normals/colors/UV if present.

    Import each mesh as one part so UV/material boundaries are not collapsed.
    All parts are centered/scaled together. Texture image selection is explicit
    in the GUI; source material images are not loaded automatically.
    """

    path = Path(filename).expanduser()
    if path.suffix.lower() not in ('.obj', '.ply'):
        raise ValueError('Choose an .obj or .ply mesh file.')
    if not path.is_file():
        raise FileNotFoundError(str(path))
    scene = trimesh.load(str(path), force='scene', process=False)
    meshes = []
    for node in scene.graph.nodes_geometry:
        transform, key = scene.graph[node]
        mesh = scene.geometry[key]
        if not isinstance(mesh, trimesh.Trimesh) or not len(mesh.faces):
            continue
        mesh = mesh.copy(); mesh.apply_transform(transform)
        meshes.append(mesh)
    if not meshes:
        raise ValueError('The file contains no triangle mesh (point clouds are unsupported).')
    if sum(len(m.faces) for m in meshes) > 2_000_000:
        raise ValueError('Use a model with at most 2 million triangles.')
    all_bounds = np.asarray([m.bounds for m in meshes])
    lo, hi = all_bounds[:, 0].min(axis=0), all_bounds[:, 1].max(axis=0)
    center = (lo+hi)/2; factor = 2/max(float(np.max(hi-lo)), 1e-8)
    parts = []
    for mesh in meshes:
        positions = (mesh.vertices-center)*factor
        uv = getattr(mesh.visual, 'uv', None)
        colors = None
        if mesh.visual.kind in ('vertex', 'face'):
            # Expanding face colors prevents their interpolation across hard borders.
            if mesh.visual.kind == 'face':
                pos = positions[mesh.faces].reshape(-1, 3)
                normals = np.repeat(mesh.face_normals, 3, axis=0)
                cols = np.repeat(mesh.visual.face_colors[:, :3]/255, 3, axis=0)
                tex = uv[mesh.faces].reshape(-1, 2) if uv is not None else None
                parts.append(MeshData(pos, np.arange(len(pos)).reshape(-1, 3), normals, tex, cols))
                continue
            colors = mesh.visual.vertex_colors[:, :3]/255
        parts.append(MeshData(positions, mesh.faces, mesh.vertex_normals, uv, colors))
    return parts
