"""Scene graph, object transforms and teaching-scale atom/molecule assemblies."""
from dataclasses import dataclass, field
import numpy as np
from cglibs.cglibs.transform import identity, translate, rotate, scale
from cglibs.cglibs.shading import PHONG, FLAT
from .geometry import  MeshData


@dataclass
class Node:
    name: str
    mesh: MeshData = None
    color: tuple = (0.30, 0.66, 0.95)
    local: np.ndarray = field(default_factory=identity)
    children: list = field(default_factory=list)
    update_fn: object = None
    unlit: bool = False
    visible: bool = True

    def add(self, *nodes):
        self.children.extend(nodes)
        return self

    def walk(self, parent=None, time=0.0):
        if not self.visible:
            return
        if self.update_fn is not None:
            self.local = self.update_fn(time)
        world = (identity() if parent is None else parent) @ self.local
        if self.mesh is not None:
            yield self, world
        for child in self.children:
            yield from child.walk(world, time)


@dataclass
class SceneObject:
    name: str
    root: Node
    position: list = field(default_factory=lambda: [0., 0., 0.])
    rotation: list = field(default_factory=lambda: [0., 0., 0.])
    scaling: list = field(default_factory=lambda: [1., 1., 1.])
    mode: int = PHONG
    color: list = field(default_factory=lambda: [0.30, 0.66, 0.95])
    vertex_colors: bool = False
    preserve_part_colors: bool = False
    visible: bool = True
    animate: bool = False
    speed: float = 1.0
    time: float = 0.0
    shininess: float = 40.0
    texture: object = None
    texture_path: str = ''
    kind: str = 'shape'

    def matrix(self):
        # Column-vector convention: local scale, then rotations, then translation.
        rx, ry, rz = self.rotation
        return (translate(self.position) @ rotate((0, 0, 1), rz)
                @ rotate((0, 1, 0), ry) @ rotate((1, 0, 0), rx) @ scale(self.scaling))

    def tick(self, dt):
        if self.animate:
            self.time += dt*self.speed


def shape_object(name, mesh):
    return SceneObject(name, Node(name, mesh))


