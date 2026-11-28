"""Compiled MuJoCo visual meshes and world poses for browser rendering."""

from base64 import b64encode

import numpy as np


VISUAL_GEOMS = (
    ("root_geom", .76),
    ("thigh_left_geom", .52), ("thigh_right_geom", .52),
    ("calf_left_geom", .64), ("calf_right_geom", .64),
    ("wheel_left_geom", .27), ("wheel_right_geom", .27),
)


def _encode(array, dtype):
    return b64encode(np.ascontiguousarray(array, dtype=dtype)).decode("ascii")


class PoseScene:
    """The immutable mesh payload is separate from the 7 rigid transforms."""

    def __init__(self, model, mujoco):
        self.model, self.mujoco = model, mujoco
        geom_ids = []
        meshes = []
        for name, gray in VISUAL_GEOMS:
            geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
            if geom < 0 or model.geom_type[geom] != mujoco.mjtGeom.mjGEOM_MESH:
                raise ValueError(f"Browser preview needs visual mesh {name}")
            mesh = int(model.geom_dataid[geom])
            if not 0 <= mesh < model.nmesh:
                raise ValueError(f"Missing compiled mesh for {name}")
            vert_start, face_start = model.mesh_vertadr[mesh], model.mesh_faceadr[mesh]
            vert_count, face_count = int(model.mesh_vertnum[mesh]), int(model.mesh_facenum[mesh])
            if not 0 < vert_count <= 65536 or not 0 < face_count <= 131072:
                raise ValueError(f"Browser preview mesh exceeds supported size: {name}")
            vertices = model.mesh_vert[vert_start:vert_start + vert_count]
            faces = model.mesh_face[face_start:face_start + face_count]
            if (vertices.shape != (vert_count, 3) or faces.shape != (face_count, 3)
                    or not np.isfinite(vertices).all() or faces.min() < 0 or faces.max() >= vert_count):
                raise ValueError(f"Invalid compiled mesh for {name}")
            meshes.append(dict(name=name, gray=gray, vertexCount=vert_count, indexCount=face_count * 3,
                               vertices=_encode(vertices, "<f4"), indices=_encode(faces, "<u4")))
            geom_ids.append(geom)
        self.payload = dict(schemaVersion=1, upAxis="z", meshes=meshes)
        self.geom_ids = np.array(geom_ids, dtype=np.intp)

    def transforms(self, data):
        # MuJoCo combines each geom's body-local pose with the compiler's mesh
        # origin and alignment. Its compiled vertices use this geom-local frame.
        self.mujoco.mj_kinematics(self.model, data)
        return np.column_stack((data.geom_xpos[self.geom_ids], data.geom_xmat[self.geom_ids])).ravel().tolist()
