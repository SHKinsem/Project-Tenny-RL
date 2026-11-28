"""Display-only geometry for the independent LegWheel drive simulator."""

import math

import numpy as np

if __package__:
    from .workbench_pose import PoseScene, _encode
else:
    from workbench_pose import PoseScene, _encode


class DrivePose:
    """Use the active MuJoCo model without advancing or changing its world."""

    def __init__(self, model, mujoco):
        self._view = PoseScene(model, mujoco)
        self._data = mujoco.MjData(model)
        floor = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        if (floor < 0 or model.geom_type[floor] != mujoco.mjtGeom.mjGEOM_PLANE
                or model.geom_bodyid[floor] != 0):
            raise ValueError("The drive model must have a fixed world floor plane")
        mujoco.mj_kinematics(model, self._data)
        ground_z = float(self._data.geom_xpos[floor, 2])
        normal = self._data.geom_xmat[floor].reshape(3, 3)[:, 2]
        if not math.isfinite(ground_z) or not np.allclose(normal, (0., 0., 1.), rtol=0., atol=1e-8):
            raise ValueError("The drive floor must be a horizontal plane")
        self._scene = dict(self._view.payload, groundZ=ground_z)

    def scene(self):
        return self._scene

    def transforms(self, qpos):
        qpos = np.asarray(qpos)
        if qpos.shape != self._data.qpos.shape or not np.isfinite(qpos).all():
            raise ValueError("Invalid drive pose coordinates")
        self._data.qpos[:] = qpos
        return self._view.transforms(self._data)

    def encode(self, qpos):
        return _encode(self.transforms(qpos), "<f4")
