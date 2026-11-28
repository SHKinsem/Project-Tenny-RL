"""Verify trial-drive geometry against the real original MuJoCo model."""

from base64 import b64decode
from importlib.util import find_spec
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]
ASSET = ROOT / "reference/mujoco_legwheel_rl_public/assets/legwheel_robot2_stl_nolinkage6_terrain.xml"
AVAILABLE = find_spec("mujoco") is not None and ASSET.is_file()


@unittest.skipUnless(AVAILABLE, "requires MuJoCo and the original test plant")
class DrivePoseTests(unittest.TestCase):
    def setUp(self):
        import mujoco
        from experiments.torque200.workbench_drive_pose import DrivePose

        self.mujoco = mujoco
        self.model = mujoco.MjModel.from_xml_path(str(ASSET))
        self.view = DrivePose(self.model, mujoco)

    def test_scene_uses_real_compiled_meshes_and_floor(self):
        scene = self.view.scene()
        self.assertEqual(scene["upAxis"], "z")
        self.assertEqual(scene["groundZ"], self.model.geom("floor").pos[2])
        self.assertEqual(len(scene["meshes"]), 7)
        for row in scene["meshes"]:
            mesh = int(self.model.geom(row["name"]).dataid[0])
            self.assertEqual(row["vertexCount"], self.model.mesh_vertnum[mesh])
            self.assertEqual(row["indexCount"], 3 * self.model.mesh_facenum[mesh])

    def test_base64_preserves_real_pose_and_world_translation(self):
        import numpy as np

        data = self.mujoco.MjData(self.model)
        qpos = data.qpos.copy()
        qpos[7], qpos[9], qpos[10], qpos[12] = -.25, 1.8, -.12, -.9
        start = qpos.copy()
        packet = self.view.encode(qpos)
        self.assertEqual(len(packet), 448)
        actual = np.frombuffer(b64decode(packet, validate=True), dtype="<f4").reshape(7, 12)
        np.testing.assert_array_equal(qpos, start)

        data.qpos[:] = qpos
        self.mujoco.mj_forward(self.model, data)
        ids = [self.model.geom(mesh["name"]).id for mesh in self.view.scene()["meshes"]]
        np.testing.assert_allclose(actual[:, :3], data.geom_xpos[ids], rtol=0, atol=1e-7)
        np.testing.assert_allclose(actual[:, 3:], data.geom_xmat[ids], rtol=0, atol=1e-7)
        qpos[0] += 2.125
        moved = np.asarray(self.view.transforms(qpos)).reshape(7, 12)
        np.testing.assert_allclose(moved[:, 0] - actual[:, 0], 2.125, rtol=0, atol=1e-7)
        np.testing.assert_allclose(moved[:, 3:], actual[:, 3:], rtol=0, atol=1e-7)

    def test_rejects_invalid_pose_and_does_not_emit_a_fake_floor(self):
        import numpy as np
        from experiments.torque200.workbench_drive_pose import DrivePose

        with self.assertRaisesRegex(ValueError, "coordinates"):
            self.view.transforms(np.full(self.model.nq, np.nan))
        self.model.geom_type[self.model.geom("floor").id] = self.mujoco.mjtGeom.mjGEOM_BOX
        with self.assertRaisesRegex(ValueError, "world floor"):
            DrivePose(self.model, self.mujoco)


if __name__ == "__main__":
    unittest.main()
