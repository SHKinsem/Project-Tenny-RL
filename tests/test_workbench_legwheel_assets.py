"""The original robot asset boundary, exercised against the reviewed checkout."""

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/torque200"))
from workbench_legwheel_assets import ENTRYPOINT, LegwheelAssets, verify_materialized


REFERENCE = ROOT / "reference"
SOURCE = REFERENCE / "mujoco_legwheel_rl_public"


@unittest.skipUnless((SOURCE / "assets" / ENTRYPOINT).is_file(), "original robot checkout unavailable")
class OriginalAssetTests(unittest.TestCase):
    def setUp(self):
        self.assets = LegwheelAssets(REFERENCE)
        self.manifest = self.assets.describe()

    def test_interface_dimensions_and_execution_order_from_verified_original(self):
        interface = self.manifest["interface"]
        actor = interface["observation"]["actor"]
        critic = interface["observation"]["critic"]
        action = interface["action"]
        self.assertEqual((actor["size"], critic["size"], action["size"]), (26, 55, 4))
        self.assertEqual(actor["fields"], critic["fields"][:26])
        self.assertEqual(actor["fields"][11]["name"], "wheel_left_common_position_error")
        self.assertEqual(actor["fields"][20]["name"], "wheel_residual_t_minus_2_left")
        self.assertEqual(critic["fields"][47]["unit"], "m/s")
        self.assertEqual(critic["fields"][48]["name"], "clean_base_local_forward_velocity")
        actuators = interface["actuators"]
        self.assertEqual([row["name"] for row in actuators], [row["actuator"] for row in action["fields"]])
        self.assertEqual(actuators[2]["ctrlRange"], [-.04, .04])
        self.assertEqual(actuators[2]["softwareTorqueLimitNm"], .0295)
        self.assertEqual([row["targetUnit"] for row in action["fields"]], ["rad", "rad", "rad/s", "rad/s"])
        self.assertEqual(len(interface["sensors"]), 16)
        self.assertEqual(interface["sensorValues"], 32)
        self.assertEqual((interface["controlHz"], interface["physicsHz"]), (100, 400))

    def test_network_is_read_from_export_and_current_short_training_sources(self):
        network = self.assets.describe_network(ROOT / "tasks/training_smoke.py")
        actor, critic = network["actor"], network["critic"]
        self.assertEqual(actor["checkpoint"], "ckpts/newobs-norecovery/000403660800")
        self.assertEqual([row["size"] for row in actor["layers"]], [26, 64, 64, 8])
        self.assertEqual([row["activation"] for row in actor["layers"]], [None, "silu", "silu", "linear"])
        self.assertEqual(sum(edge["parameters"] for edge in actor["edges"]), 6408)
        self.assertEqual(actor["normalization"]["mean"][0], 0.000322)
        self.assertTrue(all(std > 0 for std in actor["normalization"]["std"]))
        self.assertEqual(len(actor["normalization"]["std"]), 26)
        self.assertEqual([(row["start"], row["count"], row["usedByDeployment"]) for row in actor["outputGroups"]],
                         [(0, 4, True), (4, 4, False)])
        self.assertEqual([row["size"] for row in critic["layers"]], [55, 512, 512, 512, 512, 1])
        self.assertEqual(critic["layers"][0]["key"], "privileged_state")
        self.assertNotIn("network", self.assets.describe())

    def test_network_rejects_changed_current_training_config_without_changing_assets(self):
        script = ROOT / "tasks/training_smoke.py"
        with TemporaryDirectory() as tmp:
            copied = Path(tmp) / "training_smoke.py"
            copied.write_bytes(script.read_bytes())
            self.assets.describe_network(copied)
            edited = script.read_text(encoding="utf-8").replace("[512, 512, 512, 512]", "[256, 256]")
            copied.write_text(edited, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "short training network evidence differs"):
                self.assets.describe_network(copied)
        self.assertEqual(self.assets.describe(), self.manifest)

    def test_required_dependencies_include_actual_heightfield_not_commented_reference(self):
        files = {row["path"]: row for row in self.manifest["files"]}
        self.assertEqual(len(files), 12)
        self.assertEqual(sum(name.endswith(".stl") for name in files), 7)
        self.assertIn("martian_gray_100x100_bndblur.png", files)
        self.assertNotIn("martian.png", files)
        self.assertIn("common/skybox.xml", files)
        self.assertNotIn(str(SOURCE), json.dumps(self.manifest))
        self.assertEqual(self.assets.verify_selection(list(reversed(self.manifest["files"]))), self.manifest)

    def test_selection_requires_every_exact_file_and_rejects_duplicate_or_wrong_input(self):
        files = self.manifest["files"]
        wrong_hash = [dict(files[0], sha256="0" * 64), *files[1:]]
        escaped = [dict(files[0], path="../" + files[0]["path"]), *files[1:]]
        bool_size = [dict(files[0], bytes=True), *files[1:]]
        for invalid in (files[:-1], [files[0], *files[:-1]], wrong_hash, escaped, bool_size, "fake"):
            with self.subTest(selection=type(invalid)):
                with self.assertRaises(ValueError):
                    self.assets.verify_selection(invalid)

    def test_builtin_and_verified_import_reuse_identity_and_copy_exact_bytes(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            first, second = root / "first", root / "second"
            first.mkdir()
            second.mkdir()
            builtin = self.assets.materialize(first)
            imported = self.assets.materialize(second, self.manifest["files"])
            self.assertEqual(builtin, imported)
            self.assertEqual(verify_materialized(first, builtin), (first / "assets" / ENTRYPOINT).resolve())
            self.assertEqual(verify_materialized(second, imported), (second / "assets" / ENTRYPOINT).resolve())
            for file in self.manifest["files"]:
                for job in (first, second):
                    copied = (job / "assets" / file["path"]).read_bytes()
                    self.assertEqual(hashlib.sha256(copied).hexdigest(), file["sha256"])
            with self.assertRaisesRegex(ValueError, "already isolated"):
                self.assets.materialize(first)
            mesh = second / "assets/meshes6/root.stl"
            mesh.write_bytes(mesh.read_bytes() + b"altered")
            with self.assertRaisesRegex(ValueError, "differs from the verified template"):
                verify_materialized(second, imported)

    def test_reject_mismatch_before_creating_any_target(self):
        with TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                self.assets.materialize(tmp, [])
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_template_cache_does_not_mask_source_changes_or_leak_mutable_response(self):
        copied_manifest = deepcopy(self.manifest)
        self.manifest["files"].clear()
        self.assertEqual(self.assets.describe(), copied_manifest)
        with TemporaryDirectory() as tmp:
            isolated = Path(tmp)
            source = isolated / SOURCE.name
            source.mkdir()
            self.assets.materialize(source)
            for row in copied_manifest["interfaceSources"]:
                output = source / row["path"]
                output.parent.mkdir(parents=True, exist_ok=True)
                output.write_bytes((SOURCE / row["path"]).read_bytes())
            clone = LegwheelAssets(isolated)
            self.assertEqual(clone.describe(), copied_manifest)
            path = source / "legwheel/config.py"
            path.write_bytes(path.read_bytes() + b"\n# changed source\n")
            with self.assertRaisesRegex(ValueError, "different revision"):
                clone.describe()


if __name__ == "__main__":
    unittest.main()
