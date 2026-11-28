"""Static module registration, rejection and graph identity without JAX."""

from copy import deepcopy
from dataclasses import FrozenInstanceError
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from experiments.torque200.policy_modules import DEFAULT_POLICY_ID, list_policies, load_policy, parse_policy
from experiments.torque200.policy_modules import registry


ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "experiments/torque200/policy_modules/_template/policy.json"


class PolicyModuleTests(unittest.TestCase):
    def setUp(self):
        self.document = json.loads(TEMPLATE.read_bytes())

    def temp_catalog(self):
        root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.enterContext(patch.object(registry, "_REGISTRY_ROOT", root))
        return root

    def test_template_compiles_dto_and_frozen_declaration(self):
        template = parse_policy(self.document)
        self.assertEqual(template.input_size, 26)
        self.assertEqual(template.output_size, 8)
        self.assertEqual(template.to_dict(), self.document)
        with self.assertRaises(FrozenInstanceError):
            template.layers[0].size = 17
        actor = template.actor_dto()
        self.assertEqual([layer["size"] for layer in actor["layers"]], [26, 32, 32, 8])
        self.assertEqual(actor["layers"][0]["key"], "state")
        self.assertEqual(sum(edge["parameters"] for edge in actor["edges"]), 2184)
        self.assertEqual([(group["start"], group["count"]) for group in actor["outputGroups"]], [(0, 4), (4, 4)])

    def test_identity_skip_and_fingerprint_share_canonical_semantics(self):
        three_hidden = [*self.document["layers"][:2], {"size": 32, "activation": "linear"}, self.document["layers"][-1]]
        self.document.update(layers=three_hidden, skips=[{"from": 2, "to": 3}, {"from": 1, "to": 3}])
        spec = parse_policy(self.document)
        skips = [edge for edge in spec.actor_dto()["edges"] if edge["kind"] == "skip"]
        self.assertEqual(spec.skips, ((1, 3), (2, 3)))
        self.assertEqual(skips[0], {"from": 1, "to": 3, "kind": "skip", "parameters": 0,
                                    "merge": "preactivation-add", "mapping": "identity"})
        self.assertEqual(spec.fingerprint, parse_policy(dict(self.document, id="other-policy", label="Renamed",
                                                            skips=list(reversed(self.document["skips"])))).fingerprint)
        self.assertNotEqual(spec.fingerprint, parse_policy(dict(self.document, skips=[])).fingerprint)

    def test_reject_unsupported_layers_nonidentity_or_nonforward_edges(self):
        broken = [dict(self.document, inputSize=27), dict(self.document, schemaVersion=True),
                  dict(self.document, layers=[{"size": 8, "activation": "silu"}]),
                  dict(self.document, skips=[{"from": 0, "to": 2}]),
                  dict(self.document, skips=[{"from": 2, "to": 1}]),
                  dict(self.document, skips=[{"from": 1, "to": 2}, {"from": 1, "to": 2}]),
                  dict(self.document, skips=[{"from": 1, "to": 2, "scale": 2.}]),
                  dict(self.document, skips=[{"from": True, "to": 2}]),
                  dict(self.document, id="../not-installed"), dict(self.document, id=DEFAULT_POLICY_ID),
                  dict(self.document, forward="module.py")]
        for document in broken:
            with self.subTest(document=document), self.assertRaises(ValueError):
                parse_policy(document)

    def test_registered_ids_freeze_identity_and_unlisted_files_do_not_load(self):
        root = self.temp_catalog()
        identifier = self.document["id"]
        module = root / identifier
        module.mkdir()
        (module / "policy.json").write_text(json.dumps(self.document), encoding="utf-8")
        registration = root / "registry.json"
        registration.write_text('{"schemaVersion":1,"policies":[]}', encoding="utf-8")
        self.assertIsNone(load_policy(DEFAULT_POLICY_ID))
        with self.assertRaisesRegex(ValueError, "未登记"):
            load_policy(identifier)
        registration.write_text(json.dumps(dict(schemaVersion=1, policies=[identifier])), encoding="utf-8")
        spec = load_policy(identifier)
        self.assertEqual(spec, load_policy(identifier, expected_fingerprint=spec.fingerprint))
        self.assertEqual(list_policies()[1]["actor"], spec.actor_dto())
        with self.assertRaisesRegex(ValueError, "结构指纹"):
            load_policy(identifier, expected_fingerprint="0" * 64)
        changed = deepcopy(self.document)
        changed["layers"][0]["size"] = 31
        (module / "policy.json").write_text(json.dumps(changed), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "结构指纹"):
            load_policy(identifier, expected_fingerprint=spec.fingerprint)

    def test_duplicate_registration_does_not_change_native_original_loader(self):
        root = self.temp_catalog()
        (root / "registry.json").write_text('{"schemaVersion":1,"policies":["module","module"]}', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "重复"):
            list_policies()
        self.assertIsNone(load_policy(DEFAULT_POLICY_ID))

    def test_catalog_does_not_import_training_runtime(self):
        result = subprocess.run([sys.executable, "-c",
            "import sys; from experiments.torque200.policy_modules import list_policies; list_policies(); "
            "assert not {'jax', 'flax', 'mujoco', 'brax', 'numpy'}.intersection(sys.modules)"],
            cwd=ROOT, capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
