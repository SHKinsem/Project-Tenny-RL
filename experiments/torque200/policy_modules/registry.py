"""Validate and freeze the shared training and website network declaration."""

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import re


DEFAULT_POLICY_ID = "original"
INPUT_SIZE = 26
ACTION_SIZE = 4
SCHEMA_VERSION = 1
_REGISTRY_ROOT = Path(__file__).resolve().parent
_ID = re.compile(r"[a-z][a-z0-9-]{0,39}\Z")
_ACTIVATIONS = {"silu", "linear"}
_MAX_JSON_BYTES = 16 * 1024


@dataclass(frozen=True, slots=True)
class LayerSpec:
    size: int
    activation: str


@dataclass(frozen=True, slots=True)
class PolicySpec:
    id: str
    label: str
    input_size: int
    layers: tuple[LayerSpec, ...]
    skips: tuple[tuple[int, int], ...]

    @property
    def output_size(self):
        return self.layers[-1].size

    def _architecture(self):
        return {"schemaVersion": SCHEMA_VERSION, "inputSize": self.input_size,
                "layers": [{"size": row.size, "activation": row.activation} for row in self.layers],
                "skips": [{"from": source, "to": target} for source, target in self.skips]}

    @property
    def fingerprint(self):
        canonical = json.dumps(self._architecture(), sort_keys=True, separators=(",", ":"))
        return sha256(canonical.encode("utf-8")).hexdigest()

    def to_dict(self):
        return {"id": self.id, "label": self.label, **self._architecture()}

    def actor_dto(self):
        layers = [dict(index=0, kind="input", size=self.input_size, activation=None, key="state")]
        layers.extend(dict(index=index, kind="dense", size=layer.size, activation=layer.activation)
                      for index, layer in enumerate(self.layers, 1))
        edges = [{"from": previous["index"], "to": layer["index"], "kind": "dense",
                  "parameters": (previous["size"] + 1) * layer["size"]}
                 for previous, layer in zip(layers, layers[1:])]
        edges.extend({"from": source, "to": target, "kind": "skip", "parameters": 0,
                      "merge": "preactivation-add", "mapping": "identity"} for source, target in self.skips)
        return dict(source="registered", moduleId=self.id, architectureSha256=self.fingerprint, layers=layers, edges=edges,
                    normalization=dict(kind="running-standardization"),
                    trainingDistribution=dict(kind="tanh-normal", scaleFormula="softplus(raw_scale) + 0.001"),
                    outputGroups=[dict(id="location", label="动作分布位置参数", start=0, count=ACTION_SIZE,
                                       activation="tanh", usedByDeployment=True),
                                  dict(id="scale", label="训练分布尺度参数", start=ACTION_SIZE, count=ACTION_SIZE,
                                       activation="softplus", usedByDeployment=False)])


def _module_id(value):
    if not isinstance(value, str) or not _ID.fullmatch(value):
        raise ValueError("无效的策略模块 ID。")
    return value


def _schema(value, keys):
    return (isinstance(value, dict) and set(value) == keys
            and type(value["schemaVersion"]) is int and value["schemaVersion"] == SCHEMA_VERSION)


def parse_policy(value, *, expected_id=None):
    """Validate a versioned, declarative Actor without loading any ML module."""
    if not _schema(value, {"schemaVersion", "id", "label", "inputSize", "layers", "skips"}):
        raise ValueError("不支持的策略模块声明格式。")
    identifier, label = _module_id(value["id"]), value["label"]
    if identifier == DEFAULT_POLICY_ID or (expected_id is not None and identifier != expected_id):
        raise ValueError("策略模块 ID 与登记不一致或使用了原版保留 ID。")
    if not isinstance(label, str) or not 0 < len(label.strip()) <= 80 or not label.isprintable():
        raise ValueError("策略模块名称无效。")
    if type(value["inputSize"]) is not int or value["inputSize"] != INPUT_SIZE:
        raise ValueError("策略模块必须使用原版 26 维 Actor 观测。")
    rows = value["layers"]
    if not isinstance(rows, list) or not 1 <= len(rows) <= 8:
        raise ValueError("策略模块须定义 1 到 8 个仿射层。")
    layers = []
    for row in rows:
        if (not isinstance(row, dict) or set(row) != {"size", "activation"} or type(row["size"]) is not int
                or not 1 <= row["size"] <= 512 or not isinstance(row["activation"], str)
                or row["activation"] not in _ACTIVATIONS):
            raise ValueError("策略层宽须在 1 到 512 之间，激活须为 silu 或 linear。")
        layers.append(LayerSpec(row["size"], row["activation"]))
    if layers[-1] != LayerSpec(2 * ACTION_SIZE, "linear"):
        raise ValueError("策略输出须为 8 个 linear 分布参数。")

    skips = set()
    widths = [INPUT_SIZE, *(layer.size for layer in layers)]
    if not isinstance(value["skips"], list):
        raise ValueError("跳连必须是有序网络中的边列表。")
    for edge in value["skips"]:
        if not isinstance(edge, dict) or set(edge) != {"from", "to"}:
            raise ValueError("跳连须指定源节点和目标节点。")
        source, target = edge["from"], edge["to"]
        if (type(source) is not int or type(target) is not int or not 0 <= source < target < len(widths)
                or widths[source] != widths[target]):
            raise ValueError("恒等跳连必须连接等宽的先前节点与后续节点。")
        if (source, target) in skips:
            raise ValueError("策略跳连不能重复登记。")
        skips.add((source, target))
    ordered = tuple(sorted(skips, key=lambda edge: (edge[1], edge[0])))
    return PolicySpec(identifier, label.strip(), INPUT_SIZE, tuple(layers), ordered)


def _reject_duplicates(rows):
    value = dict(rows)
    if len(value) != len(rows):
        raise ValueError("策略模块 JSON 含重复字段。")
    return value


def _read_document(path):
    if path.resolve().parent != path.parent or path.is_symlink():
        raise ValueError("策略模块声明必须是发布目录内的普通文件。")
    with path.open("rb") as stream:
        raw = stream.read(_MAX_JSON_BYTES + 1)
    if len(raw) > _MAX_JSON_BYTES:
        raise ValueError("策略模块声明超过读取上限。")
    return json.loads(raw, object_pairs_hook=_reject_duplicates)


def _registered_ids(root=None):
    register = _read_document((root if root is not None else _REGISTRY_ROOT) / "registry.json")
    if not _schema(register, {"schemaVersion", "policies"}) or not isinstance(register["policies"], list):
        raise ValueError("策略模块登记清单格式不受支持。")
    ids = [_module_id(value) for value in register["policies"]]
    if DEFAULT_POLICY_ID in ids or len(set(ids)) != len(ids):
        raise ValueError("策略模块登记包含重复或原版保留 ID。")
    return ids


def _registered_policy(identifier):
    return parse_policy(_read_document(_REGISTRY_ROOT / identifier / "policy.json"), expected_id=identifier)


def load_policy(policy_id, *, expected_fingerprint=None):
    """Load an allowlisted declaration and optionally require its frozen identity."""
    identifier = _module_id(policy_id)
    if identifier == DEFAULT_POLICY_ID:
        if expected_fingerprint is not None:
            raise ValueError("原版策略没有注册模块结构指纹。")
        return None
    if identifier not in _registered_ids():
        raise ValueError("未登记的策略模块。")
    policy = _registered_policy(identifier)
    if expected_fingerprint is not None and policy.fingerprint != expected_fingerprint:
        raise ValueError("策略模块结构指纹已变化。")
    return policy


def list_policies(*, warnings=None):
    """Return the static catalog without importing any actor implementations."""
    baseline = dict(id=DEFAULT_POLICY_ID, label="原版 Actor", fingerprint=None, source="original")
    entries = [baseline]
    for identifier in _registered_ids():
        try:
            spec = _registered_policy(identifier)
        except (OSError, ValueError):
            if warnings is None:
                raise
            warnings.append({"id": identifier, "code": "installed_policy_unavailable"})
            continue
        entries.append(dict(id=spec.id, label=spec.label, fingerprint=spec.fingerprint,
                            source="registered", actor=spec.actor_dto()))
    return entries
