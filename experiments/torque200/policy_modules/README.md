# LegWheel 策略模块

默认模块 `original` 继续使用原版 Actor 及原作者核验后的真实网络图。它沿用上游 Brax 网络、已有 checkpoint 和导出。注册模块只替换独立 LegWheel 短训的 Actor 结构，沿用原版 26 维 `state`、PPO、Critic、4 维归一化动作与物理模型。

用[网页策略编辑器](../../../docs/workbench-legwheel.md#在网页编辑策略)另存的模块和随源码发布的模块遵循同一份声明格式。网页副本保存在当前工作台的数据目录中，刷新或重启服务后仍出现在策略选择器里。下列模板和 CLI 用于随源码分发的模块。创建实验时，工作台将所选结构和指纹一起冻结到实验记录中。

## 从模板新增模块

1. 将 `_template` 复制成新目录，例如 `example-policy`。编辑其 `policy.json`，确保 `id` 等于目录名，`label` 为页面显示名称。
2. 修改仿射层的 `size` 与 `activation`。支持 1 至 8 个仿射层，每层宽度 1 至 512。中间层支持 `silu` 或 `linear`，最后一层保留 8 个 `linear` 原始分布参数。前 4 个是位置参数，后 4 个是尺度参数，沿用原版 PPO 的 tanh 正态分布。
3. 如需跳连，在 `skips` 增加 `{"from": 1, "to": 2}` 形式的条目。网络输入是节点 0，`layers` 中第一项是节点 1；两端等宽，源编号小于目标编号。同一对节点只能登记一次。可将早期隐层连接到任意后续等宽层。
4. 在 `registry.json` 的 `policies` 数组加入新 ID。模块 ID 使用小写英文字母开头，只含小写英文字母、数字和短横线。以 `original` 登记的模块会被拒绝。

每个目标层先计算顺序连接的仿射输出 `z = W·h + b`，然后将各个跳连源的输出原样加到 `z`，最后应用目标激活。跳连源输出已经过自己的激活，跳连不带权重或偏置。多个输入跳连按源节点编号递增求和。

在仓库根目录核对注册结果，无需训练环境。以已登记的 `residual-mlp` 为例：

```text
python -X utf8 -m experiments.torque200.policy_modules list
python -X utf8 -m experiments.torque200.policy_modules show residual-mlp
```

开始短训前，检查 `list` 出现预期 ID 和指纹，再用 `show` 核对 `actor.layers` 中的层宽与激活，以及 `actor.edges` 中类型为 `skip` 的跳连。新模块将示例中的 `residual-mlp` 换成自己的 ID。

## 接口和兼容性

发布工具调用 `experiments.torque200.policy_modules.packaging.release_files()`，取得发行相对路径与源文件的映射。它从同一个 `registry.json` 收集已登记模块目录；增加模块时沿用现有打包入口。

- `load_policy(id, expected_fingerprint=...)` 校验已登记模块并返回不可变声明。`original` 返回 `None`，由调用方进入原有路径。
- `list_policies()` 只读取静态声明和拓扑目录。每个自定义模块的网页图来自同一份声明，`actor_dto()` 报告全连接和 identity 跳连，导出的边使用与声明相同的零基节点编号。
- 结构指纹为规范 JSON 的 SHA-256。它覆盖 schema 版本、输入尺寸、有序层宽和激活、按目标与源排序的跳连。改标签和调整跳连声明顺序只影响展示。实验记录维护模块 ID 与结构指纹，两项一起绑定到恢复的策略。
- 自定义声明不包含可执行 Python、已训练权重或归一化数据。原版作者 C++ 导出独立维护。存在额外结构的自定义策略需要对应运行时，ReLU、任意执行代码、投影跳连和不同动作空间超出本版能力。
