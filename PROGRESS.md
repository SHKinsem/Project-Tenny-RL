# 工作台与实验交接

更新于 2026-11-28。首页恢复为 11 月 17 日发行的训练监控工作台，可查看训练曲线、历史数据与仿真预览。恢复分支为 `codex/restore-training-monitor-20261128`。实验流程首页、模型比较与后续界面改动的完整源码已在本地提交 `e9b9050`，分支为 `codex/archive-workbench-20261128`。

## 接手入口

监控工作台的入口为 `/`。已有 LegWheel 记录可用 `/legwheel?experimentId=<实验 ID>` 查看，或从 `/legwheel?new=1` 新建实验。[操作与判据](docs/workbench-legwheel.md)

可用 `/legwheel?policy=residual-mlp#policy-editor` 直接编辑残差 MLP。草稿支持增删隐藏层、改宽、切换激活和增删恒等跳连；每个隐藏层占一列，节点详情可悬停、聚焦或点按查看。网页另存的模块可跨服务重启选用。「保存并短训」在服务端连续执行，关闭页面后仍会完成。浏览器验收把三个隐藏层各改为 24，保留第一层到第三层的跳连，另存 `residual-editor-24`。作者核验 600/600，CPU 短训 16 环境步，重载误差 0，新模型第 32 个控制步触发俯仰限制。[编辑器操作与结果](docs/workbench-legwheel.md#在网页编辑策略)

原版训练准备的端到端入口为 `/legwheel`。可导入原版资产目录，逐维检查 26 维 Actor、55 维 Critic 和 4 个动作，运行作者策略的 600 步验证，从头短训并查看重载后的独立评估。本轮验收记录为作者策略 600/600，CPU 短训 16 环境步，重载误差 0，新策略第 15 个控制步达到俯仰终止条件。进入已保存实验可直接查看结果。[原版 LegWheel 工作流](docs/workbench-legwheel.md)

`/legwheel#network` 展示作者 Actor 的 26 个带编号输入、两层各 64 个隐藏神经元、8 个分布参数及 4 个确定性动作。点选节点查看直接连接；展开 Critic 可查看独立的训练价值网络。已与作者导出参数及保存的 PPO 检查点矩阵形状核对。

LegWheel 的「策略模块」可为新实验选择短训 Actor。独立 Agent 使用[模块模板](experiments/torque200/policy_modules/README.md)新增 `residual-mlp/policy.json`，并在 `registry.json` 登记一次。网页、训练和重载共用该声明。示例含三个 32 单元隐藏层，第一层到第三层的恒等跳连参与推理和反向传播。网页实测完成作者 600 步验证及残差策略 16 环境步 CPU 短训，8 组观测的最大动作重载误差为 0，关闭跳连后策略头输出最大变化 4.968。重载策略在第 30 个控制步触发俯仰限制。

1. [下一会话交接](tasks/experiment-web-handoff.md)：当前入口、下一步和必须保留的行为。
2. [实验综述](docs/reports/2026-11-balance-experiments.md)与[公开证据归档](docs/archives/balance-20261117/README.md)：十组实验/调查、正负结果、曲线和来源清单。
3. [已接通的历史结果页](docs/workbench-experiments.md)与[分阶段实施计划](tasks/experiment-web-plan.md)：P0/P1完成；下一阶段为复制实验/批次调度/固定评估。早期意图保留在[体验草案](tasks/workbench-experiment-ux-draft.md)。
4. [通用工具](experiments/experiment_tools/README.md)：冻结/核对、预算式运行、配对统计、阶段筛选和CLI，独立标准库包。
5. [验证指南](docs/validation.md)、[生产合同](tasks/workbench-production-draft.md)、[部署与回退](docs/workbench-production.md)。
6. [Tailnet私有访问](docs/workbench-tailnet.md)：已通过Serve提供私有IP/HTTPS接点，Funnel关闭；实际地址与回退记录在本机忽略的tasks/results/tailscale-access-20261117。

## 已验证的主要结论

- 已重跑成熟基线与弱轮角 seed 0 / 786,432 步候选的五个相同初态，十条轨迹均撑满 120 秒。按候选末 10 秒平均真实 XY 漂移选出的最差工况为预留 +0.02 rad，基线 14.826 mm、候选 3.783 mm。两份原始 NPZ 分别与归档轨迹逐字节一致。指标及同步回放口径见[比较已有模型](docs/workbench-experiments.md#比较已有模型)。
- BC起点下延长6→30秒略减退化，增大腿力矩至±2也未显示一致平衡改善；不能外推成熟模型或实机。比较容量前需对齐实际物理初始化。
- 找回的成熟模型可在五固定初态撑满120秒但漂移。加真实XY后，3e-6组末段漂移比3e-5更大，不能只凭震荡认定降低学习率必然有效。
- 成熟起点、真实XY10、lr3e-5、30秒及其他条件不变，轮角权重10→1：120秒末段位移seed中位13.500→6.499mm，配对中位−7.002mm，3/3改善；1cm累计合格时间中位2→117.28秒。姿态RMS略增.0393°，个别预留工况仍超过1cm，中间阶段仍失稳，不是全面/鲁棒收敛。
- weak seed0/786432完整候选另验五初态120秒，主/预留末段2.402/3.357mm，保存完整参数但续训Adam重建。早一轮high_lr seed1/1048576只有descriptor，不能当完整PPO checkpoint。候选均为事后选择，不算新增seed。
- 此24D actor没有世界XY，真实XY只参与奖励/评价，轮角观测仍保留；未测IMU漂移/轮滑。
- 通用工具34项CPU通过；两历史报告1736个标量与原统计完全一致。原件未改。网页可编辑PPO、从历史模型续训、查看已登记的长评估报告和配对回放。任意模型的批量评估调度及奖励分项编辑仍待实施。

## 发布与数据边界

本地main的发布基线为3937810（预览渲染优化已在此前验收并推送）。本轮归档提交含离线实验源码/测试、可移植合同、公开脱敏证据和交接，不代表WSL已部署这些实验。云端状态以Git远端HEAD为准，提交发布记录见tasks/todo.md。

成果主提交`782d2e2bf5d63edae65899d29750c1f497f5a511`已推送origin/main并通过远端HEAD核对；之后仅补记此发布回执。新会话从当前main和上述交接入口继续即可。

公开归档约15MB，原始大轨迹/完整模型不入库；原件仍在本机忽略的tasks/results和独立WSL实验树。清单明确原始SHA与脱敏副本SHA。不要把公开副本当可直接启动的训练配置或完整备份。

## 继续工作前必须核对

- 列当前分支、worktree和未提交改动；读取实际部署manifest/运行状态，不沿用历史PID或把仓库HEAD当已部署版本。
- 保护活跃训练、原模型、源码指纹和runtime defaults；部署必须精确备份/回退，不能整目录覆盖。
- 复用已验证准备缓存、512新训练默认与历史五项配置继承。参数/任务/动作/兼容性使用真实descriptor/验证器，不按维度猜测。
- 预览默认打开时同步一次，手动启用跟随才会获取本轮更新策略；跟随与渲染位置可分别选择。浏览器验收要观察实际模型画面、暂停、关闭与资源回收。
- 实验结果页本轮已持久保存桌面/390px实际PNG并经Terra独立审阅；旧截图限制只属于早期检查。公开归档无权重，历史候选不因此解锁实时预览/续训。发布/回退清单与PNG在忽略的tasks/results/experiment-web-p1-20261117。
- 机器人适配解耦仍是[独立草案](tasks/adapter-decoupling-plan.md)，未获本轮实施授权。记录在案的计划不是实现完成。

详细历史过程与计时见tasks/todo.md及归档FINDINGS；机器部署路径/进程/回退原记录仍在忽略的tasks/results/workbench-*和preview-display-20261116中。不要终止正式桥接，也不要为接入结果页启动或重启训练。
