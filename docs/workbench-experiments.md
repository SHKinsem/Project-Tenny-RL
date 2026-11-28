# 历史实验结果

现有工作台顶部选择“实验”，或访问当前工作台地址的 `/#experiments`。2026-11-17 已接入两份历史实验：成熟模型学习率对照、弱轮角奖励对照。本阶段只读结果，不创建实验或启动训练。

## 页面与数据

- 左侧切换历史记录；中间查看主/预留初态、物理指标、每 seed 配对和阶段快照；右侧查看共同起点、模型证据及已有图像/JSON。
- 配对结果由 `experiment_tools.load_study/summarize` 生成，与[公开归档](archives/balance-20261117/README.md)中的两个报告完全一致。先在 seed 内汇总声明的初态，再按 treatment − baseline 配对；初态不是额外训练 seed。
- 阶段推荐使用主分区的30秒位移 RMS 与完整时域资格，属于事后选模；早倒的小位移不合格。切换上方终点指标/评价分区不改变这一固定阶段筛选合同。
- 历史候选的 descriptor、记录时完整参数与当前验证状态分别显示。归档没有完整权重，实时预览和“从此继续”保持禁用；不能用历史证据绕过当前模型兼容检查。
- 位移/速度可换算成 mm/mm·s⁻¹显示，原始 SI 数值保留在提示与 JSON。未知值不补零。底栏继续显示当前生产运行，不能把历史结果当刚完成的新训练。

弱轮角主初态120秒末10秒位移的基线/对照中位为13.500/6.499mm，配对差中位−7.002mm、3/3改善；预留初态为13.497/6.482/−7.016mm。这是本次实验的描述性统计，不意味着全部工况达标或鲁棒收敛。

## 比较已有模型

工作台顶部的「比较模型」打开 `/#compare`。成熟基线为 2,801,664 步的起点，弱轮角候选为 seed 0 的 786,432 步检查点。两者使用同一个原生 CPU 评估器，从相同的五个物理初态各运行 120 秒。三个主要初态为标称和俯仰偏移 ±0.01 rad，两个预留初态的偏移为 ±0.02 rad。

表中的末段漂移指最后 10 秒内，机器人相对于初始位置的真实世界 XY 位移模长的时间平均值。默认回放优先选候选提前终止且存活最短的工况，同样存活时选候选末段漂移最大的工况。本次十条轨迹均达到时限，默认工况为预留 +0.02 rad，末段漂移为成熟基线 14.826 mm、弱轮角候选 3.783 mm。这组比较描述两份具体策略的表现。估计改变单项奖励的影响应看上方的多 seed 配对实验。

选择工况后，两侧使用同一固定世界相机和物理时间轴。网页按 20 Hz 显示位姿，含初态和终点。原始轨迹下载包保留两个模型五个工况的 100 Hz 控制步记录，供自行计算指标和检查短时变化。浏览或下载已完成的评估不会启动训练。

「1 cm 综合合格时间」跳过首秒，只累计水平漂移不超过 1 cm、俯仰误差不超过 10° 且水平速度不超过 0.1 m/s 的时间，因此满分是 119 秒。上述预留正向工况中，基线合格 2.15 秒，候选合格 117.43 秒。该值允许分段累计。

从评估结果生成同格式数据时，先用 `experiments/torque200/scripts/build_model_replay.py` 写入场景和回放，再用 `experiments/torque200/build_workbench_comparison.py` 复算指标、校验回放并生成报告、原始轨迹 ZIP 和发布清单。工作台通过同级 `workbench-comparison-data/` 读取这些文件。

## 读取接口

统一前缀 `/api/workbench/v1`，仅 GET/HEAD：

| 路径 | 参数 | 返回 |
|---|---|---|
| `/experiments` | offset、limit、revision | 登记列表、逐实验 revision、来源与禁用能力 |
| `/experiment` | studyId、revision | study、完整 report、指标/分区、54阶段、推荐与记录时证据 |
| `/experiment-asset` | studyId、assetId、revision | 登记 PNG 或经投影的 JSON |

列表的 envelope revision 表示全集；详情/资产使用列表项自己的 revision。来源变化返回409，重新刷新列表；未知/重复/空参数返回400，未知 ID 返回404，超限返回413，POST 返回405。服务端文件或SHA异常返回明确降级/错误，不返回虚假成功。来源路径投影为相对引用，不直接传递工具的本机 provenance。

读取由 `workbench_experiments.py` 管理，登记白名单及公开副本 SHA 在同级 `workbench-experiment-catalog.json`。JSON 单源4MiB、PNG等资产8MiB，拒绝链接/重解析路径、任意路径和脚本资产。前端按需读取，共用既有辅助通道，心跳独立；切换取消并隔离迟到响应，不自动重发训练请求。

## 实施与验证入口

仓库直接读取公开归档。独立 WSL 发布包含同级 `experiment_tools/`、catalog 和 `workbench-experiment-data/`；通过 `packaged_files()` 获取14个所需源文件及公开SHA，约2.58MB，保持原相对结构。无需复制整份实验源码或大型轨迹。包级/顶层导入均已验证，不加载JAX/MuJoCo。

Windows 使用[验证指南](validation.md)的入口，按改动选择：

```powershell
python -X utf8 tools/test_cpu.py discover -s experiments/torque200/tests -p 'test_workbench_experiments.py'
python -X utf8 tools/test_cpu.py discover -s experiments/torque200/tests -p 'test_workbench_experiment_routes.py'
node --test experiments/torque200/workbench-ui/experiment-model.test.mjs experiments/torque200/workbench-ui/transport.test.mjs
```

本轮相关Python24项、Node21项通过。实际Edge验收覆盖1440×960和390×844、两份报告、分区/指标、阶段资格、禁用能力、图像/JSON、键盘焦点、窄屏横向滚动及页面末尾可达性、返回训练；长名称/503重试另用隔离网络fixture，不能当真实实验数据。验收浏览器封锁非GET/HEAD请求，没有新增训练或预览。源码指纹、runtime defaults、旧发布树与原checkpoint字节均保持。

部署与回退遵循[生产合同](workbench-production.md)。精确清单、旧版本备份、回退脚本、浏览器记录及本轮PNG保存在部署环境忽略的 `tasks/results/experiment-web-p1-20261117/`，公开文档不记录机器路径/PID。后续复制实验与批次执行仍见[分阶段计划](../tasks/experiment-web-plan.md)，尚未实施。
