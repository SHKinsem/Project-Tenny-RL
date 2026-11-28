# 工作台的 Tailnet 私有访问

2026-11-17已接入Tailscale Serve。实际访问地址、自身域名/IP、进程、原配置和回退脚本保存在部署环境忽略的 `tasks/results/tailscale-access-20261117/`，不把机器身份写入公开仓库。

## 访问与边界

访问设备应加入同一tailnet并连接Tailscale。IP入口使用 `http://<Tailscale-IPv4>:8095/#experiments`；HTTPS入口使用该设备的tailnet DNS名称。没有启用Funnel，访问仍受tailnet网络策略限制。

本机目前关闭Tailscale DNS，保留了原DNS设置，因此主要交付无需DNS的IP入口。HTTPS服务器与证书已通过实际Tailnet IPv4/IPv6加正确SNI验证；DNS名称访问需要客户端正确解析MagicDNS，不能把指定IP的证书验证写成普通DNS路径也已通过。

| 接点 | 职责 |
|---|---|
| 私有Serve TCP8095 | 仅在Tailscale网络转发到本机8097，HTTP客户端使用精确的IP来源 |
| 私有Serve HTTPS443 | tailnet DNS的TLS入口，同样转发到本机8097 |
| `127.0.0.1:8097` | 独立来源适配桥接，固定上游为原 `127.0.0.1:8095` |
| 原本机8095/WSL网页 | 保留原进程、源码和运行状态，不因开放远程入口而重启 |

桥接 `--allow-origin` 只接受明确登记的HTTP/HTTPS来源；默认没有额外来源，旧本机行为保持。外部Host或错误协议/Origin仍拒绝，不信任任意转发头，不开放任意代理。来源适配只用于受信任的本机反向代理，服务本身继续只监听loopback。

## 生命周期与回退

Serve以 `--bg` 保存配置；独立Python网关是隐藏后台进程。远程访问依赖电脑、Tailscale、网关和原工作台处于运行状态。本轮没有新建开机任务或改变系统DNS/防火墙。

回退先核对当前映射仍指向登记的网关，再分别关闭本次HTTPS443和TCP8095映射，最后只停止该网关进程；原本机8095和WSL服务保留。使用本轮保存的回退脚本，不全局 `serve reset`，避免删除后续其他映射。

## 验证

相关8项HTTP/来源测试通过，使用临时上游而非真实训练。实际私有IP入口返回网页和两份完整历史报告；安全的同源POST仅发送到只读实验接口，返回405，外部Origin返回403，没有操作训练。TLS证书验证没有关闭。独立Edge打开IP入口显示Tenny及“已连接”；插件小窗口限制只读结果区观察，报告完整性由真实API逐对象比较确认。

Windows验证入口遵循[验证指南](validation.md)：

```powershell
python -X utf8 tools/test_cpu.py discover -s tests -p 'test_console_proxy*.py'
```

修改或重建网关时保留当前精确来源、固定上游和路由白名单。正式页面行为见[生产工作台](workbench-production.md)，历史结果见[实验结果](workbench-experiments.md)。
