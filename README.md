# SGLang / vLLM serving harness

先跑两套聚合基线，再让 agent 从配置文件定义的候选里选择下一轮。每个候选都有独立的服务启动、预热、测量和清理阶段，失败也会留下记录。Harness 使用 Python 标准库，真机模式还需要两套 serving 环境。

## 快速跑通

```sh
cd serving-harness
python3 harness.py --demo --rounds 3
python3 harness.py --plan
python3 -m unittest -v
```

当前测试集共 57 项。需要监听 `127.0.0.1` 的两项 HTTP 回环测试在禁止本地 socket 的沙箱里会报 `PermissionError`，其余 55 项应通过；在可正常绑定回环的主机上应 57/57 通过。`runs/glm53flash-wide32-20261209/comparison.json` 存在时，测试会自动带上 90 点离线回放兼容性检查。

Demo 使用本地 HTTP fixture 模拟两个 serving 引擎和 OpenAI 兼容的 agent API。它会真实启动子进程、发送流式请求、计算延迟和 goodput，以及验证 agent 根据历史结果选择下一组参数或 PD 配比。Demo 数值只用于验证流程。

## 在 GPU 节点上运行

在同一台 Linux NVIDIA 主机或 GPU Pod 内准备 SGLang 和 vLLM。可以给两个引擎配置各自的可执行文件或 Python 解释器。建议使用本地固定版本的权重目录，将 `campaign.json` 复制成自己的配置，然后填好分配给本次实验的 CUDA 设备、模型路径、引擎入口和路由命令。若调度器设置了 `CUDA_VISIBLE_DEVICES`，配置中的 GPU 索引相对于该列表。

`command` 填入口，例如 `["vllm", "serve"]`。通用引擎参数放在对应引擎的 `base_flags` 里，搜索项放在 `profiles` 里。

默认 PD 拓扑每张卡运行一个 TP1 worker，P、D 侧的 worker 数可改。聚合基线用同一批 GPU 运行一个 TP 组。SGLang 默认使用 NIXL，以及支持 `--worker-urls` 的 `sgl-router`。vLLM 使用 NixlConnector，需要与安装版本匹配的官方示例代理，并把其 Python 和脚本路径填入 `engines.vllm.router`。两个 Python 环境均需安装匹配的 NIXL 包和共享库。用 `--plan` 看完整启动命令，用 `--only-engine` 单独验收一套引擎。默认 Qwen3-0.6B 适合启动验收，正式调优应换成目标模型和请求回放。[SGLang PD](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/pd_disaggregation.mdx) · [vLLM NIXL](https://github.com/vllm-project/vllm/blob/main/docs/features/nixl_connector_usage.md)

```sh
export HARNESS_AGENT_URL=https://your-agent-endpoint/v1
export HARNESS_AGENT_MODEL=your-model
# 若服务需要鉴权，通过环境变量提供 HARNESS_AGENT_KEY
python3 harness.py --config my-campaign.json --rounds 8 --output runs/my-run
```

Agent 每轮看到过去的状态、goodput、TTFT/TPOT 和剩余候选，通过 ID 选择下一轮。请求原文留在本机。无 agent 服务时可用 `--policy sweep`。Agent 请求失败或返回无效 ID 时使用确定性顺序继续，结果里的 `selection.policy` 会记为 `sweep_fallback`。

`--workload requests.jsonl` 可以换成自己的回放文件，逐行提供 `prompt` 和 `max_tokens`（至少 2）。行数为配置中的预热请求与正式请求之和，预热行放在最前。所有候选使用同一请求顺序、发压速率和客户端在途上限。

## 如何判定赢家

按每个请求的客户端观测计算。TTFT 从预定发压时刻算到首个非空文本片段，包含客户端排队。TPOT 用首末文本片段的时间差除以生成 token 数减一。Harness 要求 SSE 正常结束、usage token 数匹配，以及至少两个可观测的文本片段。两项延迟同时达标的请求计入 goodput，分母为该轮发压至结束的总秒数。候选还须过成功率红线。输出中的 p95 供诊断，排名使用逐请求达标的 goodput。

`best.json` 是当前已测候选中的赢家，`null` 表示没有候选通过。每轮目录保存启动参数、服务日志和逐请求计时，`results.jsonl` 保存成绩和 agent 理由。改变发压速率意味着新一场 campaign。在线对比时，可用各档流量分别跑一场找出饱和点。

本版比较单机聚合和单机 PD。在已有 Kubernetes 集群上运行时，先通过调度器为实验分配 GPU，再在相应节点或 Pod 中运行。进程清理范围为本轮启动的服务进程组。

## GLM‑5.3‑Flash 64K / 128K → 1K 热前缀与自适应寻优（v2）

在已启动的 SGLang 实验服务旁运行。开启 radix cache 和兼容 GLM KDA 的 Mamba 状态缓存（H100-80GB 建议 `--mamba-ssm-dtype bfloat16 --mamba-full-memory-ratio 0.55 --disable-prefill-cuda-graph`）。

```sh
# 1) 64K->1K / 128K->1K 自适应并发寻优（两阶段尖刺容忍 + 首波错峰 + ITL P99 护栏 + rid 透传）
python3 harness.py cache-search --url http://127.0.0.1:30000 \
    --preset 128k-1k --gpus 16 --seed 697111 --stagger-ms 40 \
    --ttft-slo-ms 3000 --tpot-slo-ms 12 --itl-p99-slo-ms 500 \
    --search-policy adaptive --min-requests 48 \
    --concurrency 4 6 8 10 12 16 20 24 32 > results.jsonl

# 2) H100 解析 P:D 配比规划与启动前护栏预检
python3 harness.py advise --preset 128k-1k --gpus 40 --hit-ratio 0.85 --goal interactive_sla

# 3) 历史真机数据离线回放与 Pareto 前沿（Goodput/GPU × Interactivity J 值）
python3 harness.py replay runs/<campaign>/comparison.json --tpot-slos 15 12 10 7
```

v2 核心特性：
- **无状态确定性 Workload (`v2-stateless`)**：基于 `blake2b(version|seed|scope)` 独立派生前缀、分叉 nonce 和后缀，改变并发顺序、断点续跑或调整 warmup 波数均不漂移正式请求，并透传 `rid` 到 SGLang `/generate`。
- **联合 SLO 与 Pareto 前沿**：同时支持 `TTFT`、`TPOT`、`ITL P99`（捕获长上下文 Prefill-Decode 干扰卡顿）和稳态窗指标，自动输出 `interactivity_tok_s_per_user`、`tpm_per_gpu`、帕累托乘积 `pareto_product_j` 及瓶颈归因（`bottleneck`）。
- **两阶段尖刺容忍并发搜索 (`--search-policy adaptive`)**：单种子稀疏锚点扫描 → 可行上界局部二分与防凹陷探针 → 双种子确认，在 90 点 H100 真机回放中节省 **~70%** 测量时间且保持 **98.8%+** 最优 goodput 达成率。
- **Role-Scoped 拓扑与 H100 护栏 (`h100_knowledge.py`)**：支持多副本聚合 (`replicated_agg`)、任意 `xP(TPk):yD(TPm)` 角色独立参数、`wide_ep` (`--attn-dp-size`) 与 `cache_aware` 路由自动补全 `--tokenizer-path`；启动前自动拦截已知 H100-80GB 崩溃/OOM 组合。

## 客户口径 `customer-1211`（v7）

该预设以 2026-12-11 H100 客户口径实测为唯一权威：本地长文本截取作为共享前缀，输入 55,700–61,900 token 均匀分布，约 300 token 独有尾部，单轮 `/v1/chat/completions`、流式、`max_tokens=128`、`temperature=0.6`，不发送 `ignore_eos`；思考由服务端 chat template 开启，`reasoning_content` 与 `content` 的首个非空块都算首 token。开环匀速到达，默认 60 秒 × 3 轮、轮间隔 30 秒，TTFT P90 ≤ 6 s、TPOT P90 ≤ 30 ms。TTFT 从计划发送时刻计算，客户端排队可见。旧预设仍使用 `/generate` 的 token-id 或裸文本请求。

```sh
python3 harness.py cache-search --url http://127.0.0.1:30000 \
    --preset customer-1211 --text-file /path/to/local-long-document.txt \
    --gpus 64 --qps 20 \
    --api-key "$SGLANG_API_KEY" \
    --metrics-url http://<decode-worker>:9001/metrics \
    --server-log /path/to/decode.log > customer-1211.jsonl
```

- `--qps` 可传一个值或与 `--concurrency` 对齐的逐档列表；`--arrival-mode uniform` 为默认开环，`poisson` 保留为选项。
- 工作负载事件写入实际 `arrival_mode` / `open_loop`；每轮与汇总记录发压进程 `client_cpu_s`、`client_cpu_cores_avg` 和 `nproc`，避免客户端饱和伪装成服务端 TTFT。
- 判定要求 3 轮全过、10 秒分桶 P90 的 TTFT 不持续上涨、每条现算 token 中位数落在 400–500；稳态窗口按墙钟裁首尾 15%，goodput 同时过滤 ITL。**TTFT 趋势是实现方定义、按 r36 与本地报告判通过的轮次标定的判据，不是权威文档给出的数字口径**；权威文档只定性地要求 10 秒分桶 TTFT 不持续上涨。实现按首个有效桶到末个有效桶拟合直线，用拟合直线首末值的涨幅除以均值归一化（与运行时长和桶数无关），并要求 R² ≥ 0.90；当前阈值 0.80 来自 r36 的 1.128/R² 0.943 与通过轮最大 0.692（t3d）。一次尖峰或平台期小抖动不会误判，长时线性上涨、加速上涨和带抖动上涨都有测试覆盖。
- PD 遥测在正式轮次内每秒采样 D 端 `/metrics`，每次只保留 `token_usage`、`num_decode_prealloc_queue_reqs`、`kv_used_tokens`、`max_total_num_tokens`、命中率和 mamba 槽等所需 gauge，不在内存中留存整份 Prometheus 文本；取本轮窗口内 `token_usage` 峰值和 `num_decode_prealloc_queue_reqs` 队列峰值。采样鉴权使用 `--api-key` 或 `SGLANG_API_KEY`，结果只记录尝试次数和失败次数，不输出 key；全部采样失败时发出显式 `all_pd_metrics_samples_failed` 告警。P/D 日志按本轮墙钟窗口过滤。解析真实 `ReqTimeStats` 字段 `input_len`、`cached_input_len`、`bootstrap_duration`、`alloc_wait_duration`、`queue_duration`、`forward_duration`、`transfer_total`，并按 `type=prefill/decode` 分开。D 日志里的 `cached_input_len` 是 P 端命中长度，不能当作 D 命中；D 命中只在日志或指标真实提供 `decode_prefix_len` 时报告。
- 新瓶颈类别为 `decode_kv_pool`、`decode_kv_alloc_wait`、`prefill_wait_decode`、`mamba_slots`；`kv_transfer` 使用扣除 P 计算重叠后的净等待判断。SLO 达标但池占用、bootstrap、预分配等待或 mamba 运行期占用接近上限时，只进入 `headroom_warnings`，不改变 `healthy`。
- D 端 KV 池类瓶颈的变异动作是 `relieve_decode_kv_pool`（开 D 端前缀共享补丁 / 加 D / 降单条 KV），不会再加 P。
- 护栏新增并通过反例测试：attn-DP prefill 阻塞全组 decode、PD 两侧必须都开 NEXTN、PD + Mooncake 禁 `expandable_segments`、MTP 与 L3 仅 `page_first`、router 等全部 worker `/health=200`、有 DP 时 `--dp-aware`、DeepEP `num_sms=32`、mamba 槽上限、`cache_aware` 多 P 逐台预热；MTP 显存上限为 0.75。
- 客户口径首选为 8 × 单机 TP8+EP8+NEXTN，不开 attn-DP。PD 候选必须注明 D 端前缀共享补丁前提，否则每条 62K 请求仍整段传输。
- 本地 2P2D 只有汇总记录和 P/D 服务端片段，没有客户端逐请求 JSONL；`fixtures/2p2d-fixed48-summary-only.json` 明确标为 `summary-only`，不作为瓶颈判定的唯一证据。

通过路由器压测多个聚合副本时，用 `--url` 指定正式入口，重复传入 `--prime-url` 为每个独立 worker 预热相同前缀。Harness 从这些 worker 的 `/server_info` 识别 DP rank。对于有多个 DP rank 的 worker，它会逐 rank 预热和验证命中率，正式压测仍由 `--url` 调度。多 Prefill 的 PD 部署启用 `--policy cache_aware` 时可直接通过 `--url` 预热与压测。`--gpus` 包括参与服务的所有 GPU。

## 可验证递归自进化控制面（VRSI · v6）

借鉴 Armil ([arXiv:2612.11567](https://arxiv.org/abs/2612.11567)) 的 **Verify-Before-Benchmark** 与防 **Baseline Lockout** 设计，将「性能探索」与「独立可信验证」彻底解耦：

- **三级前置验证门禁（`verify_gate.py`）**：
  - `L0` 独立算子/单测子进程校验（失败即快速中止，不消耗压测卡时）；
  - `L1` 长上下文确定性数值一致性（`4K / 64K / 128K` 贪婪解码 token 一致率、top-1 logprob 偏差、top-k JS 散度对比黄金基线）；
  - `L2` 多深度长上下文大海捞针（`15% / 50% / 85%` passkey）与可验算术题，输出 `correct_rate` 驱动 `SCORE_CONTRACT v3` 的 **Verifiable Goodput**。
- **多代晋升与自动回滚控制器（`lineage.py`）**：维护追加式不可变账本 `lineage.jsonl` 与活跃指针 `active.json`，未过验证的「又快又错」候选永远不会晋升或抬高基线门槛，支持一键原子回滚与自适应试错长度（`adaptive_trial_plan`）。
- **跨节点 K8s 编排与成本账本（`k8s_runner.py`）**：角色级 Manifest 渲染、共享持久化 JIT Cache、跨轮 Pod-Diff 热复用与 `$/M output tokens` 记账。

```sh
# 1) 从黄金基线（如 fp32 Mamba 无 EAGLE）采集 4K + 64K 数值指纹
python3 harness.py verify --url http://127.0.0.1:30001 --contexts 4k 64k --capture-golden golden.json

# 2) 对候选服务执行 L0 -> L1 -> L2 前置验证门禁
python3 harness.py verify --url http://127.0.0.1:30002 --golden golden.json \
    --l0-cmd "python3 -m unittest test_harness.py" --output verify_report.json

# 3) 基于验证报告 + 压测指标执行多代晋升或原子回滚
python3 harness.py lineage --store runs/lineage evaluate \
    --candidate-id sglang/1p1d-v4 --config-json cfg.json \
    --verify-json verify_report.json --metrics-json metrics.json
python3 harness.py lineage --store runs/lineage rollback --reason "canary regression"
```
