# RepoPilot

> 仓库级代码维护 Agent：给一个 issue 和一个仓库（Python / Java / C / Go），产出**测试能通过**的最小补丁，
> 并附带改动理由与影响面说明。

卖点不是"更会写代码"，而是 **更会找对地方，并证明自己没错**：

- **四路召回**：符号精确 / BM25 / 向量 / **图扩展**（影响面），RRF 融合 + 启发式重排
- **三策略分工**：ReWOO 出计划 → ReAct 执行 → Reflexion 只吃"测试红灯"这个硬信号
- **13 个原子工具 + 3 个组合技能（Skills）+ 工具级路由**：按 stage 注入子集，不是全塞 prompt
- **记忆两层**：MemoryBank（带遗忘曲线的情节记忆）+ mem0 风格事实记忆
- **验证闭环**：git worktree / Docker 沙箱 + 测试退出码判定，不看模型自述

---

## 一、架构

```
repopilot/
├── indexer/        # 独立进程：全量 + 增量(sha1 diff) + index_version 校验
│   ├── parser.py   # tree-sitter 优先，正则兜底（装不上也不能断链路）
│   ├── builder.py  # 边是派生数据：raw_refs → edges（纯 join，避免悬空边）
│   ├── graph.py    # SQLite 存边 + 进程内 BFS；Neo4j 可选适配
│   ├── service.py  # 常驻：watch 增量 + 定时全量 + 心跳 + 文件锁
│   └── embed.py    # HashEmbedder(离线确定性) / OpenAIEmbedder
├── retriever/      # 四路召回 + RRF + 重排 + Aider 式签名地图打包
├── tools/          # 13 个原子工具 + 3 个组合技能，三级权限 + stage 路由 + ACI 输出
├── sandbox/        # DockerSandbox(无网/只读/三限) / WorktreeSandbox(兜底)
├── agent/          # LangGraph 七节点 + SqliteSaver + interrupt_before=["apply"]
├── memory/         # MemoryBank(衰减) + Mem0Lite(事实)
├── api/            # FastAPI + SSE
├── eval/           # 消融 + 指标 + SVG 报告
└── trace.py        # OTel 对齐的 span 记录，JSONL 可回放
web/                # Next.js 三页面：任务 / 轨迹回放 / 评测看板
```

### 一次任务的链路

```
issue → locate(四路召回+SBFL) → plan(ReWOO DAG) → act(ReAct 只读探索并"提出"动作)
      → apply(唯一写节点，审批闸在这里) → verify(沙箱跑测试)
          ├─绿→ finalize(输出补丁+理由)
          └─红→ reflect(只吃测试日志) → 回 act（≤2 轮）
```

`act` 永远不碰文件系统写接口；模型产出的补丁先进入 `pending_action`，
人工审批通过后由 `apply` 统一落盘。多 Agent 模式同样遵守这条边界。

多 Agent 模式把同一条链路拆成 Supervisor 与四个专家：locator 定位、planner 规划、
coder 编码、reviewer 验证。coder 再按语言分派：每种语言一个语言子 agent，
每个计划步骤再交给一个独立的步骤子 agent。子 agent 各自持有语言约定与工具子集，
只通过共享黑板传递计划、观察与结论；所有写操作汇总到 `pending_actions`，
由 `apply` 按顺序落盘，审批闸保持不变。

### 六条关键决策（都来自竞品调研，不是拍脑袋）

| # | 决策 | 依据 |
|---|---|---|
| D1 | 图是第四路召回，**不替代向量** | LocAgent 用"图 + BM25 双索引"；RepoGraph 行级图证明粒度错了会反噬 |
| D2 | 主骨架是**分层管线**，ReAct 只做局部自主 | Agentless 无 agent 循环也到 40.7%(Lite)；mini-SWE-agent 100 行到 65%(Verified) |
| D3 | 工具输出必须 **ACI 化**（行号/限宽/截断提示） | SWE-agent 的核心贡献就是 Agent-Computer Interface |
| D4 | 上下文用 **签名地图 + 预算裁剪** | Aider 用 1k token 覆盖全仓 |
| D5 | 有测试就上 **SBFL** 频谱定位 | AutoCodeRover 证明这是近乎免费的高精度定位信号 |
| D6 | **多候选 + 测试重排** | Agentless 的 patch validation 阶段证明"择优"比"多轮思考"值钱 |

---

## 二、快速开始

```bash
cd RepoPilot
python -m venv .venv
.venv\Scripts\activate           # Windows;  Linux/macOS: source .venv/bin/activate
pip install -e ".[parser,dev]"   # 装不上 tree-sitter 也能跑（自动降级正则解析）

# 1) 造一个"有 bug + 有失败测试"的示例仓库
python -m repopilot.cli make-demo

# 2) 建索引（全量）
python -m repopilot.cli --repo examples/demo_repo index --full

# 3) 校验一致性（改一个文件后再跑，应报告 changed）
python -m repopilot.cli --repo examples/demo_repo verify

# 4) 跑一次任务（无 API Key 时走 ScriptedLLM，结果标为 unavailable_llm，不产出修复）
REPOPILOT_SANDBOX=subprocess python -m repopilot.cli --repo examples/demo_repo ask \
  "test_discount_100_at_20 失败：apply_discount(100,20) 返回 1980.0，期望 80.0" \
  --test tests/test_calc.py
#   说明：`ask` 需要在沙箱里跑仓库测试。Docker 未启动时，要么显式 REPOPILOT_SANDBOX=subprocess
#   （仅限可信仓库），要么启动 Docker Desktop。auto 模式在无 Docker 时直接报错，不会静默降级。

# 5) 跑消融并出报告
python -m repopilot.cli --repo examples/demo_repo eval
#   → .repopilot/eval/report.md + latest.json（含 SVG 图）

# 6) 启服务 + 前端
python -m repopilot.cli --repo examples/demo_repo serve --port 8000
cd web && npm install && npm run dev     # http://localhost:3000
```

要真正修代码，把 `.env.example` 复制到用户级位置（`~/.config/repopilot/.env`，Windows 为
`%APPDATA%/repopilot/.env`）或通过 `REPOPILOT_ENV_FILE` 显式指定，再填写
`REPOPILOT_LLM_API_KEY`（或 `OPENAI_API_KEY`），并把 `REPOPILOT_EMBED_PROVIDER=openai`
以获得更好的语义召回（`REPOPILOT_EMBED_DIM` 同时决定 hash 维度与 OpenAI 请求的 `dimensions`）。
目标仓库里的 `.env` 只在显式信任该仓库时读取。

### 配置与信任边界

RepoPilot 会读取**应用配置**与**用户级**配置文件，默认**不读目标仓库里的 `.env`**——仓库内容是不可信输入，
一个恶意仓库可以借此覆盖 `REPOPILOT_SANDBOX=subprocess` 或把 API 地址指向别处。可信配置来源：

1. 环境变量；
2. `REPOPILOT_ENV_FILE` 显式指定的文件；
3. RepoPilot 源码根目录的 `.env`（目录内存在 `pyproject.toml` 时作为应用配置读取）；
4. `~/.config/repopilot/.env`（Windows: `%APPDATA%/repopilot/.env`）；
5. 仅当显式加 `--trust-repo-env` 或 `REPOPILOT_TRUST_REPO_ENV=1`（进程环境或可信配置文件）时，才读取目标仓库的 `.env`；其中密钥与地址类键始终跳过。

服务端如设置 `REPOPILOT_API_TOKEN`，所有 `/api` 请求都必须带
`X-RepoPilot-Token`（SSE 用 `?token=`，因为 EventSource 不能设置请求头）。
前端在 Next 服务端环境（`web/.env.local`）配置 `REPOPILOT_API` 与 `REPOPILOT_API_TOKEN`，
由 `/api/proxy` 在服务端注入请求头。

---

## 三、命令行

| 命令 | 作用 |
|---|---|
| `index [--full]` | 建索引；默认增量（按文件 sha1 diff） |
| `verify` | `index_version` 一致性校验（工作区 vs 索引） |
| `index-serve [--once]` | **独立进程**常驻：增量 + 定时全量 + 心跳 |
| `ask "<issue>" --test ...` | 跑一次完整任务；成功（`ok` / `no_change`）返回 0，未接入模型返回 3，其余失败返回 1 |
| `serve --port 8000` | HTTP + SSE |
| `eval --modes retrieval,tool,strategy` | 一键消融 + 出报告 |
| `traces [trace_id]` | 列出 / 回放 span 树 |
| `memory --query ...` | 查看两层记忆 |
| `tools` | 工具注册表（13 tools + 3 skills）+ 各 stage 的 schema token 成本 |

## 四、HTTP API

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/api/health` | 索引版本、计数、工具、模型、沙箱 |
| GET/POST | `/api/workspaces` | 工作区列表 / 上传代码文件夹建立独立工作区（`?workspace=` 选择） |
| GET/POST | `/api/index/status` `/api/index/rebuild` | 索引状态 / 重建 |
| POST | `/api/runs` | 创建任务（后台线程执行，请求体可带 `workspace`） |
| GET | `/api/runs/{id}` / `/api/runs` | 单次 / 列表 |
| GET | `/api/runs/{id}/events?since=N` | **SSE 事件流**（断线用 `Last-Event-ID` 续，查询参数 `since` 与请求头取较大值） |
| POST | `/api/runs/{id}/approve` | 仅 `waiting_approval` 可审批；从 checkpoint 恢复 |
| GET | `/api/traces` / `/api/traces/{tid}` | trace 列表 / span 树回放 |
| GET | `/api/tools` | 工具注册表 |
| GET | `/api/memory` | 情节 + 事实记忆 |
| GET/POST | `/api/eval/latest` `/api/eval/run` | 评测结果 / 触发消融（同一时间只允许一个评测） |

`POST /api/runs` 只接受服务端生成的 run UUID；`test_cmd` 接受 worktree 内相对路径、用例标识符或完整测试命令；
`dataset` 必须位于 `data_dir` 或仓库根目录内。并发 run 数超过
`REPOPILOT_MAX_CONCURRENT_RUNS` 时返回 429。

## 五、评测：四个可写进简历的数字

`eval` 会自动跑并生成 `.repopilot/eval/report.md`：

1. **检索阶梯**：`vector → +bm25 → +symbol → +graph`，看每一路的边际 hit@5 与 MRR
2. **重排净收益**：同配置下 `rerank on/off` 的差值
3. **工具路由收益**：全量 schema tokens vs 按 stage 注入的节省比例（"长上下文"的可量化证据）
4. **三策略对比**：`react / rewoo / rewoo_react / rewoo_react_reflexion` 的 pass@1、步数、tokens

> 说明：`pass@1` 依赖真实模型。没有 API Key 时 agent 走 `ScriptedLLM` 降级，
> 策略组只能验证链路可跑，不构成性能结论——报告里会自动标注这条备注。

评测集格式（`eval_issues.jsonl`，一行一例）：

```json
{"id":"demo-1","issue":"...","test_cmd":"tests/test_calc.py","gold_files":["pkg/calc.py"]}
```

`gold_files` 建议从**已合并 PR 的改动文件**反推，这样金标是"人真的改过哪"。

## 六、离线降级矩阵

| 组件 | 正常 | 降级 | 降级后损失 |
|---|---|---|---|
| 解析 | tree-sitter | 正则 | 符号边界/调用关系的精度 |
| 向量 | OpenAI embeddings | HashEmbedder | 语义召回质量（链路不断） |
| 模型 | ChatOpenAI | ScriptedLLM | 不会真的改代码，但定位与验证链路可跑 |
| 沙箱 | Docker（无网/只读/三限） | subprocess（需显式 `REPOPILOT_SANDBOX=subprocess`） | 隔离强度（无网络/资源限制） |
| 图 | Neo4j（`REPOPILOT_GRAPH_BACKEND=neo4j`，URI/用户/口令缺一即启动报错） | SQLite 边 + 内存 BFS | 超大规模查询性能 |

Neo4j 同步按仓库隔离，只替换本仓库的节点；没有默认口令，也不会清空整个数据库。

## 七、已知限制

- 内置语言为 Python / Java / C / Go；新增语言需要在 `languages.py` 登记并补解析器
- 测试运行器内置 pytest / Maven / Gradle / go test / CTest / Make；其他构建系统用 `REPOPILOT_TEST_CMD` 或 `--test` 传完整命令
- Docker 镜像里没有项目依赖，需要换成项目自己的 CI 镜像才能跑真实测试
- 增量索引按文件 sha1 全量重解析该文件，函数级增量（只重算变化的符号）还没做
- `pass@1` 需要真实模型；离线模式只验证链路
