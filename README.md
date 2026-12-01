# 训练批次加载服务（Training Batch Loader）

图像训练在检查点写完前中断后，续训必须拿回**同一批增强图**。本服务用
FastAPI + Pillow 提供确定性的批次加载：训练端提交随机种子和批大小，服务
按种子打乱图序并随机裁切；批次按批号确认，确认状态写入 SQLite，重启后从
首个未确认批继续，且重取的图序、裁切坐标和图像字节完全一致。

## 目录结构

```
.
├── app/
│   ├── batching.py      # 确定性引擎：种子→图序/裁切框/PNG 字节（纯函数）
│   ├── db.py            # SQLite 进度存储（WAL，确认事务）
│   ├── prefetch.py      # 2 线程池 + 每会话两槽预取 + 顺序交付门
│   └── main.py          # FastAPI 路由（/docs 可直接试）
├── samples/             # 固定样例图（10 张，确定性生成，尺寸 256~512）
├── scripts/
│   ├── generate_samples.py  # 重新生成样例图（带种子，可复现）
│   └── smoke_e2e.py         # 真实 uvicorn 进程的端到端冒烟
├── tests/               # pytest：引擎、管理器、HTTP 层共 23 项
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

## 快速开始（Docker Compose）

```bash
docker compose up --build
# 打开交互文档并在页面上直接发请求：
#   http://localhost:8000/docs
```

不使用 Docker 时：

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
IMAGE_DIR=./samples DB_PATH=./data/progress.db \
  uvicorn app.main:app --host 0.0.0.0 --port 8000
```

## API（均在 /docs 可见可试）

| 方法 | 路径 | 说明 |
|---|---|---|
| POST | `/sessions` | 提交 `{"seed": 42, "batch_size": 3}`，返回会话（同参数幂等，返回同一 `session_id`） |
| GET  | `/sessions` | 列出所有会话及进度 |
| GET  | `/sessions/{id}` | 会话详情（`next_batch` 即首个未确认批） |
| GET  | `/sessions/{id}/batches/next` | 取当前批（阻塞到备好；后批先备好也不提前交付） |
| POST | `/sessions/{id}/confirm` | 检查点写完后确认 `{"batch_idx": n}` |
| GET  | `/sessions/{id}/debug` | 查看两个工作槽的 queued/running/ready/error 状态 |
| GET  | `/health` | 存活探针（Compose/容器 HEALTHCHECK 用） |

批次响应中每张图给出文件名、原图尺寸、裁切左上角、224×224 PNG 的
base64 字节与 sha256，批次另有汇总 `batch_sha256`，方便训练端比对。

取批接口的状态码：`200` 正常交付；`422` 坏图（`bad_images`，可同名修复后
重试）；`409` 未授权换图（`changed_images`）或数据集结构变更
（`added_images`/`removed_images`）或全部批次已确认；`404` 会话不存在。

### 确认语义（不可跳批）

* 只允许确认 `next_batch` 指向的批号；确认未来批号返回 `409 gap`，游标不动。
* 重复确认已确认批号返回 `409 duplicate`，游标保持不变——**重复确认不会跳批**。
* 全部批确认后再取批返回 `409`。

### 坏图处理与换图策略

* 批次内任何图像无法解码（或短于 224px），返回 `422`，`bad_images` 列出
  全部问题文件名（basename），**游标不推进、不返回半成品**；该文件名同时
  记入本会话的“已报坏图”表（`session_bad_files`）。
* 修好文件后再次调用 `.../batches/next` 即重试同一批（构建任务自动重新入队）。
* **只允许同名替换本会话报过 422 的坏图**：替换后该文件以新 sha256 重新
  落基线，原 `session_id`、游标、批次计划均不变，可直接重启续取。
* 替换一张**从未报过坏**的正常图——即使文件名和字节大小都没变——在取到
  受影响批次时返回 `409`，`changed_images` 列出变动文件，**游标停在原批**；
  把文件还原后同一批立即可取。检测基于文件内容 sha256，而非大小。
* 增删/改名等**结构性变更**会让确定性洗牌计划失效：受影响会话在取批时
  返回 `409`（`added_images`/`removed_images`），但**不再阻止进程启动**，
  其他会话照常领取未受影响的批次；新数据集请新建会话。
* 图像清单拆成两层：结构清单（仅排序后的文件名，参与 `session_id` 派生，
  同名替换不改变它）+ 每文件内容基线（sha256，存 `session_baselines`）。

## 确定性是怎么保证的

1. 文件名按字典序排序，消除目录读取顺序的不确定性；
2. 打乱顺序 = `random.Random(seed).shuffle(indices)`，只依赖种子与文件数；
3. 每张图的裁切流独立派生：`Random("crop:{seed}:{batch_idx}:{index}")`，
   其他批次增删不影响本批裁切框；
4. Pillow 固定 `convert("RGB")`、固定 224×224、固定 PNG 保存参数
   （`compress_level=6`），输出字节跨进程/重启一致；
5. 增强字节不入库，SQLite 只存会话与确认状态，重启后按同样参数重建即得
   同样字节。测试已对“重启前后逐字节 sha256 一致”做了实测。

## 并发模型（2 线程 + 预取 + 顺序门）

* 进程级 `ThreadPoolExecutor(max_workers=2)`，全局限流，任何时刻最多两个
  批次在构建。
* 每个会话最多占两个槽：当前批 `next_batch` 与紧接的 `next_batch+1`，
  建会话/确认后立即补槽，两个线程可同时准备当前批和后批。
* **交付门**：取批接口只交付 `next_batch` 对应 future；后批即使先 ready
  也留在槽里等待，当前批确认、游标前进后才会被交付。
* 构建失败的 future 会被摘除并在下次请求时重新提交（同一确定性批次）。

## SQLite 与重启

* `sessions(next_batch, ...)` + `confirmations` 两表，WAL 模式、
  `synchronous=FULL`；确认在 `BEGIN IMMEDIATE` 短事务内同时写确认记录和
  推进游标。
* 另含 `session_baselines`（每文件内容 sha256 基线）与
  `session_bad_files`（本会话实际报过 422 的文件名）两张表，支撑
  同名修复与未授权换图的区分。旧库（无这两张表）启动时自动迁移：
  以当前内容建立基线、把旧的 name+size 清单升级为文件名结构清单，
  原 `session_id` 与确认进度原样保留。
* 启动时 `restore()` 读取所有会话，按各自 `next_batch` 重新预取两槽。
  结构变更不再使启动失败：受影响会话只在被取批时返回 409。
* 数据库与样例挂载于独立路径（`/data/db/progress.db`、`/data/samples`），
  避免卷嵌套遮蔽。

## 实测结果

### 单元/集成测试（pytest，23 项全部通过）

```
.venv/bin/python -m pytest tests/ -q
# 23 passed
```

覆盖：种子确定性、跨构建字节一致、不同种子产生不同顺序/裁切、短末批、
坏图文件名上报、gap/duplicate 确认语义、管理器重启续训与字节一致、
两槽预取与顺序门、坏图修复后同批重试、**修复后重启仍用原会话 ID 且字节
一致、同名同大小替换正常图报 409 且游标停在原批、换图只影响相关会话、
结构变更不阻止启动而按会话阻断、旧库无基线表自动迁移续接**。

### 端到端冒烟（真实 uvicorn 子进程，`scripts/smoke_e2e.py`，全 PASS）

* `BUILD_DELAY=0.3s` 人为放慢构建：debug 显示每会话恰有槽 `[0,1]`；
  首次取批 0.03s 返回（预取已就绪），且交付的必为批 0（后批先备好被门控）；
* 未确认批 0 时重复取批返回相同 `batch_sha256`；
* 确认批 0 后重复确认 → `duplicate`、游标停在 1；跳批确认 → `gap`；
* **未确认批 1 时杀掉进程再启动**：新进程会话 `next_batch=1`，重取批 1 的
  文件名、裁切坐标、逐图 sha256、解码后字节与重启前完全一致；
* 注入截断 JPEG：返回 `422 {"bad_images": ["broken.jpg"]}`，游标不动，
  重试仍 422；替换为有效 PNG 后同批成功，随后按序跑完并以 409 收尾。
* **修图后重启**：把报过 422 的 `broken.jpg` 原地换成不同大小的有效图，
  杀掉进程并用同一 SQLite 库重启：服务正常启动，POST 同参数解析到原
  `session_id`、游标停在原批，重取的文件名、裁切坐标、逐图 sha256 与
  base64 解码字节与重启前完全一致。
* **正常图被同名同大小替换**：受影响会话取该批返回
  `409 {"changed_images": [...]}` 且游标不动；另一会话仍 `200` 领取自己
  未受影响的批次；还原文件后原批恢复可取。

### 并发压力（两会话同时预取）

包装构建函数计数实际并发，断言峰值不超过 2；两会话各自槽位均为
`{0,1}`，且跨会话交付仍严格按批 0→批 1 顺序。结果：
`CONCURRENCY OK (max simultaneous workers never exceeded 2)`。

复现：

```bash
.venv/bin/python -m pytest tests/ -q
.venv/bin/python -I scripts/smoke_e2e.py
```

## 待补项 / 已知边界

1. **本机未装 Docker**，`docker compose up --build` 未在本环境实跑；
   Compose 已通过 YAML 结构核对，挂载点与环境变量与本地冒烟一致，
   需在有 Docker 的机器上做一次容器内验收。
2. 批次图像以 base64 内嵌 JSON，单机样例集足够；超大批/高分辨率场景应
   改为二进制下载端点（如 `/batches/{idx}/items/{n}`）并加压缩。
3. 取批接口在线程池 future 上同步阻塞（FastAPI 线程池承载），当前两线程
   模型下没问题；多会话高并发时应换成 `asyncio` + `run_in_executor` 并
   增加请求级超时/取消。
4. 目前无认证与多租户隔离；训练端与服务默认部署在可信内网。
5. 数据集轮换（增删/改名文件）现在按会话返回 409 而不再阻止启动；旧库的
   内容基线在首次启动时以当时磁盘内容建立，因此**升级前就已发生且未伴随
   结构变化的同名替换无法被追溯**（升级后的任何替换都会被捕获）。需要
   跨轮换追踪时建议显式新建会话，后续可加清单版本校验接口。
6. 裁切固定 224×224；若需要可配置裁切尺寸，应纳入会话参数并参与
   `session_id` 派生，避免同种子下参数漂移。
