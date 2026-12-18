# labs-recommend — 每日推荐（兴趣画像 / 候选抓取 / 领域经典 / 可解释排序）

> 从库内阅读行为与显式研究兴趣建画像，抓取 arXiv 最新论文，结合领域经典检索，
> 产出"今天读什么"：命中区与热门补充分区展示，分数可复算，去重与降级都显式说明。

- **版本**：`1.54.0`（与主仓 zjnote 同号）｜**包名**：`labs_recommend`（4 个模块）
- **依赖**：`labs-core==1.54.0`、`labs-llm==1.54.0`、`labs-rag==1.54.0`、`labs-taxonomy==1.54.0`
- **Python**：≥3.11｜**许可**：MIT

## 1. 定位：在 zjnote 里的位置

| 关系 | 说明 |
|---|---|
| 主仓来源 | `zjnote/recommend/`（profile/fetch/classics/rank） |
| 分层位置 | L4 推荐；上游是 `labs-core`（库/配置）、`labs-llm`（TLDR/术语翻译）、`labs-rag`（关联库内论文）、`labs-taxonomy`（方向词/类目） |
| 谁依赖它 | 主仓 API/CLI（`recommend` 页与定时任务）；其它子仓不依赖它 |
| 独立安装能做什么 | 读取/维护兴趣画像；抓取 arXiv 候选并排序；检索/回退领域经典；把一期结果落盘与回看；记录本地反馈 |
| 独立安装不做什么 | 不自动下载或导入论文（入库走 `labs-ingest`）、不建索引、不管理 LLM 预算、不维护门类树 |

## 2. 开源参考与依据

### 2.1 外部数据源与格式（以代码为准）

| 来源 | 代码中的用法 | 说明 |
|---|---|---|
| **arXiv API** | `https://export.arxiv.org/api/query`，Atom XML；`search_query` 支持 `abs:"…"`、`AND/OR`、`cat:<类目>`；`sortBy=submittedDate`；`max_results` 夹在 1–200 | `fetch.search()`；批间节流 3 s；两次尝试；`fetch._parse` 取 `arxiv_id/title/abstract/published/authors/categories/url` |
| **OpenAlex API** | `api.openalex.org/works`（`filter=cited_by_count:>N,to_publication_date:YYYY-12-31`、`sort=cited_by_count:desc`、`topics.id:`、`mailto`）；`api.openalex.org/topics` 取 topic id | `classics.search_openalex()` / `topic_ids()`；摘要由 `abstract_inverted_index` 还原 |
| **Crossref / Semantic Scholar（可选备源）** | `api.crossref.org/works`（`query.bibliographic`、`is-referenced-by-count`）；`api.semanticscholar.org/graph/v1/paper/search`（`citationCount`） | 仅当 `ZJNOTE_CLASSICS_MULTISRC=1` / `ZJNOTE_CLASSICS_S2=1` 时启用，默认关闭 |
| **锚点清单（离线种子）** | 运行时文件 `<data_dir>/recommend/classics/anchors.json` | **不在代码根、不随本仓分发**；由主仓 `scripts/anchor_list_build.py` 从《领域经典锚点清单》编译 |

**锚点数据的位置与语义**：`classics.anchors()` 只读 `<data_dir>/recommend/classics/anchors.json` 的
`topics` 字段；文件缺失时返回 `{}`，经典区退回纯联网/缓存路径（可能为空，但不会伪造条目）。
锚点条目带 `cites_hint`、`why`、`arxiv_id/doi` 等人工核验字段；命中时 `evidence.source="anchor_list"`，
分数固定 `1.0`，被引数缺失写 `None` 而不是 0（`classics.py` 注释与测试）。

### 2.2 画像、评分与去重（自研公式，无外部排序标准）

- **画像**：`profile_entries` 三类条目 `stated`（显式声明）/`inferred`（系统推断）/`confirmed`（确认）；
  `effective()` 只返回 `stated+confirmed`，`inferred` 仅可查看/删除，不进推荐（拒绝黑箱画像）。
  `interest` 键可同时带 `disciplines` 与 `keywords`；`domains` 与 `disciplines` 返回**同一份数据**；
  `split_keywords()` 后台再按中英文逗号/分号/顿号/斜杠拆分并去重（前端只切逗号时会整串进查询）。
  `infer_from_activity()` 只从 `citation_audit` 的 doc 频次写 `inferred`（带置信度）。
- **资讯排序**（`rank._score`）：`0.65 × 关键词命中率 + 0.35 × 新鲜度 + 0.02 × 命中词数`，
  新鲜度 `1/(1+age_days/30)`，`published` 按 UTC 解析；这是本仓自定公式，可在测试中用固定 `now`
  逐项复算（不存在外部推荐算法/论文引用）。
- **经典排序**（`classics.classic_score`）：`log10(1 + citations) × 相关度 × 类型权重`；
  相关度 = 查询中**具体术语**在标题+摘要的命中比例，泛词（`_GENERIC`）不计；类型权重
  `article/proceedings-article=1.0`、`preprint=0.8`、`review=0.6`、`book=0.9`。相关度低于 0.60 不入选。
- **门槛与配额**：被引下限按该方向命中的总数自适应（`_min_citations`：≥1000 → 500，≥100 → 100，
  否则 50）；经典配额 `quota(total)` = `clamp(round(0.25×当期条目数), 2, 4)`（`QUOTA_RATIO/MIN/MAX`）；
  当年论文不算经典（`YEAR_LAG=1`）。
- **方向检索式**：`doc_tax` 按论文数取方向分布；英文检索词来自 `labs-taxonomy` 的方向
  `keywords`/`aliases`/`arxiv_cats`（不是从 slug 末段猜词）；取前 4 个非泛词拼成查询；
  方向顺序按"可用锚点数 → 论文数"，并按日期轮转起始方向（`_direction_queries`、`pick`）。
- **去重**：资讯去重窗口读 `recommend.suppress_days`（`labs-core` 默认 7 天）；经典回收窗口读
  `recommend.classics_recycle_days`（默认 30 天）；推荐记录写入 `recommend_seen`。
  经典去重键 `classic_key()` 三档：`arxiv_id` → `doi:<lower>` → `t:<sha1(规范化标题)[:12]>`，
  不允许空键；没有 arXiv 号且无 `.pdf` 链接的条目 `importable()=False`，不推荐（无法一键入库）。

### 2.3 查询回退与离线降级

- `build_queries()` 依次生成"前 3 词短语 AND → 前 6 词 OR → 最短单词"回退链；`translate_terms()`
  把中文关键词经 `query_rewrite` 路由 + `RECOMMEND_TERMS` 模板翻成英文检索词（带缓存），
  LLM 不可用时**丢弃中文词**继续，不让推荐整体失败。
- `fill_supplement()` 在命中不足时抓"近期热门"补齐：只补不在库、未推过、未在命中里的条目，
  打 `supplement=True` + 固定原因串，单独成区，不混入命中区；抓取失败返回空，不伪造条目。
- `classics.pick()` 逐方向：周缓存（7 天）→ 实时 OpenAlex（可重试；429 允许用过期缓存并标注
  `stale_days`）→ 可选 Crossref/S2 备源 → 锚点清单；每方向记录 `diag`（tried/available/picked/source）；
  彻底失败写 `degraded` 与 `degraded_topics`，不静默。
- `run_daily()` 预算不足时跳过 TLDR（`llm_enabled=False`），本地排序仍返回；总预算默认 600 s，
  超时返回 `partial=True` 与已得结果；同一天已有 `data/recommend/<day>.json` 时直接返回缓存，
  `force=True` 才重跑。

## 3. 机制与正确性保障

**关键不变量**

1. **画像隔离**：`inferred` 不进入 `effective()`；显式兴趣与自动推断可逐条查看/删除。
2. **分区不混**：命中区 `items` 与热门补充 `supplement` 分开；经典 `classics` 独立分区；
   `evidence.source` 按实际来源写（`OpenAlex`/`OpenAlex(cache)`/`OpenAlex(cache-stale)`/`Crossref`/
   `Semantic Scholar`/`anchor_list`），不把缓存或锚点标成实时引用量。
3. **去重可计数**：已在库 `skipped_in_library`、窗口内已推 `skipped_seen`、无渠道 `skipped_nochannel`
   都写入 payload/diag；`recommend_seen` 同时记录命中、补充与经典（经典键与 `classic_key` 一致）。
4. **可解释**：每条资讯带 `score`（公式可复算）；每条经典带 `evidence`（cited_by_count、query、
   min_citations、hits、fetched_at）；`classics.diag` 给出每方向诊断。
5. **落盘幂等**：一期推荐双写 `data/recommend/<day>.json` 与 `recommend_runs` 表；历史只保留最近
   `KEEP_RUNS=30` 期（表与文件一起裁剪）；`history` 在表为空时会先从历史文件一次性补录再读表，
   `get_run` 表→文件回退，`delete_run` 表与文件双删。
6. **失败显式**：抓取失败且无候选时返回 `error/hint`；LLM 单条失败写 `llm_error` 不拖死整期；
   经典失败写 `degraded`/`degraded_topics`；`classics.pick` 不写 `recommend_seen`（由 `run_daily` 统一记）。

**测试证据**：本仓 `tests/test_contract.py` 19 个测试函数，覆盖独立性、画像聚合/隔离/关键词拆分、
经典检索词来自 taxonomy、方向检索式黄金值、配额与引用门槛、三档去重键、经典分数可复算、
`run_daily` 排序与条目键集、在库/已推过滤与计数、窗口读调用方 settings、热门补充去重与离线降级、
周缓存选取、锚点兜底、关闭经典、落盘/回看/删除闭环。测试把时区固定为 UTC，并把 `urlopen` 换成
"调用即失败" + monkeypatch 外部依赖，保证离线可复现；Python 3.14 环境实测 `pytest tests -q` 为 19 passed。
主仓对应测试：`test_round27_anchors.py`（锚点解析零捏造 + 相关性闸门）、`test_round32.py`（经典去重键）、
`test_round45_e5.py`（Crossref 备源与引用门槛自适应）、`test_v1140.py`（关键词拆分/查询链/翻译降级）。

## 4. 快速开始

```bash
pip install -e ../labs-core ../labs-llm ../labs-rag ../labs-taxonomy   # 或从索引安装
pip install -e .
python -m labs_recommend --selftest   # 不联网、不写库
python -m pytest tests -q             # 19 passed；不联网
```

```python
import os
os.environ["ZJNOTE_HOME"] = "/path/to/your/library"
from labs_core.config import load_settings
from labs_recommend import profile, rank

s = load_settings()
print(profile.effective(s)["keywords"])        # 显式画像；空则需在设置页声明或由库内标签兜底

# 跑一期：fresh 候选走 arXiv（需要网络），当日已有结果则直接读缓存
run = rank.run_daily(s, limit=5)
if run.get("error"):
    print("抓取失败：", run["error"], run.get("hint"))
else:
    print([x["arxiv_id"] for x in run["items"]], run["classics_degraded"])

# 历史回看（不联网）
print([r["day"] for r in rank.history(s, limit=7)])
```

**离线/受限网络提示**：`run_daily` 的候选抓取走 arXiv，经典区走 OpenAlex/缓存/锚点；`use_web` 参数当前
只写入 payload，**不改变抓取路径**，不要把它当成离线开关。需要完全离线时，先确保当日
`data/recommend/<day>.json` 已存在（会直接返回缓存），或只调用 `profile.effective()`、`rank.history()`、
`classics.pick()`（在周缓存/锚点已就绪时）。`classics.pick()` 需要传入连接：

```python
from labs_core import store
from labs_recommend import classics
c = store.connect(s)
out = classics.pick(s, c, limit=2)       # 无网时：周缓存 → 锚点清单 → degraded 原因
print(len(out["items"]), out["degraded"], out["diag"]["directions_tried"])
```

## 5. 依赖与兼容

- **硬依赖**：`labs-core==1.54.0`、`labs-llm==1.54.0`、`labs-rag==1.54.0`、`labs-taxonomy==1.54.0`；
  Python ≥3.11 标准库（`urllib`、`sqlite3` 等）。`fetch.py` 不依赖第三方 HTTP 库。
- **同号策略**：与主仓同号 `1.54.0`；源码由 `opensource/build_repos.py` 从主仓派生；修 bug 应改主仓后
  重新生成（`.generated.json` 记录源 commit 与哈希）。
- **许可注意**：本仓自身 MIT；依赖链为 `labs-recommend → labs-rag → labs-reading`（AGPL-3.0-or-later，
  核心依赖 PyMuPDF），因此含这些模块的组合分发按主仓 `NOTICE` 的 AGPL 组合义务处理。
- **数据位置**：推荐结果 `data/recommend/<day>.json`；经典缓存 `data/recommend/classics/<topic>-<YYYY-Www>.json`；
  锚点 `data/recommend/classics/anchors.json`；反馈 `data/recommend/feedback.jsonl`；
  历史表 `recommend_runs`、去重表 `recommend_seen`（在 `data/index.sqlite`）。

## 6. 边界与非目标

- **不负责**：论文下载/入库（不自动入库；`fetch` 模块 docstring 明确"结果只作候选"）；PDF 解析/翻译；
  LLM 路由与预算；门类树维护；RAG 索引；前端展示。
- **不做**：模型训练/在线学习；基于 embedding 的语义召回（重排是本地词面相似度 + 时间衰减）；
  Google Scholar/Web 搜索；跨用户协同过滤；反馈自动喂给模型（`feedback()` 只写本地 JSONL）。
- **已知限制/易误读点**：
  - `use_web` 仅记录在 payload，不改抓取行为；`fetch.hot_query()` 返回空串（占位），热门补充实际由
    `fill_supplement()` 的"空查询 + 类目"完成（无类目时 `fetch.search` 回退 `cat:cs.LG`）；
    `rank.SUPPRESS_DAYS=30` 是遗留常量，实际窗口以 `recommend.suppress_days` 配置为准（`labs-core` 默认 7 天）。
  - 新鲜候选与经典实时检索依赖网络；OpenAlex 可能限流（代码注释记录了无 key 共享出口的 429 场景）；
    Crossref/S2 备源默认关闭，需显式设环境变量；锚点清单需另行生成，缺失时经典区可能为空；
    `degraded` 可能为空但 `items` 为空——以 `diag` 为准。
  - `run_daily` 对同一日期幂等，但跨时区/跨日行为随时间变化；单条 TLDR 失败只记 `llm_error`，不重试；
    总预算耗尽返回部分结果并置 `partial=True`；经典候选的相关性/引用门槛为启发式。

## 7. 许可与引用

- **本仓许可**：MIT（`LICENSE`，Copyright (c) 2026 zjnote contributors）；依赖与第三方许可见 `NOTICE`。
- **组合分发**：依赖链包含 `labs-reading`（AGPL-3.0-or-later）；与 zjnote 阅读器/离线包组合分发时按
  **AGPL-3.0-or-later** 履行义务，详见主仓 `LICENSE`、`LICENSE-AGPL-3.0-or-later.txt`、`NOTICE`、
  `SOURCE-OFFER.md`；本文件不构成法律意见。
- **仓库**：主仓 <https://github.com/CWave-007/zjnote>；本仓
  <https://github.com/CWave-007/zjnote-labs-recommend>。引用见主仓 `CITATION.cff`。
