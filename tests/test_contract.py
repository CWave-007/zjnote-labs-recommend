"""labs-recommend 契约测试：独立安装后必须成立的**行为**契约（不联网、不调 LLM、不碰真库）。

判据（每条都可判定）：
  1. 独立性：主仓 `zjnote` 不可导入；
  2. 兴趣画像：从库内合成数据聚合出主题/关键词/门类（按代码实际字段语义：`tags_json` 热度 +
     `documents.domain` 分布；显式声明走 `profile_entries` 的 stated/confirmed，inferred 不得进入）；
  3. 经典清单：从 taxonomy 门类树取**英文**关键词/别名 → 方向检索式（逐字黄金值）；
  4. 排序：固定 `time.time()` 与 UTC 后，`_score` 与 `classic_score` 都是可复算的常量，
     `run_daily` 的顺序严格等于分数降序；
  5. 去重/已读过滤：已在库（`documents.arxiv`）与已推过（`recommend_seen`）都会被滤掉并计数。

**为什么整份文件把 TZ 固定成 UTC**：`rank._score()` 用 `time.mktime(time.strptime(published))`
把发布日期解释成**本地时区午夜**（rank.py:72-76），`classics.search_openalex` 用
`time.localtime().tm_year` 算年份滞后。同一个候选在不同时区算出的分数不同，黄金值必须钉死时区
才可复现——这本身就是一条应当记录的行为约束。

**黄金值来源**：本仓（labs-recommend 1.44.28，派生自主仓 zjnote 1.44.28）+ 共享 fixture，
在 UTC + `NOW=1790000000.0` 下实测取得，签入本文件作为回归门。任何改动的分数/字符串变化都会红灯。

不联网的实现方式：文件级 autouse fixture 把 `urllib.request.urlopen` 换成"调用即失败"，
`fetch.search` / `classics.search_openalex` 等外部 I/O 一律 monkeypatch；LLM 走
`budget.require` 触发预算降级，绝不进入真实请求。
"""
from __future__ import annotations

import importlib.util
import json
import os
import pathlib
import time
import types
import urllib.request

import pytest

from fixtures import make_settings, insert_doc

# 固定基准时间（UTC 2026-09-21T14:13:20Z）；所有分数黄金值都在这个 now 下取得。
NOW = 1790000000.0
DAY = "2026-11-20"


@pytest.fixture(scope="module", autouse=True)
def _utc_timezone():
    """把进程时区钉成 UTC：`_score`/`search_openalex` 都吃本地时区，不钉死黄金值不可复现。"""
    old = os.environ.get("TZ")
    os.environ["TZ"] = "UTC"
    if hasattr(time, "tzset"):
        time.tzset()
    try:
        yield
    finally:
        if old is None:
            os.environ.pop("TZ", None)
        else:
            os.environ["TZ"] = old
        if hasattr(time, "tzset"):
            time.tzset()


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    """任何一条测试里只要有人真的去联网，就以 AssertionError 立刻失败（不是静默跳过）。"""

    def _boom(*a, **k):
        raise AssertionError("契约测试禁止联网：urllib.request.urlopen 被调用了")

    monkeypatch.setattr(urllib.request, "urlopen", _boom)


class _FixedTime:
    """给 rank 模块换一个"时间模块代理"：只冻结 `time()`，其余（strftime/mktime/strptime）透传。

    为什么不直接 patch `time.time`：那样会同时改掉 pytest 自己的计时，副作用面更大；
    rank.py 里是 `import time` 后调用 `time.time()`，替换模块属性是同一语义且作用域明确。
    """

    def __init__(self, ts: float) -> None:
        self._ts = ts

    def time(self) -> float:
        return self._ts

    def __getattr__(self, name):
        return getattr(time, name)


# 4 条候选：命中 1 个词 / 命中 1 个长短语 / 完全不命中 / 命中 2 个词（后者用于验证排序上限）。
CANDIDATES = [
    {"arxiv_id": "2501.00001", "title": "Mixture of Experts Serving at Scale",
     "abstract": "an efficient serving system", "published": "2026-09-01"},
    {"arxiv_id": "2501.00002", "title": "Paged Attention Revisited",
     "abstract": "kv cache paged attention", "published": "2026-03-01"},
    {"arxiv_id": "2501.00003", "title": "Unrelated Biology of Cells",
     "abstract": "no overlap here", "published": "2024-01-01"},
    {"arxiv_id": "2501.00004", "title": "Serving with paged attention",
     "abstract": "", "published": "2026-08-01"},
]
# 注意顺序：`profile.effective()` 返回的是 `sorted(set(...))`，所以画像关键词是字典序
# （"paged attention" 在 "serving" 之前）。这里按同一顺序书写，才能保证 run_daily 的
# `payload["keywords"]` 与本地常量逐字相等。
KEYWORDS = ["paged attention", "serving"]


def _prepare_daily(monkeypatch, tmp_path, *, keywords=None):
    """建空库 + 写 stated 画像，并把 run_daily 的全部外部依赖换成确定性替身。"""
    from labs_recommend import classics, fetch, profile, rank
    import labs_llm.budget as budget

    s, conn = make_settings(tmp_path)
    profile.upsert(s, "stated", "interest", {
        "disciplines": ["electronics/photonics/optics.cpo", "computer_science/networks"],
        "keywords": list(keywords or KEYWORDS)})

    monkeypatch.setattr(fetch, "search",
                        lambda query, max_results=40, categories=None, sort="submittedDate", **kw:
                        [dict(c) for c in CANDIDATES])
    # 中文关键词翻译会调 LLM；这里直接返回原词，保证 0 次模型调用。
    monkeypatch.setattr(fetch, "translate_terms",
                        lambda settings, keywords, limit=8: list(keywords))
    monkeypatch.setattr(fetch, "build_query",
                        lambda domains, keywords, max_terms=8: ('abs:"x"', ["cs.LG"]))
    monkeypatch.setattr(fetch, "build_queries",
                        lambda domains, keywords, terms: ['abs:"serving"'])

    # 预算"已超" ⇒ rank 只做本地重排，绝不构造 LLM 客户端（此处若走真实路径会联网）。
    def _budget_exceeded(*a, **k):
        raise budget.BudgetExceeded("test cap", 0, 0)

    monkeypatch.setattr(budget, "require", _budget_exceeded)
    # 经典区会去 OpenAlex 联网；本组测试只验证"资讯排序"，经典区替换成空结果。
    monkeypatch.setattr(classics, "pick",
                        lambda settings, conn, limit=2, dirs=8, today=None:
                        {"items": [], "evidence": [], "degraded": "", "diag": {}})

    monkeypatch.setattr(rank, "time", _FixedTime(NOW))
    # 注意：`load_settings()` 把 `raw["recommend"]` 直接绑到模块级 DEFAULT_RECOMMEND（同一对象，
    # 无深拷贝），**原地改会污染整个进程的默认值**；所以这里整体替换成新 dict 而不是改字段。
    s.raw["recommend"] = dict(s.raw.get("recommend") or {}, min_candidates=1)
    return s, conn, rank, fetch


# ---------------------------------------------------------------------------
# 1. 独立性
# ---------------------------------------------------------------------------


def test_main_repo_not_importable():
    """这条断言在证明：本仓可以脱离主仓独立工作 —— 解释器里根本没有主仓包。"""
    assert importlib.util.find_spec("zjnote") is None, "环境里存在主仓 zjnote，独立性验证无效"


def test_public_modules_import_standalone():
    """这条断言在证明：四个源模块在独立环境里都能 import（依赖 labs-core/llm/rag/taxonomy 齐全），
    且对外可用的入口函数确实存在（不是只有空壳）。"""
    import labs_recommend
    from labs_recommend import classics, fetch, profile, rank

    assert labs_recommend.__version__.count(".") == 2
    for fn in (profile.effective, profile.split_keywords, profile.upsert,
               classics.pick, classics.classic_score, classics.classic_key,
               fetch.build_query, fetch.build_queries, rank.run_daily, rank.fill_supplement):
        assert callable(fn)


# ---------------------------------------------------------------------------
# 2. 兴趣画像
# ---------------------------------------------------------------------------


def test_interest_profile_aggregates_library_activity(tmp_path):
    """这条断言在证明：没有显式声明时，画像主题/关键词/门类来自库内实际分布 ——
    关键词 = `documents.tags_json` 里出现次数最多的前 12 个（同频保持首次出现顺序），
    门类 = `documents.domain` 篇数最多的前 3 个。"""
    from labs_recommend import rank

    s, conn = make_settings(tmp_path)
    docs = [
        ("electronics/a1", ["MoE", "serving"]),
        ("electronics/a2", ["MoE", "optical interconnect"]),
        ("electronics/a3", ["MoE"]),
        ("ml/b1", ["serving"]),
        ("ml/b2", ["serving"]),
        ("notes/c1", ["kv cache"]),
    ]
    for doc_id, tags in docs:
        insert_doc(conn, s, doc_id=doc_id, meta={"title": doc_id},
                   tags_json=json.dumps(tags))

    keywords, domains = rank._profile_terms(s, conn)
    # MoE=3 / serving=3 / 其余各 1：前两项同频，按首次出现顺序排。
    assert keywords == ["MoE", "serving", "optical interconnect", "kv cache"]
    assert domains == ["electronics", "ml", "notes"]


def test_stated_interest_profile_shape_and_isolation(tmp_path):
    """这条断言在证明：显式声明的兴趣（stated）进画像、系统推断（inferred）不进；
    `interest` 这个键把门类 slug 与关键词一起带进来，且 `domains`/`disciplines` 是**同一份数据**
    （历史接口读 domains、推荐读 disciplines，曾因此出现"保存成功但回读为空"）。"""
    from labs_recommend import profile

    s, conn = make_settings(tmp_path)
    profile.upsert(s, "stated", "interest", {
        "disciplines": ["electronics/photonics/optics.cpo", "computer_science/networks"],
        "keywords": ["AIDC；MoE建模", "paged attention"]})
    profile.upsert(s, "inferred", "frequent_doc:ml/x", {"doc_id": "ml/x", "count": 3},
                   confidence=0.5)

    eff = profile.effective(s, conn=conn)
    # 逐字黄金值：门类去重 + 排序；关键词被"；"拆开并规范化。
    assert eff["domains"] == ["computer_science/networks", "electronics/photonics/optics.cpo"]
    assert eff["disciplines"] == eff["domains"]
    assert eff["keywords"] == ["AIDC", "MoE建模", "paged attention"]
    # 只有 stated 的那一条进入 entries —— inferred 必须被排除（不做黑箱画像）。
    assert len(eff["entries"]) == 1 and eff["entries"][0]["kind"] == "stated"
    assert len(profile.list_entries(s, kind="inferred", conn=conn)) == 1

    with pytest.raises(ValueError):
        profile.upsert(s, "bogus", "k", "v")


def test_split_keywords_normalizes_separators():
    """这条断言在证明：后端会把中英文逗号/分号/顿号/斜杠都当分隔符再拆一次（前端只切逗号，
    `AIDC；MoE建模` 会整串进 arXiv 精确短语查询 → 0 候选），并做去重与句号剥离。"""
    from labs_recommend import profile

    assert profile.split_keywords(["AIDC；MoE建模", "a/b", "x、y"]) == [
        "AIDC", "MoE建模", "a", "b", "x", "y"]
    assert profile.split_keywords(["dup", "dup。", "dup"]) == ["dup"]


# ---------------------------------------------------------------------------
# 3. 经典清单（门类树 → 英文检索式）
# ---------------------------------------------------------------------------


def test_classic_topic_terms_come_from_taxonomy():
    """这条断言在证明：经典检索式用的是 taxonomy 门类节点的**英文** keywords/aliases/cats
    （slug 末段 `cpo` 会检索出无关论文），而不是 slug 猜测；未知方向返回空 dict。"""
    from labs_recommend import classics

    meta = classics._topic_terms("optics.cpo")
    assert meta["name"] == "光互连与共封装光学"
    assert meta["field_name"] == "光电子学"
    # 逐字黄金值：前 4 个英文关键词就是方向检索式的种子词。
    assert meta["keywords"][:4] == ["optical interconnect", "optical interconnects",
                                   "co-packaged optics", "co-packaged"]
    assert meta["aliases"] == ["optical interconnect", "CPO", "co-packaged optics", "NPO", "LPO"]
    assert meta["cats"] == ["physics.optics", "eess.SP", "cs.ET"]
    assert classics._topic_terms("no.such.topic") == {}


def test_classic_direction_queries_use_library_distribution(tmp_path):
    """这条断言在证明：方向清单来自 `doc_tax` 的论文数分布（降序），检索式 = 该方向前 4 个
    **非泛词**关键词拼成（`_GENERIC` 里的 efficiency/performance 等会被剔掉），并随包带上 arXiv 类目。"""
    from labs_recommend import classics

    s, conn = make_settings(tmp_path)
    for doc_id, topic in [("electronics/a1", "optics.cpo"), ("electronics/a2", "optics.cpo"),
                          ("ml/b1", "optics.transmission"),
                          ("ml/b2", "optics.silicon-photonics")]:
        conn.execute("insert into doc_tax(doc_id, topic) values(?,?)", (doc_id, topic))
    conn.commit()

    dirs = classics._direction_queries(s, conn, limit=8)
    assert [d["topic"] for d in dirs] == [
        "optics.cpo", "optics.silicon-photonics", "optics.transmission"]
    assert dirs[0]["papers"] == 2 and dirs[0]["label"] == "光互连与共封装光学"
    # 逐字黄金值：检索式就是关键词前四项原样空格拼接。
    assert dirs[0]["query"] == ("optical interconnect optical interconnects"
                               " co-packaged optics co-packaged")
    assert dirs[1]["query"] == "silicon photonics silicon photonic microring micro-ring"
    assert dirs[2]["query"] == "pam4 pam-4 imdd im-dd"
    assert dirs[0]["classic_query"] == dirs[0]["query"]
    assert dirs[0]["cats"] == ["physics.optics", "eess.SP", "cs.ET"]


def test_classic_quota_and_citation_floor():
    """这条断言在证明：经典配额是比例式（总量的 25%，夹在 2–4 条），被引门槛按该方向命中数自适应。"""
    from labs_recommend import classics

    assert [classics.quota(n) for n in (0, 4, 8, 10, 12, 16, 24, 40)] == [2, 2, 2, 2, 3, 4, 4, 4]
    assert [classics._min_citations(h) for h in (None, 0, 99, 100, 999, 1000)] == [
        50, 50, 50, 100, 100, 500]


def test_classic_key_is_three_tier_and_importable_gate():
    """这条断言在证明：经典去重键是 arxiv → doi → 规范化标题哈希三档（老实现只有前两档，
    Triton 这类 workshop 文章键为空串 ⇒ 每天都重复推荐）；无 arXiv 号也无 pdf 链接的条目
    被 `importable()` 判定为"无法一键入库"。"""
    from labs_recommend import classics

    assert classics.classic_key({"arxiv_id": "2507.12345"}) == "2507.12345"
    assert classics.classic_key({"doi": "https://doi.org/10.1145/1234567.7654321"}) == \
        "doi:10.1145/1234567.7654321"
    # 逐字黄金值：标题 "Attention Is All You Need" 的 sha1 前 12 位。
    assert classics.classic_key({"title": "Attention Is All You Need"}) == "t:0ea83918854b"
    assert classics.classic_key({"title": "  "}) == ""

    assert classics.importable({"arxiv_id": "2507.1"}) is True
    assert classics.importable({"pdf_url": "https://example.org/x.pdf"}) is True
    assert classics.importable({"title": "only a title"}) is False
    assert classics.importable({"doi": "10.1109/JLT.2020.1"}) is False     # doi 不是下载渠道


def test_classic_score_is_explainable_constant():
    """这条断言在证明：经典分数 = log10(1+被引) × 相关度 × 类型权重，可逐项复算；
    相关度是"具体术语命中比例"（泛词不计），不是一个黑箱排序键。"""
    import math

    from labs_recommend import classics

    query = "optical interconnect optical interconnects co-packaged optics co-packaged"
    item = {"title": "Optical Interconnect for Co-Packaged Optics in AI Datacenters",
            "abstract": "", "citations": 1234, "type": "article"}
    assert classics._relevance(item, query) == 0.907
    assert classics.classic_score(item, query) == 2.8041
    # 分解复算：权重表 article=1.0；log10(1235)=3.0917…
    assert classics.classic_score(item, query) == round(
        math.log10(1 + 1234) * 0.907 * 1.0, 4)
    # 零被引 ⇒ 0 分（不是默认 1.0），review 类型权重 0.6 也写进同一公式。
    assert classics.classic_score({"citations": 0, "type": "review"}, query) == 0.0


# ---------------------------------------------------------------------------
# 4. 排序（本地重排 + 分数分解）
# ---------------------------------------------------------------------------


def test_score_formula_decomposition():
    """这条断言在证明：`_score` 的三个可解释分量——关键词命中率 0.65、时间衰减 0.35、
    每命中一个词再加 0.02——都能从候选字段独立复算出来（这就是"分数解释"的实际结构）。"""
    from labs_recommend import rank

    c1, c2 = CANDIDATES[0], CANDIDATES[1]
    assert rank._score(c1, KEYWORDS, NOW) == 0.5525
    assert rank._score(c2, KEYWORDS, NOW) == 0.3898
    assert rank._score(CANDIDATES[3], KEYWORDS, NOW) == 0.8187
    assert rank._score(CANDIDATES[3], KEYWORDS, NOW) > rank._score(c1, KEYWORDS, NOW)

    age = (NOW - time.mktime(time.strptime(c1["published"], "%Y-%m-%d"))) / 86400.0
    recency = 1.0 / (1.0 + age / 30.0)
    hits = 1                                    # 只命中 "serving"
    assert rank._score(c1, KEYWORDS, NOW) == round(
        hits / len(KEYWORDS) * 0.65 + recency * 0.35 + hits * 0.02, 4)


def test_run_daily_orders_by_score_and_reports_explanation(monkeypatch, tmp_path):
    """这条断言在证明：`run_daily` 的输出顺序严格等于分数降序，每条的可解释部分只有 `score`
    一个字段（值等于上面的公式），且预算不足时降级为"只重排、不调 LLM"而不是整体失败。"""
    s, conn, rank, fetch = _prepare_daily(monkeypatch, tmp_path)
    payload = rank.run_daily(s, limit=2, day=DAY)

    # 逐字黄金值：两个关键词全命中的最新论文（0.8187）压过只命中一个的老论文（0.5525）。
    assert [x["arxiv_id"] for x in payload["items"]] == ["2501.00004", "2501.00001"]
    assert [x["score"] for x in payload["items"]] == [0.8187, 0.5525]
    assert payload["items"][0]["score"] >= payload["items"][1]["score"]
    # 实际条目结构：排序解释**只有 score 一个数**（无"关键词 0.65 / 新鲜度 0.35"分解字段）。
    assert sorted(payload["items"][0]) == ["abstract", "arxiv_id", "published", "score", "title"]
    assert payload["items"][0]["score"] == rank._score(CANDIDATES[3], KEYWORDS, NOW)

    assert payload["llm_enabled"] is False            # 预算降级：没有进入 LLM 分支
    assert payload["candidates"] == 4
    assert payload["query"] == 'abs:"serving"' and payload["categories"] == ["cs.LG"]
    assert payload["keywords"] == KEYWORDS
    assert payload["day"] == DAY and payload["from_cache"] is False


def test_run_daily_filters_library_and_already_recommended(monkeypatch, tmp_path):
    """这条断言在证明：两条去重闸门都真实生效并计数 ——
    ① 已在库（`documents.arxiv` 命中）→ `skipped_in_library`；
    ② 已推过（`recommend_seen` 记录）→ `skipped_seen`；两者都不允许出现在 items 里。"""
    s, conn, rank, fetch = _prepare_daily(monkeypatch, tmp_path)
    insert_doc(conn, s, doc_id="electronics/inlib", meta={"title": "Already In Library"},
               arxiv="2501.00003")
    today = time.strftime("%Y-%m-%d")          # 落"今天"，无论窗口是 0 还是 N 天都算刚推过
    conn.execute("insert into recommend_seen(arxiv_id,first_day,last_day,times)"
                 " values(?,?,?,1)", ("2501.00004", today, today))
    conn.commit()

    payload = rank.run_daily(s, limit=4, day=DAY)
    ids = [x["arxiv_id"] for x in payload["items"]]
    assert "2501.00003" not in ids               # 已在库
    assert "2501.00004" not in ids               # 已推荐过
    assert payload["skipped_in_library"] == 1
    assert payload["skipped_seen"] == 1
    assert ids == ["2501.00001", "2501.00002"]   # 只剩两条干净候选


def test_seen_window_uses_caller_settings(monkeypatch, tmp_path):
    """R50/F-20 口径：`_seen_recent()` 的窗口宽度取**调用方传入的 settings**（payload 报告的
    `suppress_days` 与实际过滤窗口必须同源）；只有完全没传 settings 时才退回进程全局。

    这条断言在独立安装下也可复现：入参 settings 的 suppress_days 必须**真的生效**。
    """
    s, conn, rank, fetch = _prepare_daily(monkeypatch, tmp_path)
    old_day = time.strftime("%Y-%m-%d", time.localtime(time.time() - 60 * 86400))
    conn.execute("insert into recommend_seen(arxiv_id,first_day,last_day,times)"
                 " values(?,?,?,1)", ("2501.00004", old_day, old_day))
    conn.commit()
    # 入参 settings 说"永久去重"（0）⇒ 60 天前的记录也必须被滤掉（默认口径）。
    s.raw["recommend"] = dict(s.raw.get("recommend") or {}, suppress_days=0)
    payload = rank.run_daily(s, limit=4, day=DAY)
    assert payload["suppress_days"] == 0
    assert "2501.00004" not in [x["arxiv_id"] for x in payload["items"]]
    assert payload["skipped_seen"] >= 1

    # 入参 settings 改成 7 天窗口 ⇒ 同一条 60 天前记录立刻不再被滤掉（证明调用方口径生效）。
    s.raw["recommend"] = dict(s.raw.get("recommend") or {}, suppress_days=7)
    payload2 = rank.run_daily(s, limit=4, day="2026-11-21", force=True)
    assert payload2["suppress_days"] == 7
    assert "2501.00004" in [x["arxiv_id"] for x in payload2["items"]]


def test_supplement_fills_shortfall_with_dedupe(monkeypatch):
    """这条断言在证明：命中不足时的"热门补充"是可判定的 —— 只补不在库、未推过、未在命中里的条目，
    打 `supplement=True` + 固定原因串，分数仍走同一 `_score`；`fetch=None` 时经
    `__import__("labs_recommend.fetch")` 动态导入（生成器已改写，独立安装下必须解析到本仓）。"""
    from labs_recommend import fetch as fetch_mod
    from labs_recommend import rank

    hot = [
        {"arxiv_id": "2601.00001", "title": "A", "abstract": "", "published": "2026-09-10"},
        {"arxiv_id": "2601.00002", "title": "B", "abstract": "", "published": "2026-09-10"},
        {"arxiv_id": "2601.00003", "title": "C", "abstract": "", "published": "2026-09-10"},
    ]
    monkeypatch.setattr(fetch_mod, "search",
                        lambda q, max_results=24, categories=None, **kw: [dict(x) for x in hot])

    sup = rank.fill_supplement([], KEYWORDS, limit=2, cats=["cs.LG"], have={"2601.00002"},
                               seen=set(), now=NOW, fetch=None)
    assert [x["arxiv_id"] for x in sup] == ["2601.00001", "2601.00003"]
    assert sup[0]["score"] == 0.2524                          # 零命中，只剩时间衰减项
    assert sup[0]["supplement"] is True
    assert sup[0]["supplement_reason"] == "近期热门（未命中你的关键词）"

    # 已够数就不补（返回空列表，而不是把热门硬塞进命中区）。
    assert rank.fill_supplement([{"arxiv_id": "x"}, {"arxiv_id": "y"}], KEYWORDS, limit=2,
                                cats=[], have=set(), seen=set(), now=NOW) == []

    # 离线/异常时返回空（不静默造数），调用方仍会如实展示"命中为空"。
    def _offline(*a, **k):
        raise RuntimeError("offline")

    monkeypatch.setattr(fetch_mod, "search", _offline)
    assert rank.fill_supplement([], KEYWORDS, limit=2, cats=[], have=set(), seen=set(),
                                now=NOW, fetch=None) == []


# ---------------------------------------------------------------------------
# 5. 经典选取层（离线两路：周缓存 / 锚点清单）
# ---------------------------------------------------------------------------


def _seed_direction(conn, topic="optics.cpo", n=2):
    """给 `doc_tax` 塞 n 篇同方向论文：`_direction_queries` 的方向清单只认库内分布。"""
    for i in range(n):
        conn.execute("insert into doc_tax(doc_id, topic) values(?,?)",
                     (f"electronics/d{i}", topic))
    conn.commit()


def _raise_offline(*a, **k):
    """模拟 OpenAlex 不可达（429/超时/DNS 抖动）：三条检索入口统一失败。"""
    raise RuntimeError("offline")


def test_classic_pick_from_week_cache(tmp_path):
    """这条断言在证明：方向缓存命中时**完全不联网**，选取层仍然执行引用门槛（≥50）、
    相关度门槛（≥0.60）、可入库门槛（无 arXiv/PDF 直接跳过并计数），并给出逐方向诊断。"""
    from labs_recommend import classics

    s, conn = make_settings(tmp_path)
    _seed_direction(conn)
    cache_dir = pathlib.Path(s.data_dir) / "recommend" / "classics"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"optics.cpo-{time.strftime('%Y-W%W')}.json"
    cache_path.write_text(json.dumps({
        "fetched": time.time(), "query": "optical interconnect co-packaged optics",
        "items": [
            {"title": "Optical Interconnect Technology for Co-Packaged Optics",
             "citations": 1500, "type": "article", "arxiv_id": "2501.11111", "doi": "",
             "_abstract": "optical interconnect co-packaged optics"},
            {"title": "Co-Packaged Optics and Optical Interconnect Scaling",
             "citations": 300, "type": "article", "arxiv_id": "",
             "doi": "10.1109/JLT.2020.1234567", "_abstract": ""},
            {"title": "Fiber Sensing with Hollow Core Fiber", "citations": 9000,
             "type": "article", "arxiv_id": "2501.22222", "doi": "", "_abstract": ""},
            {"title": "Optical Interconnect Review Without Channel", "citations": 800,
             "type": "article", "arxiv_id": "", "doi": "", "_abstract": ""},
        ]}, ensure_ascii=False), encoding="utf-8")

    out = classics.pick(s, conn, limit=2, today=DAY)
    assert [x["title"] for x in out["items"]] == [
        "Optical Interconnect Technology for Co-Packaged Optics"]
    assert out["items"][0]["score"] == 2.881
    assert out["items"][0]["evidence"]["cited_by_count"] == 1500
    assert out["items"][0]["evidence"]["min_citations"] == 50      # hits 未知 ⇒ 默认门槛
    # 相关度不足的（光纤传感）与无可入库渠道的（DOI-only / 无标识）都被挡掉并计数。
    assert out["skipped_nochannel"] == 2
    assert out["diag"]["directions_tried"][0]["source"] == "cache"
    assert out["diag"]["recycle_days"] == 30


def test_classic_pick_anchor_fallback_offline(monkeypatch, tmp_path):
    """这条断言在证明：联网失败时经典区走**锚点清单兜底**而不是空手 —— 条目带
    `anchor=True`、分数固定 1.0、`evidence.source == "anchor_list"`，被引数来自清单的
    `cites_hint`（**禁止补 0**），无下载渠道与回收窗口内已推过的条目分别计数。"""
    from labs_recommend import classics

    s, conn = make_settings(tmp_path)
    _seed_direction(conn)
    conn.execute("insert into recommend_seen(arxiv_id,first_day,last_day,times)"
                 " values(?,?,?,1)", ("2501.33333", "2026-11-15", "2026-11-15"))
    conn.commit()

    cache_dir = pathlib.Path(s.data_dir) / "recommend" / "classics"
    cache_dir.mkdir(parents=True, exist_ok=True)
    (cache_dir / "anchors.json").write_text(json.dumps({"topics": {"optics.cpo": [
        {"title": "Co-Packaged Optics: A Review", "year": 2020, "arxiv_id": "2001.00001",
         "cites_hint": 3200, "why": "CPO 奠基综述"},
        {"title": "Optical I/O for AI Systems", "year": 2021, "arxiv_id": "2101.00002",
         "cites_hint": 800, "why": "光 I/O"},
        {"title": "Workshop Paper Without Channel", "year": 2019, "cites_hint": 120},
        {"title": "Already Seen Classic", "year": 2018, "arxiv_id": "2501.33333",
         "cites_hint": 5000},
    ]}}, ensure_ascii=False), encoding="utf-8")

    monkeypatch.setattr(classics, "_read_cache",
                        lambda settings, topic, allow_stale=False: None)
    monkeypatch.setattr(classics, "search_openalex", _raise_offline)
    monkeypatch.setattr(classics, "topic_ids", _raise_offline)
    monkeypatch.setattr(time, "sleep", lambda *_: None)        # 免掉退避等待，保证 <30s

    out = classics.pick(s, conn, limit=3, today=DAY)
    assert [x["title"] for x in out["items"]] == [
        "Co-Packaged Optics: A Review", "Optical I/O for AI Systems"]
    assert all(x["anchor"] is True and x["score"] == 1.0 for x in out["items"])
    assert out["items"][0]["evidence"]["source"] == "anchor_list"
    assert out["items"][0]["evidence"]["cited_by_count"] == 3200
    assert out["items"][0]["evidence"]["min_citations"] is None   # 未知门槛就写 None，不填 0
    assert out["degraded"].startswith("RuntimeError")
    assert out["degraded_topics"] == [{"topic": "optics.cpo", "reason": "RuntimeError",
                                      "detail": "offline"}]
    assert out["skipped_nochannel"] == 1        # 无下载渠道
    assert out["skipped_seen"] == 1             # 回收窗口内已推过


def test_classic_disabled_returns_empty(tmp_path):
    """这条断言在证明：设置里关掉经典后，`pick()` 直接返回 disabled、零条结果，不做任何检索。"""
    from labs_recommend import classics

    s, conn = make_settings(tmp_path)
    _seed_direction(conn)
    s.raw["recommend"] = dict(s.raw.get("recommend") or {}, classics_enabled=False)
    out = classics.pick(s, conn, limit=2, today=DAY)
    assert out["items"] == [] and out["degraded"] == "disabled"
    assert out["diag"] == {"enabled": False}


# ---------------------------------------------------------------------------
# 6. 落盘与历史（同一份 payload 双写：文件 + recommend_runs 表）
# ---------------------------------------------------------------------------


def test_run_persisted_and_removable(monkeypatch, tmp_path):
    """这条断言在证明：一期推荐的落盘/回看/删除是幂等闭环 —— 文件与表内容同源，
    历史列表给出条目数，删除后两处都消失。"""
    s, conn, rank, fetch = _prepare_daily(monkeypatch, tmp_path)
    payload = rank.run_daily(s, limit=2, day=DAY)

    hist = rank.history(s)
    assert hist[0]["day"] == DAY and hist[0]["items_n"] == 2
    assert hist[0]["keywords"] == KEYWORDS

    same = rank.get_run(s, DAY)
    assert [x["arxiv_id"] for x in same["items"]] == [x["arxiv_id"] for x in payload["items"]]
    assert same["from_history"] is True

    gone = rank.delete_run(s, DAY)
    assert gone["deleted"] is True and gone["rows"] == 1 and gone["file"] is True
    assert rank.history(s) == []
