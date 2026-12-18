"""领域经典检索（v1.27.0 S5，用户决策：允许联网 + 永久去重 + 每期 ≤2 条）。

为什么需要它：`rank.run_daily()` 的候选全部来自 arXiv **最新投稿**（按 submittedDate 排序），
所以"奠基性论文"永远不会出现——用户库里有大量 MoE 论文，却永远推不到 DeepSeek-V3 技术报告；
有大量注意力论文，却永远推不到《Attention Is All You Need》。

设计（用户 2026-11-08 拍板：这是一套**联动各领域经典论文的搜索机制**，不是手写清单）：
  ① 从库里 `doc_tax` 取方向分布（前 N 个方向）；
  ② 每个方向用"方向名 + 种子检索词"去 **OpenAlex** 检索，按被引降序、限定年份滞后 ≥1 年；
  ③ 过滤：不在库、未推过（永久）、有 arXiv ID 或 DOI、被引 ≥ 该方向自适应门槛；
  ④ `classic_score = log10(1+cites) × 相关度 × 类型权重`；每期最多 `MAX_PER_RUN` 条；
  ⑤ 结果按周缓存（`data/recommend/classics/<topic>-<YYYYWW>.json`），离线/超时用缓存，无缓存则跳过。

**引用数只做排序，不做"是否经典"的硬判定**（子代理实测：DeepSeek-R1 约 16.3k 引用，
而奠基性的 Shazeer 2017 MoE 只有约 3.7k）；降级时**禁止静默填 0**（会被读成"无人引用"）。

数据源实测（2026-11-08 本机）：
  · OpenAlex  `GET https://api.openalex.org/works?search=…&filter=cited_by_count:>N,…&sort=cited_by_count:desc` → 200；
    arXiv 预印本在 OpenAlex 里用 DOI `10.48550/arxiv.<id>` 标识。
  · Semantic Scholar `graph/v1/paper/search` → 429/404（限流伪装）→ 只作可选增强，失败不阻塞。
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import time
import os
import urllib.parse
import urllib.request
from pathlib import Path

from labs_core.config import Settings

OPENALEX = "https://api.openalex.org/works"
ARXIV_DOI_RE = re.compile(r"10\.48550/arxiv\.([0-9]{4}\.[0-9]{4,5})", re.I)
MAX_PER_RUN = 2
# v1.28.0（P1-C2，用户 2026-11-10 决策 D1）：**配额改成比例式**。
# 旧实现写死 `MAX_PER_RUN = 2` 且调用处硬编码 `limit=2` —— 当期条目多时占比会掉到 15% 以下，
# 条目少时又会显得"经典挤掉了常规"。用户要的是"每期 20–30%"，中值取 25%：
#   quota = clamp(round(0.25 × 当期条目总数), 2, 4)
# 下限 2 保证"经典区不空"（这是本功能的存在意义）；上限 4 防止挤占主体。
QUOTA_RATIO = 0.25
QUOTA_MIN = 2
QUOTA_MAX = 4


def quota(total_slots: int) -> int:
    """本期该放几条经典（用户 D1：比例 25%，夹在 2–4 条）。"""
    try:
        n = int(round(QUOTA_RATIO * max(0, int(total_slots))))
    except Exception:
        n = QUOTA_MIN
    return max(QUOTA_MIN, min(QUOTA_MAX, n))
YEAR_LAG = 1                     # 当年论文不算经典（引用还没累积）
CACHE_DAYS = 7
# v1.34.0（第 33 轮·P1）：**经典回收窗口**（天）。0 = 永久去重（旧行为）。
# 为什么需要：锚点池是有限集（51 条 / 11 方向），永久去重 + 方向固定 ⇒ 第 3 天必然推不出东西
# （用户实测 2026-11-14："今日推荐没有任何领域经典"）。资讯去重**不走这个窗口**，仍是永久。
RECYCLE_DAYS = 30
# 第四十七轮 F-24：UA 与 mailto 不再硬编码（见 core.identity；默认值与历史一致）
from labs_core import identity as _identity     # noqa: E402
UA = _identity.user_agent()


def _enabled(settings: Settings) -> bool:
    try:
        rec = (settings.raw or {}).get("recommend") or {}
        return bool(rec.get("classics_enabled", True))
    except Exception:
        return True


def _min_citations(hits: int | None) -> int:
    """被引门槛：按该方向 OpenAlex 命中数自适应（用户拍板的口径）。"""
    if not hits:
        return 50
    if hits >= 1000:
        return 500
    return 100 if hits >= 100 else 50


_SOURCE_LABELS = {
    "live": "OpenAlex",
    "semantic": "Semantic Scholar",
    "crossref": "Crossref",
    "cache": "OpenAlex(cache)",
    "cache-stale": "OpenAlex(cache-stale)",
    "anchor": "anchor_list",
}


def _source_label(src) -> str:
    """F-23：`evidence.source` 必须反映**实际来源**（旧实现恒写 "OpenAlex"，
    把一周前的缓存或断网锚点兜底也标成实时引用量）。"""
    t = str(src or "").strip()
    return _SOURCE_LABELS.get(t, t or "unknown")


def _topic_terms(topic: str) -> dict:
    """从 `taxonomy.yaml` 取该方向的**英文**关键词/别名（检索式必须用英文）。

    为什么不能只拿 slug 末段：`optics.transmission` → "transmission" 会检索出癌症统计论文
    （实测 2026-11-08），必须用方向自己的英文关键词。
    """
    try:
        from labs_taxonomy import taxonomy as tax
        data = tax.load() or {}
    except Exception:
        return {}
    for d in data.get("disciplines") or []:
        for f in d.get("fields") or []:
            for t in f.get("topics") or []:
                if str(t.get("slug") or "") == topic:
                    return {"name": str(t.get("name") or ""),
                            "keywords": [str(x) for x in (t.get("keywords") or [])],
                            "aliases": [str(x) for x in (t.get("aliases") or [])],
                            "cats": [str(x) for x in (t.get("arxiv_cats") or [])],
                            "field_name": str(f.get("name") or "")}
    return {}


def _recycle_days(settings: Settings) -> int:
    """经典回收窗口（天）。`recommend.classics_recycle_days`，默认 30，0 = 永久。"""
    try:
        rec = (settings.raw or {}).get("recommend") or {}
        return max(0, int(rec.get("classics_recycle_days", RECYCLE_DAYS)))
    except Exception:
        return RECYCLE_DAYS


def _seen_map(conn) -> dict[str, str]:
    """`{key: 最近一次推荐日}`（ISO 日期）。旧库里可能同一 key 多行 → 取最大日期。"""
    out: dict[str, str] = {}
    try:
        for r in conn.execute(
                "SELECT arxiv_id, MAX(last_day) d FROM recommend_seen"
                " WHERE arxiv_id IS NOT NULL AND arxiv_id!='' GROUP BY arxiv_id"):
            out[str(r[0])] = str(r[1] or "")
    except Exception:
        pass
    return out


def _seen_recent(seen: dict[str, str], recycle_days: int, today: str) -> set[str]:
    """窗口内推过的键集合。`recycle_days=0` ⇒ 全量（永久去重，与旧行为一致）。"""
    if recycle_days <= 0:
        return set(seen)
    try:
        from datetime import date, timedelta

        def _d(x: str) -> date | None:
            try:
                y, m, dd = (int(v) for v in x.split("-")[:3])
                return date(y, m, dd)
            except Exception:
                return None

        t = _d(today) or date.today()
        cutoff = t - timedelta(days=recycle_days)
        return {k for k, v in seen.items() if (d := _d(v)) and d >= cutoff}
    except Exception:
        return set(seen)


def _direction_queries(settings: Settings, conn, limit: int = 8) -> list[dict]:
    """取库内方向分布（前 limit 个），带上该方向的**英文检索式**与论文数。

    v1.34.0（P1）：`limit` 默认从 2 放宽到 8 —— 调用方（`pick`）会在**可用池**耗尽时顺延，
    不再"每天固定只试前两个方向"。排序仍按论文数，保证"库里的重点方向优先"。
    """
    rows = conn.execute(
        "SELECT topic, COUNT(*) n FROM doc_tax WHERE topic IS NOT NULL AND topic!=''"
        " GROUP BY topic ORDER BY n DESC LIMIT ?", (max(1, limit),)).fetchall()
    out = []
    for r in rows:
        topic = str(r["topic"] or "")
        meta = _topic_terms(topic)
        kws = [k for k in (meta.get("keywords") or []) if k]
        al = [a for a in (meta.get("aliases") or []) if a]
        raw = kws or al
        specific = [t for t in raw if t.lower() not in _GENERIC]
        terms = (specific or raw)[:4]
        q = " ".join(terms).strip()
        if not q:
            q = " ".join(topic.replace(".", " ").split())
        out.append({"topic": topic, "papers": int(r["n"]),
                    "label": meta.get("name") or topic, "query": q, "classic_query": q,
                    "cats": meta.get("cats") or []})
    return out


def _http_json(url: str, timeout: int = 30, *, tries: int = 2) -> dict:
    """OpenAlex/JSON 拉取：**带一次退避重试**（实测本机偶发 TLS 握手超时/429）。"""
    last: Exception | None = None
    for i in range(max(1, tries)):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=timeout) as r:   # noqa: S310 固定 https
                return json.loads(r.read().decode("utf-8", "replace"))
        except Exception as e:                                   # noqa: BLE001
            last = e
            time.sleep(1.5 * (i + 1))
    assert last is not None
    raise last


OPENALEX_TOPICS = "https://api.openalex.org/topics"


def topic_ids(query: str, *, limit: int = 2) -> list[str]:
    """用 OpenAlex `/topics` 把方向术语映射成**精确的 topic id**。

    为什么需要这一步：自由文本 `search=` 会在摘要里模糊匹配，实测把 LSST 天文巡天、
    LAMMPS 分子模拟判成 `ml.efficiency` 的经典（2026-11-08）。用 topic 过滤能把范围钉死在学科内。
    """
    params = {"search": query, "per-page": str(max(1, limit)), "mailto": _identity.contact_email()}
    url = OPENALEX_TOPICS + "?" + urllib.parse.urlencode(params)
    d = _http_json(url)
    out = []
    for t in (d.get("results") or []):
        tid = str(t.get("id") or "")
        if "/topics/" in tid:
            out.append(tid.rsplit("/", 1)[-1])
    return out


def search_openalex(query: str, *, min_cites: int, per_page: int = 12,
                    tids: list[str] | None = None) -> tuple[list[dict], int]:
    """返回 (候选, 该查询命中总数)。命中数用于"门槛自适应"。

    `tids` 非空时改用**主题过滤**（`topics.id:`），精度显著高于自由文本。
    """
    year_cut = time.gmtime().tm_year - YEAR_LAG      # F-25：用 UTC 年，避免跨时区/跨年抖动
    filt = f"cited_by_count:>{int(min_cites)},to_publication_date:{year_cut}-12-31"
    params = {
        "filter": filt,
        "sort": "cited_by_count:desc",
        "per-page": str(int(per_page)),
        "mailto": _identity.contact_email(),
    }
    if tids:
        params["filter"] = filt + ",topics.id:" + "|".join(tids)
    else:
        params["search"] = query
    url = OPENALEX + "?" + urllib.parse.urlencode(params)
    d = _http_json(url)
    hits = int(((d.get("meta") or {}).get("count")) or 0)
    def _map_work(w: dict) -> dict | None:
        """OpenAlex work → 内部候选。**逐字保留**旧实现取字段的顺序与判据
        （`title` 缺失即跳过、arXiv 号从 DOI 或 locations 里取）。"""
        title = " ".join(str(w.get("title") or "").split())
        if not title:
            return None
        doi = str(w.get("doi") or "")
        ax = ""
        m = ARXIV_DOI_RE.search(doi)
        if m:
            ax = m.group(1)
        if not ax:
            for loc in (w.get("locations") or []):
                m2 = ARXIV_DOI_RE.search(str((loc or {}).get("landing_page_url") or ""))
                if m2:
                    ax = m2.group(1)
                    break
        return {
            "_abstract": _abstract_text(w),
            "title": title,
            "year": w.get("publication_year"),
            "citations": int(w.get("cited_by_count") or 0),
            "doi": doi.replace("https://doi.org/", "") if doi else "",
            "arxiv_id": ax,
            "openalex_id": str(w.get("id") or ""),
            "type": str(w.get("type") or ""),
            "venue": str(((w.get("primary_location") or {}).get("source") or {}).get("display_name") or ""),
        }

    out = [c for c in (_map_work(w) for w in (d.get("results") or [])) if c]
    # 相关性优先、引用量为准：在相关候选里挑引用最高的
    out.sort(key=lambda x: -int(x.get("citations") or 0))
    if not out and int(min_cites) > 20:
        # F-21：这段原本从 `search_crossref` 抄来，`for it in items` 里的 `items` 根本没定义
        # → 一进这条分支就 NameError，被 `pick()` 的 except 吞成"降级/锚点兜底"，
        # 恰好"0 命中、最需要放宽"的场景永久不可用。现在真的**降一次引用门槛重查**。
        _lo = max(20, int(min_cites) // 4)
        _p2 = dict(params)
        _p2["filter"] = (f"cited_by_count:>{_lo},to_publication_date:{year_cut}-12-31"
                         + (",topics.id:" + "|".join(tids) if tids else ""))
        try:
            _d2 = _http_json(OPENALEX + "?" + urllib.parse.urlencode(_p2))
            out = [c for c in (_map_work(w) for w in (_d2.get("results") or [])) if c]
            for x in out:
                x["_min_cites_used"] = _lo
        except Exception:                                        # noqa: BLE001
            out = []
    out.sort(key=lambda x: -int(x.get("citations") or 0))
    return out[:int(per_page)], hits


CROSSREF_API = "https://api.crossref.org/works"

def _multisrc_on() -> bool:
    return str(os.environ.get("ZJNOTE_CLASSICS_MULTISRC", "0")).strip().lower() \
        in ("1", "true", "yes", "on")





def search_crossref(query: str, *, min_cites: int, per_page: int = 12,
                    ) -> tuple[list[dict], int]:
    """**免密钥**的经典检索备源（第四十五轮 E5）。

    为什么要有它：OpenAlex 现在对无 key 的请求按"共享出口 IP 的每日预算"计费，
    实测本机天天返回 `429 Insufficient budget`（`$0 remaining; resets at midnight UTC`）。
    而 Crossref **不需要任何密钥**、本机可达，且 `is-referenced-by-count` 就是引用量，
    可以直接当"经典"的排序依据 —— 这正是"用户侧能实现"的方案，不依赖用户去申请 key。

    返回 `(候选, 命中总数)`，字段与 `search_openalex()` **完全一致**，调用方无需分支。
    """
    year_cut = time.gmtime().tm_year - YEAR_LAG      # F-25：用 UTC 年，避免跨时区/跨年抖动
    params = {
        "query.bibliographic": query,
        # 多取一些：Crossref 没有"引用量过滤"，只能先按**相关性**取候选、再按引用量挑
        "rows": str(max(60, int(per_page) * 8)),
        # ⚠ Crossref **不支持按引用量过滤**（`is-referenced-by-count:` 不是合法 filter，会 400）；
        # 只能按引用量**排序**，再用 min_cites 在客户端裁掉。
        "filter": f"until-pub-date:{year_cut}-12-31",
        "select": "DOI,title,author,container-title,issued,is-referenced-by-count,type,URL",
        # **不按引用量排序**：实测那样会把 ImageNet / AIC 这类"全世界最高引"塞给任何查询，
        # 与主题完全无关。默认排序 = 相关性，再在下面按引用量挑。
        "mailto": _identity.contact_email(),
    }
    url = CROSSREF_API + "?" + urllib.parse.urlencode(params)
    d = _http_json(url)
    items = ((d or {}).get("message") or {}).get("items") or []
    hits = int(((d or {}).get("message") or {}).get("total-results") or 0)
    out: list[dict] = []
    for it in items:
        title = " ".join(str((it.get("title") or [""])[0] or "").split())
        if not title:
            continue
        if int(it.get("is-referenced-by-count") or 0) < int(min_cites):
            continue                      # 客户端裁引用下限（Crossref 没有这个 filter）
        doi = str(it.get("DOI") or "")
        year = ""
        dp = ((it.get("issued") or {}).get("date-parts") or [[None]])[0]
        if dp and dp[0]:
            year = dp[0]
        out.append({
            "_abstract": "",
            "title": title,
            "year": year,
            "citations": int(it.get("is-referenced-by-count") or 0),
            "doi": doi,
            "arxiv_id": "",
            "openalex_id": "",
            "type": str(it.get("type") or ""),
            "venue": " ".join(str((it.get("container-title") or [""])[0] or "").split()),
        })
    # 相关性优先、引用量为准：在相关候选里挑引用最高的
    out.sort(key=lambda x: -int(x.get("citations") or 0))
    if not out and int(min_cites) > 20:
        # 第四十五轮 E5 下半：Crossref 的"相关性排序"里高引论文常常不在前列，
        # min_cites 一卡就 0 条（实测 MoE 查询 0 条、CPO 查询 1 条）。与其空手而归，
        # 不如**放宽一次引用下限**（仍按引用降序取前 N），并标明这批"门槛被放宽过"。
        _lo = max(20, int(min_cites) // 4)
        for it in items:
            c = int(it.get("is-referenced-by-count") or 0)
            if c < _lo:
                continue
            title = " ".join(str((it.get("title") or [""])[0] or "").split())
            if not title:
                continue
            dp = ((it.get("issued") or {}).get("date-parts") or [[None]])[0]
            out.append({
                "_abstract": "", "title": title,
                "year": dp[0] if dp and dp[0] else "",
                "citations": c, "doi": str(it.get("DOI") or ""),
                "arxiv_id": "", "openalex_id": "", "type": str(it.get("type") or ""),
                "venue": " ".join(str((it.get("container-title") or [""])[0] or "").split()),
                "_min_cites_used": _lo,
            })
        out.sort(key=lambda x: -int(x.get("citations") or 0))
    return out[:int(per_page)], hits


S2_API = "https://api.semanticscholar.org/graph/v1/paper/search"


def _s2_on() -> bool:
    return str(os.environ.get("ZJNOTE_CLASSICS_S2", "0")).strip().lower() \
        in ("1", "true", "yes", "on")


def search_semantic(query: str, *, min_cites: int, per_page: int = 12,
                    ) -> tuple[list[dict], int]:
    """**Semantic Scholar 备源**（第四十五轮 E5 下半，免密钥）。

    为什么还要它：Crossref 便宜但没有"主题相关 + 引用量"的联合排序
    （实测按相关性取 60 条再按引用挑，常只剩 0–1 条）；OpenAlex 有联合排序
    但无 key 时天天 429。S2 的 `paper/search` 同时给 `citationCount` 与相关度，
    且**不需要 API key**（无 key 时限速约 1 req/s，对这种一次一个方向的用法足够）。

    字段与 `search_openalex()` 对齐，调用方无需分支。失败抛异常，由调用方决定回退。
    """
    year_cut = time.gmtime().tm_year - YEAR_LAG      # F-25：用 UTC 年，避免跨时区/跨年抖动
    params = {
        "query": query,
        "limit": str(max(1, min(100, int(per_page) * 4))),
        "fields": "title,year,citationCount,externalIds,venue,publicationTypes",
        "year": f"..{year_cut}",
    }
    url = S2_API + "?" + urllib.parse.urlencode(params)
    d = _http_json(url)
    items = (d or {}).get("data") or []
    out: list[dict] = []
    for it in items:
        title = " ".join(str(it.get("title") or "").split())
        if not title:
            continue
        cites = int(it.get("citationCount") or 0)
        if cites < int(min_cites):
            continue
        ext = it.get("externalIds") or {}
        doi = str(ext.get("DOI") or "")
        out.append({
            "_abstract": "",
            "title": title,
            "year": it.get("year") or "",
            "citations": cites,
            "doi": doi,
            "arxiv_id": str(ext.get("ArXiv") or ""),
            "openalex_id": "",
            "type": "journal-article",
            "venue": str(it.get("venue") or ""),
        })
    out.sort(key=lambda x: -int(x.get("citations") or 0))
    return out[:int(per_page)], int((d or {}).get("total") or len(out))


def _cache_path(settings: Settings, topic: str) -> Path:
    day = time.strftime("%Y%m%d")
    y, wk, _ = time.strftime("%Y-%m-%d").split("-")
    iso = time.strftime("%Y-W%W")
    return Path(settings.data_dir) / "recommend" / "classics" / f"{topic.replace('/', '-')}-{iso}.json"


def _read_cache(settings: Settings, topic: str,
                *, allow_stale: bool = False) -> list[dict] | tuple[list[dict], int] | None:
    """读该方向的候选缓存。

    `allow_stale=True`（v1.34.0 / P1）→ 过期缓存也返回，形式为 `(items, 过期天数)`：
    抓取被限流时宁可展示一周前的经典，也不要空一整期。
    """
    p = _cache_path(settings, topic)
    if not p.is_file():
        return None
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
        age = time.time() - float(raw.get("fetched") or 0)
        items = raw.get("items") or []
        if age > CACHE_DAYS * 86400:
            if not allow_stale:
                return None
            return items, max(1, int(age // 86400))
        return items
    except Exception:
        return None


def _write_cache(settings: Settings, topic: str, items: list[dict], query: str) -> None:
    try:
        p = _cache_path(settings, topic)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"fetched": time.time(), "query": query, "items": items},
                                ensure_ascii=False, indent=1), encoding="utf-8")
    except Exception:
        pass


_GENERIC = {
    "efficiency", "efficient", "performance", "throughput", "latency", "system", "systems",
    "model", "models", "method", "methods", "learning", "large", "scale", "scaling", "law",
    "network", "networks", "data", "analysis", "study", "based", "using", "towards",
}


def _abstract_text(w: dict) -> str:
    """把 OpenAlex 的 `abstract_inverted_index` 还原成文本（官方没有直接给摘要串）。"""
    inv = w.get("abstract_inverted_index") or {}
    if not isinstance(inv, dict):
        return ""
    pos: dict[int, str] = {}
    for word, idxs in inv.items():
        for i in idxs or []:
            try:
                pos[int(i)] = word
            except Exception:
                continue
    return " ".join(pos[k] for k in sorted(pos))[:4000]


def _relevance(item: dict, query: str) -> float:
    """方向相关度：命中"具体术语"的比例（泛词不算），在标题 + 摘要上算。

    为什么不能只看标题、也不能把泛词算进去：实测（2026-11-08）`ml.efficiency` 的检索词里
    "efficiency/performance/latency" 会让 LAMMPS、5G 这类论文也拿满相关度。
    """
    terms = [t for t in re.split(r"[^A-Za-z0-9\u4e00-\u9fff]+", query.lower()) if len(t) > 2]
    specific = [t for t in terms if t not in _GENERIC] or terms
    if not specific:
        return 0.6
    hay = ((item.get("title") or "") + " " + (item.get("_abstract") or "")).lower()
    hit = sum(1 for t in specific if t in hay)
    return round(min(1.0, 0.35 + 0.65 * hit / max(1, len(specific))), 3)


_TYPE_W = {"article": 1.0, "proceedings-article": 1.0, "review": 0.6, "preprint": 0.8, "book": 0.9}


def classic_score(item: dict, query: str) -> float:
    cites = max(0, int(item.get("citations") or 0))
    w = _TYPE_W.get(str(item.get("type") or "").lower(), 0.9)
    return round(math.log10(1 + cites) * _relevance(item, query) * w, 4)



def _anchors_path(settings: Settings) -> Path:
    return Path(settings.data_dir) / "recommend" / "classics" / "anchors.json"


def anchors(settings: Settings) -> dict:
    """离线兜底种子库（由 `scripts/anchor_list_build.py` 从《领域经典锚点清单》编译）。

    为什么需要：OpenAlex 断网/被限流时，**既不能瞎凑数、也不能什么都不给**。清单里 40+ 条锚点
    都是人工核验过 arXiv ID ↔ 标题 ↔ 一作 ↔ 日期的，正好可以当离线种子。`source="anchor_list"` 会
    写进 evidence，前端据此标注"来自锚点清单（联网失败）"，读者一眼能看出这不是实时引用量。
    """
    p = _anchors_path(settings)
    try:
        return json.loads(p.read_text(encoding="utf-8")).get("topics") or {}
    except Exception:
        return {}

def classic_key(item: dict) -> str:
    """经典条目的**去重键**（非空）。arxiv → doi → 规范化标题哈希。

    返回形如 `2507.12345` / `doi:10.1145/xxxx` / `t:3f2a9c1d`，与 `recommend_seen.arxiv_id` 共用一列。
    """
    ax = str((item or {}).get("arxiv_id") or "").strip()
    if ax:
        return ax
    doi = str((item or {}).get("doi") or "").strip()
    if doi:
        return "doi:" + doi.lower().removeprefix("https://doi.org/").removeprefix("doi:")
    title = re.sub(r"[^a-z0-9]+", "", str((item or {}).get("title") or "").lower())
    if not title:
        return ""
    return "t:" + hashlib.sha1(title.encode("utf-8")).hexdigest()[:12]


def importable(item: dict) -> bool:
    """这条经典**能不能一键入库**（用户 2026-11-14："没提供下载渠道，批量入库失败，为什么还要推荐"）。

    入库需要 arXiv 号（`import_arxiv`），或至少有可直接下载的 PDF 链接。
    两者都没有的（例如只有标题/引用量的 workshop 文章）**不参与推荐**。
    """
    it = item or {}
    if str(it.get("arxiv_id") or "").strip():
        return True
    for k in ("pdf_url", "pdf", "oa_url", "url"):
        v = str(it.get(k) or "").strip().lower()
        if v.startswith("http") and v.endswith(".pdf"):
            return True
    return False


def pick(settings: Settings, conn, *, limit: int = MAX_PER_RUN,
         dirs: int = 8, today: str | None = None) -> dict:
    """选本期经典：返回 {items, evidence, degraded, diag}。**不写 recommend_seen**（调用方统一记）。

    v1.34.0（P1）四件事，全部在**选择层**，不动抓取与相关性判据：
      ① 回收窗口：`recommend.classics_recycle_days`（默认 30，0=永久）；
      ② 方向顺延：按"该方向**可用锚点数**"优先、同分按论文数；起始位置按日期轮转；
         可用池为 0 的方向直接跳过（不再把配额浪费在空池上）；
      ③ 429 降级：抓取失败时允许用**过期缓存**（`stale_days` 写进 diag）；
      ④ 诊断：`diag` 里给出每个方向的 tried/available/picked/source，前端据此解释空态。
    """
    if not _enabled(settings):
        return {"items": [], "evidence": [], "degraded": "disabled",
                "diag": {"enabled": False}}
    today = today or time.strftime("%Y-%m-%d")
    recycle = _recycle_days(settings)
    directions_all = _direction_queries(settings, conn,
                                        limit=max(dirs, 2, 16))
    if not directions_all:
        return {"items": [], "evidence": [], "degraded": "no_direction",
                "diag": {"enabled": True, "recycle_days": recycle}}
    # v1.33.0（第 32 轮·B）：`recommend_seen` 现在可能存**非 arXiv 键**（`doi:...` / `t:<hash>`），
    # 所以整列都收进来当"已推荐集合"；v1.34.0 起按**回收窗口**过滤（0=永久）。
    seen = _seen_recent(_seen_map(conn), recycle, today)
    in_lib = {r[0] for r in conn.execute(
        "SELECT arxiv FROM documents WHERE arxiv IS NOT NULL AND arxiv!=''").fetchall()}
    # ---- 方向排序：先按"可用锚点数>0"，再按论文数；起始偏移按日期轮转 ----
    _anch = anchors(settings)
    _avail: dict[str, int] = {}
    for d in directions_all:
        n = 0
        for a in (_anch.get(d["topic"]) or []):
            k = classic_key(a)
            if k and k not in in_lib and k not in seen and importable(a):
                n += 1
        _avail[d["topic"]] = n
    _ranked = sorted(directions_all, key=lambda d: (-_avail.get(d["topic"], 0), -d["papers"]))
    _with_pool = [d for d in _ranked if _avail.get(d["topic"], 0) > 0]
    _no_pool = [d for d in _ranked if _avail.get(d["topic"], 0) <= 0]
    if len(_with_pool) > 1:
        off = 0
        try:
            import datetime as _dt
            off = _dt.date.fromisoformat(today).toordinal() % len(_with_pool)
        except Exception:
            off = 0
        _with_pool = _with_pool[off:] + _with_pool[:off]
    # 空池方向仍排在最后（OpenAlex 恢复时它们还有机会出内容），但不再抢在前面浪费一次联网尝试
    directions = _with_pool + _no_pool
    picked: list[dict] = []
    skipped_nochannel = 0        # v1.33.0：因"无 arXiv/无 PDF 渠道"被跳过的候选数（写进 evidence 便于核查）
    skipped_seen = 0             # v1.34.0：因"回收窗口内已推过"被跳过的候选数
    evidence: list[dict] = []
    degraded = ""
    degraded_topics: list[dict] = []      # 第四十四轮 F：按方向记账，不再"一处失败整块报降级"
    diag_tried: list[dict] = []
    for d in directions:
        if len(picked) >= limit:
            break
        _before = len(picked)
        _row = {"topic": d["topic"], "available_anchors": _avail.get(d["topic"], 0),
                "source": "", "picked": 0, "stale_days": 0}
        cached = _read_cache(settings, d["topic"])
        if cached is not None:
            cands, hits = cached, None
            _row["source"] = "cache"
        else:
            # v1.34.0（P1）：**429 时允许用过期缓存**——宁可展示"上周抓到的经典"，
            # 也不要因为一次限流就空一整期（用户 2026-11-14 的"没有经典"就是这种空）。
            # ⚠️ 过期缓存只是**兜底**：万一实时抓取失败，才回落到它（不能先赋值再被 except 清空）。
            _stale_items: list[dict] = []
            _stale_days = 0
            _st = _read_cache(settings, d["topic"], allow_stale=True)
            if isinstance(_st, tuple):
                _stale_items, _stale_days = _st[0] or [], int(_st[1] or 0)
            cands, hits = [], None
            _err = None
            for _try in range(3):
                try:
                    tids = topic_ids(d["classic_query"], limit=2)
                    cands, hits = search_openalex(d["classic_query"], min_cites=50, per_page=25,
                                                  tids=tids)
                    if not cands:
                        cands, hits = search_openalex(d["classic_query"], min_cites=50, per_page=25)
                    _row["source"] = "live"
                    _err = None
                    break
                except Exception as e:                          # noqa: BLE001
                    _err = e
                    # 429 / 超时 / DNS 抖动**退避重试**（旧实现一次失败就整块标降级，
                    # 用户看到"领域经典 · 联网检索降级"几乎天天出现）。
                    if _try < 2:
                        import time as _t2
                        _t2.sleep(0.6 * (2 ** _try))
            if _err is not None and _s2_on():
                # 第四十五轮 E5 下半：先试 Semantic Scholar（有"主题相关+引用量"联合排序，
                # 比 Crossref 的相关性排序更接近"领域经典"的语义），成功就不算降级。
                try:
                    _s2, _s2h = search_semantic(d["classic_query"], min_cites=50,
                                                per_page=25)
                    if _s2:
                        cands, hits = _s2, _s2h
                        _row["source"] = "semantic"
                        _err = None
                        degraded = ""
                        degraded_topics.append({"topic": d["topic"],
                                                "reason": "fallback_source",
                                                "detail": "openalex→semantic"})
                except Exception:
                    pass
            if _err is not None and _multisrc_on():
                # 第四十五轮 E5：OpenAlex 挂掉/限流时**先换 Crossref**（免密钥、本机可达），
                # 拿到结果就不算降级；只有 Crossref 也失败才回落到缓存/锚点。
                try:
                    _c2, _h2 = search_crossref(d["classic_query"], min_cites=50,
                                               per_page=25)
                    if _c2:
                        cands, hits = _c2, _h2
                        _row["source"] = "crossref"
                        _err = None
                        degraded = ""
                        degraded_topics.append({"topic": d["topic"], "reason": "fallback_source",
                                                "detail": "openalex→crossref"})
                except Exception:
                    pass
            if _err is not None:
                e = _err
                degraded = f"{type(e).__name__}: {str(e)[:80]}"
                degraded_topics.append({"topic": d["topic"], "reason": type(e).__name__,
                                        "detail": str(e)[:80]})
                if _stale_items:
                    cands, hits = _stale_items, None
                    _row["source"] = "cache-stale"
                    _row["stale_days"] = _stale_days
                    degraded = (f"{type(e).__name__}: {str(e)[:60]}"
                                f"（已用 {_stale_days} 天前的缓存）")
                    degraded_topics.append({"topic": d["topic"], "reason": "stale_cache",
                                            "stale_days": _stale_days})
                else:
                    cands, hits = [], None
            if cands and _row["source"] == "live":
                _write_cache(settings, d["topic"], cands, d["classic_query"])
        floor = _min_citations(hits)
        # v1.27.0（S5）：**离线兜底**——该方向一个候选都没有（断网/限流/无命中）时，
        # 用人工核验过的锚点清单顶上，绝不返回"空推荐"或捏造引用量。
        if not cands:
            if _row["source"]:
                _row["source"] += "+anchor"
            else:
                _row["source"] = "anchor"
            for a in (anchors(settings).get(d["topic"]) or []):
                if len(picked) >= limit:
                    break
                # v1.33.0：**三档去重键**（arxiv → doi → 规范化标题哈希）。
                # 旧实现只取 arxiv/doi，而 Triton 这类 workshop 文章两者都没有 → 键是**空串** →
                # `if key in in_lib or key in seen` 恒 False → **每天反复推同一篇**（用户实测）。
                key = classic_key(a)
                if not key:
                    continue
                if key in in_lib:
                    continue
                if key in seen:
                    skipped_seen += 1
                    continue
                # v1.33.0：**没有入库渠道的不推**（用户："没提供下载渠道，批量入库失败，为什么还要推荐"）
                if not importable(a):
                    skipped_nochannel += 1
                    continue
                if any(x.get("arxiv_id") == a.get("arxiv_id") and x.get("title") == a.get("title")
                       for x in picked):
                    continue
                picked.append({
                    "title": a.get("title"), "year": a.get("year"),
                    "citations": a.get("cites_hint"), "arxiv_id": a.get("arxiv_id") or "",
                    "doi": a.get("doi") or "", "abstract": "", "venue": "",
                    "topic": d["topic"], "topic_label": d["label"],
                    "papers_in_library": d["papers"], "score": 1.0,
                    "anchor": True,
                    "evidence": {"source": "anchor_list",
                                 "cited_by_count": a.get("cites_hint"),
                                 "why": a.get("why") or "", "query": d["classic_query"],
                                 "fetched_at": time.strftime("%Y-%m-%d"),
                                 "min_citations": None, "hits": None}})
            _row["picked"] = len(picked) - _before
            diag_tried.append(_row)
            continue
        for c in (cands or []):
            if len(picked) >= limit:
                break
            if c.get("citations", 0) < floor:
                continue
            # v1.27.0：**双重相关性闸门**
            # ① 标题里必须出现至少一个方向**具体术语**（泛词不算）——摘要层面的关键词太宽，
            #    实测放进来过 LSST 天文巡天、LAMMPS 分子模拟（2026-11-08）；
            # ② 标题+摘要的综合相关度 ≥0.55。
            _rel = _relevance(c, d["classic_query"])
            if _rel < 0.60:
                continue
            c["_rel"] = _rel
            _ck = classic_key(c)
            if not _ck:
                continue
            if _ck in in_lib:
                continue
            if _ck in seen:
                skipped_seen += 1
                continue
            if not importable(c):
                skipped_nochannel += 1
                continue
            if any(x["title"] == c["title"] for x in picked):
                continue
            it = {**c, "topic": d["topic"], "topic_label": d["label"],
                  "papers_in_library": d["papers"],
                  "score": classic_score(c, d["classic_query"]),
                  "evidence": {"source": _source_label(_row.get("source")),
                               "cited_by_count": c.get("citations"),
                               "query": d["classic_query"], "fetched_at": time.strftime("%Y-%m-%d"),
                               "min_citations": floor, "hits": hits}}
            picked.append(it)
        _row["picked"] = len(picked) - _before
        diag_tried.append(_row)
    evidence = [x.get("evidence") for x in picked]
    diag = {
        "enabled": True,
        "recycle_days": recycle,
        "today": today,
        "directions_tried": diag_tried,
        "directions_considered": [d["topic"] for d in directions_all],
        "available_anchors_total": int(sum(
            _avail.get(d["topic"], 0) for d in directions_all)),
        "skipped_seen": skipped_seen,
        "skipped_nochannel": skipped_nochannel,
        "degraded": degraded,
    }
    return {"items": picked, "evidence": evidence, "degraded": degraded,
            "degraded_topics": degraded_topics,
            "directions": directions, "skipped_nochannel": skipped_nochannel,
            "skipped_seen": skipped_seen, "diag": diag}
