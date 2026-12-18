"""候选抓取：arXiv API（主通道）。不依赖联网搜索，稳定可重复。

纪律（沿用 v0.1 的教训）：
  · 显式 `max_results`，否则 arXiv 默认只回 10 条（E18）；
  · 批间节流 ≥3s，429 指数退避；
  · 结果只作候选，绝不自动入库（入库必须走"加入库"显式动作）。
"""
from __future__ import annotations

import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

# F-22：明文 http 在强制 https 的网络上会静默失败（被 fill_supplement 吞成空列表）；
# export.arxiv.org 支持 https，改掉不影响任何解析逻辑。
ARXIV_API = "https://export.arxiv.org/api/query"
NS = {"a": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}
_LAST = [0.0]


def _throttle(gap: float = 3.0) -> None:
    wait = gap - (time.time() - _LAST[0])
    if wait > 0:
        time.sleep(wait)
    _LAST[0] = time.time()


def search(query: str, *, max_results: int = 40, categories: list[str] | None = None,
           sort: str = "submittedDate", timeout: int = 20, attempts: int = 2) -> list[dict]:
    """按查询式抓取 arXiv 最新论文。"""
    q = query.strip()
    if categories:
        q = "(" + q + ") AND (" + " OR ".join(f"cat:{c}" for c in categories) + ")" if q else \
            " OR ".join(f"cat:{c}" for c in categories)
    params = {
        "search_query": q or "cat:cs.LG",
        "start": 0,
        "max_results": max(1, min(int(max_results), 200)),
        "sortBy": sort,
        "sortOrder": "descending",
    }
    url = ARXIV_API + "?" + urllib.parse.urlencode(params)
    _throttle()
    for attempt in range(max(1, int(attempts))):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "zjnote/1.0"})
            with urllib.request.urlopen(req, timeout=max(5, int(timeout))) as r:
                xml = r.read().decode("utf-8", "replace")
            return _parse(xml)
        except Exception as e:
            if attempt >= max(1, int(attempts)) - 1:
                raise RuntimeError(f"arXiv 抓取失败: {type(e).__name__}: {e}") from e
            time.sleep(3 * (attempt + 1))
    return []


def _parse(xml: str) -> list[dict]:
    out = []
    try:
        root = ET.fromstring(xml)
    except ET.ParseError:
        return out
    for e in root.findall("a:entry", NS):
        def txt(tag: str) -> str:
            node = e.find(tag, NS)
            return (node.text or "").strip() if node is not None else ""

        raw_id = txt("a:id")
        aid = re.sub(r"^.*?/abs/", "", raw_id)
        aid = re.sub(r"v\d+$", "", aid)
        cats = [c.get("term") for c in e.findall("a:category", NS) if c.get("term")]
        out.append({
            "arxiv_id": aid,
            "title": re.sub(r"\s+", " ", txt("a:title")),
            "abstract": re.sub(r"\s+", " ", txt("a:summary"))[:1500],
            "published": txt("a:published")[:10],
            "updated": txt("a:updated")[:10],
            "authors": [(a.find("a:name", NS).text or "").strip()
                        for a in e.findall("a:author", NS) if a.find("a:name", NS) is not None],
            "categories": cats,
            "url": f"https://arxiv.org/abs/{aid}" if aid else raw_id,
        })
    return out


def build_query(domains: list[str], keywords: list[str], *, max_terms: int = 8) -> tuple[str, list[str]]:
    """把画像翻成 arXiv 查询式 + 类目过滤。"""
    cat_map = {
        "optical-interconnect": ["physics.optics", "eess.SP", "cs.ET"],
        "dc-network": ["cs.NI", "cs.DC"],
        "model-perf": ["cs.LG", "cs.DC", "cs.PF"],
    }
    # v1.13.0（T12）：门类可以是 taxonomy slug（`electronics/photonics/optics.cpo` 这类），
    # 也可能还是老的 3 个域 —— 两种都认（先查 taxonomy，再回退旧映射）。
    try:
        from labs_taxonomy import taxonomy as _tax
        for _d in domains:
            node = _tax.path_of(_d)
            if node:
                cat_map[_d] = list(_tax.load_topic_cats(_d))
            elif "/" in _d:
                cat_map[_d] = list(_tax.load_field_cats(_d))
            elif _d in {x["slug"] for x in (_tax.disciplines() or [])}:
                cat_map[_d] = list(_tax.load_discipline_cats(_d))
    except Exception:
        pass
    cats: list[str] = []
    for d in domains:
        cats += cat_map.get(d, [])
    terms = [k for k in keywords][:max_terms]
    q = " OR ".join(f'abs:"{t}"' for t in terms) if terms else ""
    return q, sorted(set(cats))


# ---------------------------------------------------------------- v1.14.0（P1-5）
# 推荐查不到东西的根因（实测）：关键词被存成一整串中文（`AIDC；模型训练推理…`），
# `build_query` 又把它塞进 `abs:"…"` 做精确短语 → arXiv（英文库）必然 0 命中。
# 这里补三件事：①中文关键词翻成英文检索词（带缓存）；②查询逐级回退；③不足时用"近期热门"补齐。

_CJK_RE = __import__("re").compile(r"[\u4e00-\u9fff]")


def has_cjk(text: str) -> bool:
    return bool(_CJK_RE.search(text or ""))


def translate_terms(settings, keywords: list[str], *, limit: int = 8) -> list[str]:
    """把画像关键词变成**英文检索词**（中文才翻，英文原样保留）。

    走 `query_rewrite` 路由 + prompt 版本缓存：同一批关键词只花一次钱；
    LLM 不可用时**降级**为"丢弃中文词"，绝不让推荐整体失败。
    """
    from labs_core import store
    terms: list[str] = []
    need: list[str] = []
    for k in keywords:
        k = str(k).strip()
        if not k:
            continue
        if has_cjk(k):
            need.append(k)
        else:
            terms.append(k)
    if not need:
        return terms[:limit]
    try:
        from labs_llm import prompts
        from labs_llm.client import LLM
        conn = store.connect(settings)
        try:
            with LLM(settings, conn) as llm:
                data, _ = llm.chat_json(
                    "query_rewrite",
                    [{"role": "user", "content": prompts.get("RECOMMEND_TERMS").format(
                        keywords="；".join(need))}],
                    prompt_version=prompts.version_of("RECOMMEND_TERMS"),
                    cache_meta={"k": "|".join(need)})
            got = data.get("terms") if isinstance(data, dict) else data
            for t in got or []:
                t = str(t).strip()
                if t and not has_cjk(t) and t not in terms:
                    terms.append(t)
        finally:
            conn.close()
    except Exception:
        pass
    return terms[:limit]


def build_queries(domains: list[str], keywords: list[str], terms: list[str]) -> list[str]:
    """查询回退链：短语 AND → 全词 OR →（空，仅靠类目）。"""
    import re as _re
    _ = build_query(domains, keywords)          # 保持旧签名可用（类目映射在下面单独取）
    words = [t for t in (terms or keywords) if t]
    out: list[str] = []
    if words:
        top = [w for w in words[:3] if len(w) <= 40]
        if top:
            out.append(" AND ".join(f'abs:"{w}"' for w in top))
        out.append(" OR ".join(f'abs:"{w}"' for w in words[:6]))
        # v1.39.1（第三十九轮 B44 第三级）：**单最窄词**（最短的那个术语）作为最宽一级回退。
        # 为什么不是"仅靠类目"：主区的设计是"命中关键词"，去掉关键词会把池子灌成热门区，
        # 直接破坏「命中 / 热门补充」两分区（用户拍板 D80）。所以最宽一级仍然**必须含关键词**，
        # 只是把 6 个 OR 收缩到 1 个，召回显著变宽、相关性仍成立。
        # 触发条件由 `rank.run_daily` 控制：只有候选数 < `recommend.min_candidates` 才会走到这里。
        short = sorted({w for w in words if len(w) >= 2}, key=len)[:1]
        if short:
            cand = f'abs:"{short[0]}"'
            if cand not in out:
                out.append(cand)
    return [q for q in out if q.strip()]


def hot_query(categories: list[str]) -> str:
    """近期热门查询：只按类目取最新（不掺关键词，保证非空）。"""
    return ""
