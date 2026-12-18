"""每日推荐：画像 → 候选 → 重排 → 只对入选项生成 TLDR（token 用量控制在这里）。

原则（对齐 structure 蓝图 §二）：
  · 推荐不消耗大量 token：重排是本地词面相似度 + 时间衰减，LLM 只处理最终 ≤N 篇；
  · 结果按日期落盘（幂等）：同一天重复运行不重复花钱；
  · 断网可降级：抓不到候选时返回上次结果 + 明确说明。
"""
from __future__ import annotations

import json
import re
import datetime as _dt
import time
from pathlib import Path

from labs_core.config import Settings
from labs_core import store

MAX_CANDIDATES = 60


def _path(settings: Settings, day: str) -> Path:
    p = settings.data_dir / "recommend" / f"{day}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def _profile_terms(settings: Settings, conn) -> tuple[list[str], list[str]]:
    from labs_recommend import profile as profile_mod

    eff = profile_mod.effective(settings, conn=conn)
    keywords = list(eff.get("keywords") or [])
    domains = list(eff.get("domains") or [])
    # 若没显式画像 → 从库内标签热度推断（仍是 stated 之外的只读推断，不写库）
    if not keywords:
        rows = conn.execute(
            "SELECT tags_json FROM documents WHERE tags_json IS NOT NULL AND tags_json != '[]'"
        ).fetchall()
        cnt: dict[str, int] = {}
        for r in rows:
            try:
                for t in json.loads(r["tags_json"] or "[]"):
                    cnt[str(t)] = cnt.get(str(t), 0) + 1
            except Exception:
                continue
        keywords = [t for t, _ in sorted(cnt.items(), key=lambda x: -x[1])[:12]]
    if not domains:
        rows = conn.execute("SELECT domain, COUNT(*) c FROM documents GROUP BY domain"
                            " ORDER BY c DESC LIMIT 3").fetchall()
        domains = [r["domain"] for r in rows]
    return keywords, domains


def _already_in_library(conn, arxiv_ids: set[str]) -> set[str]:
    if not arxiv_ids:
        return set()
    marks = ",".join("?" * len(arxiv_ids))
    rows = conn.execute(
        f"SELECT arxiv FROM documents WHERE arxiv IN ({marks})", list(arxiv_ids)).fetchall()
    have = set()
    for r in rows:
        a = re.sub(r"^10\.48550/arXiv\.|^arXiv:|v\d+$", "", (r["arxiv"] or "").strip(), flags=re.I)
        if a:
            have.add(a)
    return have


def _score(cand: dict, keywords: list[str], now_ts: float) -> float:
    text = f"{cand.get('title','')} {cand.get('abstract','')}".lower()
    hits = sum(1 for k in keywords if str(k).lower() in text)
    kw = hits / max(1, len(keywords))
    try:
        # F-25：arXiv 的 `published` 是 UTC 日期；用本地 mktime 会让"新鲜度"随机器时区漂移
        pub = _dt.datetime.strptime(cand.get("published") or "2020-01-01",
                                    "%Y-%m-%d").replace(tzinfo=_dt.timezone.utc).timestamp()
        age_days = max(0.0, (now_ts - pub) / 86400.0)
    except Exception:
        age_days = 365.0
    recency = 1.0 / (1.0 + age_days / 30.0)
    return round(kw * 0.65 + recency * 0.35 + hits * 0.02, 4)


def fill_supplement(top: list[dict], keywords: list[str], *, limit: int, cats: list[str],
                    have: set[str], seen: set[str], now: float,
                    fetch=None) -> list[dict]:
    """命中不足 limit 时，用"近期热门"补齐（v1.14.0，P1-5，用户拍板 D80）。

    规则：只补**不在库内、30 天内没推过、也不在本期命中里**的条目；补进来的打
    `supplement=True` + `supplement_reason`，前端据此**分区展示**，绝不和"命中关键词"混在一起。
    抓不到（离线/异常）就返回空——调用方仍会把"命中为空"如实展示，不静默。
    """
    if len(top) >= limit:
        return []
    fetch = fetch or __import__("labs_recommend.fetch", fromlist=["search"])
    try:
        hot = fetch.search("", max_results=max(limit * 4, 24), categories=cats or None)
    except Exception:
        return []
    out: list[dict] = []
    taken = {c["arxiv_id"] for c in top}
    for c in hot:
        if len(top) + len(out) >= limit:
            break
        if c["arxiv_id"] in taken or c["arxiv_id"] in have or c["arxiv_id"] in seen:
            continue
        c = dict(c)
        c["score"] = _score(c, keywords, now)
        c["supplement"] = True
        c["supplement_reason"] = "近期热门（未命中你的关键词）"
        out.append(c)
        taken.add(c["arxiv_id"])
    return out


def run_daily(settings: Settings, *, limit: int = 8, use_web: bool = False,
              force: bool = False, day: str | None = None,
              deadline_s: float = 600.0) -> dict:
    """跑一期推荐。

    v1.49.x：**分阶段进度 + 总预算 + 部分结果**。
    - 每阶段写 `jobs.progress/note`，前端任务详情可见“抓取/评分/TLDR x/y/经典”；
    - 到总预算（默认 600s）时返回**已经拿到的部分**（`partial=True`），不再“5 分钟无输出”；
    - 在每条/每阶段调用 `jobs.checkpoint()`：支持暂停/撤销（安全边界）。
    """
    from labs_llm import budget
    from labs_recommend import fetch
    from labs_core import job_context as _jobs

    def _cp(msg: str = "", done: int | None = None, total: int | None = None) -> None:
        try:
            _jobs.checkpoint(msg, done, total)
        except Exception as e:                                  # noqa: BLE001
            # JobPaused/JobCancelled 必须向上抛；其它（无任务上下文）忽略
            if type(e).__name__ in ("JobPaused", "JobCancelled"):
                raise
    def _progress(done: int, total: int, msg: str) -> None:
        try:
            _jobs.progress(done, total, msg)
        except Exception:                                        # noqa: BLE001
            pass
    def _left() -> float:
        return float(deadline_s or 0) - (time.monotonic() - _t0)

    _t0 = time.monotonic()
    cp = {}
    try:
        cp = _jobs.resume_context() or {}
    except Exception:                                            # noqa: BLE001
        cp = {}
    deadline_hit = False
    day = day or time.strftime("%Y-%m-%d")
    out_path = _path(settings, day)
    if out_path.exists() and not force:
        try:
            cached = json.loads(out_path.read_text(encoding="utf-8"))
            cached["from_cache"] = True
            return cached
        except Exception:
            pass

    conn = store.connect(settings)
    try:
        _progress(0, 5, "阶段 1/5：读取研究画像…")
        _cp("阶段 1/5：读取研究画像…")
        keywords, domains = _profile_terms(settings, conn)
        # v1.14.0（P1-5）：中文关键词先翻成英文检索词；查询走"短语 AND → 全词 OR"回退链。
        terms = fetch.translate_terms(settings, keywords)
        query, cats = fetch.build_query(domains, keywords)
        cands: list[dict] = []
        query_used = ""
        errors: list[str] = []
        # v1.39.1（第三十九轮 B44 后半）：**候选不足时继续沿回退链累积，而不是见到有结果就停**。
        # 病灶：旧实现一碰到"AND 短语查询"有结果就 break，于是单日候选恒为 20 上下；
        # 再叠加去重（已在库 + 推过的），主区 `items` 长期为 0，用户看到的全是 supplement 兜底。
        # 实测 `data/recommend/2026-11-17.json`：candidates=21 → items=0。
        # 现在按 `recommend.min_candidates`（默认 30）续取：短语 AND → 全词 OR → …，
        # 候选按 arxiv_id 去重合并。**只会让候选变多，不会变少**（纯增量，无退化风险）。
        _min_c = int(((settings.raw or {}).get("recommend") or {}).get("min_candidates", 30) or 0)
        _seen_ids: set[str] = set()
        _progress(1, 5, "阶段 2/5：抓取候选（arXiv）…")
        for _qi, q in enumerate(fetch.build_queries(domains, keywords, terms)):
            if _left() <= 0:
                deadline_hit = True
                break
            _cp(f"阶段 2/5：抓取候选（{_qi + 1}）…", 1, 5)
            try:
                got = fetch.search(q, max_results=MAX_CANDIDATES,
                                    categories=cats or None, timeout=20, attempts=2)
            except Exception as e:
                errors.append(f"{type(e).__name__}: {str(e)[:120]}")
                continue
            if got:
                _new = [c for c in got if c.get("arxiv_id") not in _seen_ids]
                for c in _new:
                    _seen_ids.add(c.get("arxiv_id"))
                cands.extend(_new)
                query_used = query_used or q
                if _min_c <= 0 or len(cands) >= _min_c:
                    break
        if not cands and errors:
            return {"day": day, "error": f"候选抓取失败：{errors[0]}",
                    "hint": "arXiv 不可达时可稍后重试；已有缓存结果会继续可用",
                    "items": [], "keywords": keywords, "domains": domains, "terms": terms}

        _progress(2, 5, f"阶段 3/5：评分与去重（候选 {len(cands)}）…")
        _cp("阶段 3/5：评分与去重…", 2, 5)
        have = _already_in_library(conn, {c["arxiv_id"] for c in cands})
        # v1.13.0（D4）：**跨期去重** —— 30 天内推荐过的先跳过（不再"天天同一批"）。
        seen = _seen_recent(conn, settings=settings)
        now = time.time()
        scored = []
        skipped_seen = 0
        for c in cands:
            if c["arxiv_id"] in have:
                continue
            if c["arxiv_id"] in seen:
                skipped_seen += 1
                continue
            c["score"] = _score(c, keywords, now)
            scored.append(c)
        scored.sort(key=lambda x: -x["score"])
        top = scored[: max(1, limit)]

        # LLM 只处理入选项；超预算则跳过 TLDR（推荐仍然可用）
        llm_ok = True
        try:
            budget.require(settings, conn)
        except budget.BudgetExceeded:
            llm_ok = False

        if llm_ok and top:
            from labs_llm import prompts
            from labs_llm.client import LLM
            from labs_rag import retrieve
            _progress(3, 5, f"阶段 4/5：生成 TLDR（0/{len(top)}）…")
            _done_tldr = dict(cp.get("tldr") or {})
            with LLM(settings, conn) as llm:
                for _ti, c in enumerate(top):
                    if c.get("arxiv_id") in _done_tldr:
                        c.update(_done_tldr[c["arxiv_id"]])
                    else:
                        if _left() <= 0:
                            deadline_hit = True
                            break
                        _cp(f"阶段 4/5：生成 TLDR（{_ti + 1}/{len(top)}）…",
                            3, 5)
                    rel = retrieve.search(settings, c["title"], limit=3, conn=conn)
                    related = [{"doc_id": r["doc_id"], "title": r["title"]} for r in rel]
                    try:
                        data, res = llm.chat_json(
                            "recommend",
                            [{"role": "user", "content": prompts.get("RECOMMEND_TLDR").format(
                                title=c["title"], abstract=c["abstract"][:900],
                                related="\n".join(f"- {r['title']}" for r in related) or "（无）")}],
                            prompt_version=prompts.version_of("RECOMMEND_TLDR"),
                            cache_meta={"arxiv": c["arxiv_id"]})
                        c["tldr"] = str(data.get("tldr") or "")[:200]
                        c["related_note"] = str(data.get("related_to_library") or "")[:240]
                    except Exception as e:
                        c["tldr"] = ""
                        c["llm_error"] = f"{type(e).__name__}: {str(e)[:120]}"
                    c["related"] = related
                    if c.get("arxiv_id") and c.get("tldr"):
                        _done_tldr[c["arxiv_id"]] = {"tldr": c.get("tldr"),
                                                     "related_note": c.get("related_note", "")}
                        try:
                            _jobs and _jobs.save_checkpoint({"tldr": _done_tldr})
                        except Exception:                        # noqa: BLE001
                            pass

        # ===== v1.14.0（P1-5）**保底**：命中不足 limit 时用"近期热门"补齐 =====
        # 用户拍板 D80：分两区展示——「命中关键词」/「热门补充（未命中关键词）」，禁止静默空。
        _progress(4, 5, "阶段 5/5：补充位与领域经典…")
        _cp("阶段 5/5：补充位与领域经典…", 4, 5)
        supplement = [] if deadline_hit else fill_supplement(
            top, keywords, limit=limit, cats=cats, have=have, seen=seen, now=now)

        # v1.27.0（S5）：**领域经典（搜索机制）**——按库内方向分布去 OpenAlex 检索奠基论文。
        # 独立分区，不占当日 8 条近期论文名额；失败/离线不阻塞（`classics_degraded` 说明原因）。
        classics_items: list[dict] = []
        classics_evidence: list[dict] = []
        classics_degraded = ""
        classics_skipped = 0
        classics_diag: dict = {}
        # 第四十四轮 F：**逐方向**降级明细（`[{topic, reason, retried, ...}]`）。
        # 旧实现只透传一个 `classics_degraded` 字符串 ⇒ 前端只能说"经典检索降级了"，
        # 用户反馈 ①要求的是"3/30 方向用缓存（明细）"——没有明细就做不到。
        classics_degraded_topics: list[dict] = []
        classics_seen_skip = 0
        if deadline_hit:
            classics_degraded = "总预算耗尽：经典分区未运行（已保留已抓取结果）"
        else:
            try:
                from labs_recommend import classics as _classics
                # v1.28.0（P1-C2）：配额按"本期实际条目数"算（用户 D1 = 25%，夹 2–4 条）。
                # 旧实现写死 2 条：条目多的期数里经典占比会被稀释到 15% 以下。
                _slots = len(top) + len(supplement)
                _cl = _classics.pick(settings, conn, limit=_classics.quota(_slots))
                classics_items = _cl.get("items") or []
                classics_evidence = _cl.get("evidence") or []
                classics_degraded = _cl.get("degraded") or ""
                # v1.33.0：把"因无下载渠道被跳过"的条数带给前端 —— 用户问过
                # "领域经典是没有文章了吗？抓着一篇 triton 反复推荐？"，这个数字就是答案。
                classics_skipped = int(_cl.get("skipped_nochannel") or 0)
                # v1.34.0（P1）：诊断与"回收窗口跳过数"一起带给前端 —— 空态要能说清"为什么没有经典"
                classics_diag = _cl.get("diag") or {}
                classics_degraded_topics = _cl.get("degraded_topics") or []
                classics_seen_skip = int(_cl.get("skipped_seen") or 0)
            except Exception as _e:                               # noqa: BLE001
                classics_degraded = f"{type(_e).__name__}: {str(_e)[:80]}"

        eff_suppress = 0
        try:
            eff_suppress = int(((settings.raw or {}).get("recommend") or {}).get("suppress_days", 0) or 0)
        except Exception:
            eff_suppress = 0
        payload = {
            "day": day, "generated_at": store.now(), "keywords": keywords, "domains": domains,
            "terms": terms, "query": query_used or query, "categories": cats,
            "candidates": len(cands), "skipped_in_library": len(have),
            # v1.27.0（S5）：0 = 永久去重（新默认）；>0 = 保留 N 天滚动窗口（设置页可调）
            "skipped_seen": skipped_seen, "suppress_days": eff_suppress, "llm_enabled": llm_ok,
            "items": top, "supplement": supplement,
            "supplement_reason": "近期热门（未命中你的关键词）" if supplement else "",
            "use_web": use_web, "from_cache": False,
            "classics": classics_items, "classics_evidence": classics_evidence,
            "classics_degraded": classics_degraded,
            "classics_degraded_topics": classics_degraded_topics,
            "classics_skipped_nochannel": classics_skipped,
            "classics_skipped_seen": classics_seen_skip,
            "classics_diag": classics_diag,
            # v1.28.0（P1-C2）：把"本期总量 / 经典条数"一起给前端，
            # 界面可以直接写出"经典 2 条 = 总量 10 的 20%"，不用前端猜。
            "classics_quota": len(classics_items),
            "classics_slots": len(top) + len(supplement),
            # v1.49.x：部分结果 / 预算耗尽要如实告诉前端
            "partial": bool(deadline_hit),
            "deadline_exceeded": bool(deadline_hit),
            "deadline_s": float(deadline_s or 0),
        }
        out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
        # v1.27.0（S5）：**补充位与经典也要记 seen**（旧实现只记 items → supplement 明天还会再出现）
        _mark_seen(conn, [c["arxiv_id"] for c in (top + supplement) if c.get("arxiv_id")], day)
        # v1.33.0（第 32 轮·B）：**经典也要进 seen**，且键与 `classics.classic_key()` 一致。
        # 旧实现只记 `arxiv_id`，而经典常没有 arXiv 号 → 一行都不记 → 第二天原样再推（Triton 就是这样）。
        try:
            from labs_recommend import classics as _cl_mod
            _mark_seen(conn, [k for k in (_cl_mod.classic_key(x) for x in classics_items) if k], day)
        except Exception:
            _mark_seen(conn, [x["arxiv_id"] for x in classics_items if x.get("arxiv_id")], day)
        conn.commit()
        _save_run(conn, payload, settings)      # v1.12.0（R1）：历史可回看/可删除，只留最近 KEEP_RUNS 期
        return payload
    finally:
        conn.close()


KEEP_RUNS = 30          # 用户决策 B：历史只保留最近 30 期
SUPPRESS_DAYS = 30      # 用户决策 D4：30 天内推荐过的论文不再重复出现
WEEKLY_WEEKDAY = 0      # 默认节律：每周一（arXiv 工作日 14:00 ET 截稿、约 20:00 ET 公告）


def _seen_recent(conn, days: int | None = None, settings=None) -> set[str]:
    """被推荐过的 arXiv id（跨期去重）。

    v1.27.0（S5，用户决策 4）：默认**永久去重**（`days=None` → 取配置 `recommend.suppress_days`，
    配 0 表示永不重复出现；这是新默认）。旧行为是固定 30 天滚动窗口，用户明确要求"推过就别再推"。
    """
    if days is None:
        # F-20：优先用**调用方传入的** settings（报告里的 suppress_days 与实际窗口必须同源）；
        # 只有完全没传时才退回进程全局设置。
        try:
            src = getattr(settings, "raw", None)
            if src is None:
                from labs_core.settings_store import current as _cur
                src = getattr(_cur(), "raw", None)
            days = int(((src or {}).get("recommend") or {}).get("suppress_days", 0) or 0)
        except Exception:
            days = 0
    try:
        if int(days or 0) <= 0:
            rows = conn.execute("SELECT arxiv_id FROM recommend_seen").fetchall()
        else:
            rows = conn.execute(
                "SELECT arxiv_id FROM recommend_seen"
                " WHERE julianday(?)-julianday(last_day) <= ?", (time.strftime("%Y-%m-%d"), days)
            ).fetchall()
        return {str(dict(r)["arxiv_id"]) for r in rows}
    except Exception:
        return set()


def _mark_seen(conn, arxiv_ids: list[str], day: str) -> None:
    """记下本期推荐的论文（upsert，保留 first_day / 累加 times）。"""
    for aid in arxiv_ids:
        try:
            conn.execute(
                "INSERT INTO recommend_seen(arxiv_id,first_day,last_day,times)"
                " VALUES(?,?,?,1)"
                " ON CONFLICT(arxiv_id) DO UPDATE SET last_day=excluded.last_day,"
                " times=recommend_seen.times+1", (aid, day, day))
        except Exception:
            continue


def due_info(settings: Settings, cadence: str = "weekly") -> dict:
    """返回"这一期该不该现在跑"的判断（前端用来提示，不阻塞手动刷新）。"""
    try:
        runs = history(settings, limit=1)
        last = runs[0]["day"] if runs else ""
    except Exception:
        last = ""
    today = time.strftime("%Y-%m-%d")
    if cadence == "daily":
        due = last != today
    elif cadence == "monthly":
        due = (not last) or last[:7] != today[:7]
    else:                                   # weekly：与上一期至少隔 6 天
        try:
            gap = (time.mktime(time.strptime(today, "%Y-%m-%d"))
                   - time.mktime(time.strptime(last, "%Y-%m-%d"))) / 86400
        except Exception:
            gap = 99
        due = gap >= 6
    return {"cadence": cadence, "last_day": last, "today": today, "due": due,
            "weekday": WEEKLY_WEEKDAY}


def _save_run(conn, payload: dict, settings: Settings) -> None:
    """把一期推荐写入 recommend_runs，并裁剪到最近 KEEP_RUNS 期。

    双写而非替换文件：文件是"今日视图"的快速路径（today 读它免解析 SQL），
    表是"历史视图"的查询面（列表/删除/裁剪）。两处内容一致，payload_json 是同一份。
    """
    day = str(payload.get("day") or time.strftime("%Y-%m-%d"))
    try:
        conn.execute(
            "INSERT OR REPLACE INTO recommend_runs(day,generated_at,items_n,candidates,"
            "keywords_json,payload_json,created_at) VALUES(?,?,?,?,?,?,?)",
            (day, str(payload.get("generated_at") or store.now()),
             len(payload.get("items") or []), int(payload.get("candidates") or 0),
             json.dumps(payload.get("keywords") or [], ensure_ascii=False),
             json.dumps(payload, ensure_ascii=False), store.now()))
        # 裁剪：保留最近 KEEP_RUNS 期（按 day 倒序），更早的表行与文件一起清掉
        rows = conn.execute("SELECT day FROM recommend_runs ORDER BY day DESC").fetchall()
        for r in rows[KEEP_RUNS:]:
            old_day = dict(r)["day"]
            conn.execute("DELETE FROM recommend_runs WHERE day=?", (old_day,))
            try:
                f = _path(settings, old_day)
                if f.exists():
                    f.unlink()
            except OSError:
                pass
        conn.commit()
    except Exception:
        conn.rollback()


def backfill_from_files(settings: Settings) -> int:
    """把历史遗留的 `data/recommend/<day>.json` 补录进表（一次性，幂等）。

    为什么需要：v1.11 之前只有文件、没有表。迁移上线后若不做回填，用户已有的历史
    会在页面上"凭空消失"（文件还在，但列表读表）。只在表为空时跑，避免每次开页都扫目录。
    """
    d = settings.data_dir / "recommend"
    if not d.is_dir():
        return 0
    conn = store.connect(settings)
    try:
        n = conn.execute("SELECT COUNT(*) c FROM recommend_runs").fetchone()
        if (dict(n)["c"] if n else 0) > 0:
            return 0
    except Exception:
        return 0
    added = 0
    try:
        for f in sorted(d.glob("*.json")):
            try:
                payload = json.loads(f.read_text(encoding="utf-8"))
            except Exception:
                continue
            if not isinstance(payload, dict) or not payload.get("day"):
                continue
            _save_run(conn, payload, settings)
            added += 1
    finally:
        conn.close()
    return added


def history(settings: Settings, limit: int = KEEP_RUNS) -> list[dict]:
    """历史列表（不返回完整 payload，只给回看需要的元信息）。"""
    backfill_from_files(settings)       # 老数据一次性补录（表非空时零成本返回）
    conn = store.connect(settings)
    try:
        rows = conn.execute(
            "SELECT day,generated_at,items_n,candidates,keywords_json FROM recommend_runs"
            " ORDER BY day DESC LIMIT ?", (max(1, min(int(limit or KEEP_RUNS), 200)),)).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            try:
                d["keywords"] = json.loads(d.pop("keywords_json") or "[]")
            except Exception:
                d["keywords"] = []
            out.append(d)
        return out
    except Exception:
        return []
    finally:
        conn.close()


def get_run(settings: Settings, day: str) -> dict | None:
    """回看某一期：**完整 payload**（全信息，含每条的 tldr/related/score）。"""
    conn = store.connect(settings)
    try:
        r = conn.execute("SELECT payload_json FROM recommend_runs WHERE day=?",
                         (day,)).fetchone()
        if r:
            try:
                d = json.loads(dict(r)["payload_json"])
                d["from_history"] = True
                return d
            except Exception:
                pass
    except Exception:
        pass
    finally:
        conn.close()
    p = _path(settings, day)      # 表缺失时回退到文件（老数据兼容）
    if p.exists():
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            d["from_history"] = True
            return d
        except Exception:
            return None
    return None


def delete_run(settings: Settings, day: str) -> dict:
    """删除一期推荐（表 + 文件双删，幂等）。"""
    conn = store.connect(settings)
    n = 0
    try:
        cur = conn.execute("DELETE FROM recommend_runs WHERE day=?", (day,))
        n = cur.rowcount or 0
        conn.commit()
    finally:
        conn.close()
    removed = False
    p = _path(settings, day)
    if p.exists():
        try:
            p.unlink()
            removed = True
        except OSError:
            removed = False
    return {"deleted": bool(n or removed), "day": day, "rows": n, "file": removed}


def today(settings: Settings) -> dict:
    day = time.strftime("%Y-%m-%d")
    p = _path(settings, day)
    if p.exists():
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            d["from_cache"] = True
            return d
        except Exception:
            pass
    return {"day": day, "items": [], "from_cache": False,
            "hint": "今日尚未生成推荐：POST /api/v1/recommend/run 或运行 zjnote recommend run"}


def feedback(settings: Settings, *, arxiv_id: str, interested: bool, day: str | None = None) -> dict:
    """记录"感兴趣/不感兴趣"。仅落本地文件，不训练、不外传。"""
    day = day or time.strftime("%Y-%m-%d")
    p = settings.data_dir / "recommend" / "feedback.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    rec = {"day": day, "arxiv_id": arxiv_id, "interested": bool(interested), "at": store.now()}
    with p.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return rec


