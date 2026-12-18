"""用户画像：三类条目（stated 用户声明 / inferred 系统推断 / confirmed 用户确认）。

纪律：问答与推荐**只读 stated + confirmed**；inferred 仅用于推荐侧的可选增强，
且用户可逐条查看与删除（拒绝"黑箱画像"）。
"""
from __future__ import annotations

import hashlib
import json
import sqlite3

from labs_core.config import Settings
from labs_core import store


def _id(kind: str, key: str) -> str:
    return hashlib.sha1(f"{kind}|{key}".encode()).hexdigest()[:16]


def upsert(settings: Settings, kind: str, key: str, value, *, confidence: float = 1.0,
           conn: sqlite3.Connection | None = None) -> dict:
    if kind not in ("stated", "inferred", "confirmed"):
        raise ValueError("kind 必须是 stated / inferred / confirmed")
    own = conn is None
    conn = conn or store.connect(settings)
    try:
        eid = _id(kind, key)
        conn.execute(
            "INSERT OR REPLACE INTO profile_entries(entry_id, kind, key, value_json, confidence,"
            " updated_at) VALUES(?,?,?,?,?,?)",
            (eid, kind, key, json.dumps(value, ensure_ascii=False), confidence, store.now()))
        conn.commit()
        return {"entry_id": eid, "kind": kind, "key": key, "value": value,
                "confidence": confidence}
    finally:
        if own:
            conn.close()


def list_entries(settings: Settings, kind: str | None = None,
                 conn: sqlite3.Connection | None = None) -> list[dict]:
    own = conn is None
    conn = conn or store.connect(settings)
    try:
        q = "SELECT * FROM profile_entries"
        args: list = []
        if kind:
            q += " WHERE kind=?"
            args.append(kind)
        q += " ORDER BY updated_at DESC"
        out = []
        for r in conn.execute(q, args).fetchall():
            d = dict(r)
            try:
                d["value"] = json.loads(d.pop("value_json") or "null")
            except Exception:
                d["value"] = None
            out.append(d)
        return out
    finally:
        if own:
            conn.close()


def delete(settings: Settings, entry_id: str) -> bool:
    conn = store.connect(settings)
    try:
        cur = conn.execute("DELETE FROM profile_entries WHERE entry_id=?", (entry_id,))
        conn.commit()
        return cur.rowcount > 0
    finally:
        conn.close()


def effective(settings: Settings, conn: sqlite3.Connection | None = None) -> dict:
    """问答/推荐可用的画像（stated + confirmed）。"""
    rows = list_entries(settings, conn=conn)
    stated = [r for r in rows if r["kind"] in ("stated", "confirmed")]
    domains: list[str] = []
    keywords: list[str] = []
    for r in stated:
        v = r.get("value")
        if r["key"] == "interest" and isinstance(v, dict):
            # v1.13.0（T12）：设置页"研究兴趣" = 门类 slug 列表 + 关键词，
            # 与导入默认门类、推荐查询词、综述切片三处联动。
            domains += [str(x) for x in (v.get("disciplines") or [])]
            keywords += [str(x) for x in (v.get("keywords") or [])]
            continue
        if r["key"] == "domains" and isinstance(v, list):
            domains += [str(x) for x in v]
        elif r["key"] == "keywords" and isinstance(v, list):
            keywords += [str(x) for x in v]
        elif isinstance(v, str) and r["key"].endswith("_desc"):
            keywords += [w for w in v.replace("，", ",").split(",") if w.strip()]
    # v1.14.0（P1-4）：**同一份数据给两个键名**。历史的 `domains` 是三个旧领域，
    # 设置页写的是 taxonomy 门类 slug（存在 `disciplines`）；接口读 `disciplines`、
    # 推荐读 `domains`，两边键名不一致导致"保存成功但回读为空"（用户看到的勾选消失）。
    dom = sorted(set(domains))
    return {"domains": dom, "disciplines": dom,
            "keywords": split_keywords(sorted(set(keywords))),
            "entries": stated}


_SPLIT_RE = None


def split_keywords(items: list[str]) -> list[str]:
    """把关键词**按各种分隔符**拆开并去重（中英文逗号/分号/顿号/斜杠）。

    为什么要在后端再拆一次：前端只按 `,`/`，` 切分，用户输入 `AIDC；MoE建模` 会存成
    **一整串**，推荐时被当成一个精确短语查询 arXiv → 0 候选（实测就是这个原因）。
    这里兜底，任何入口写进来的字符串都会被规范化。
    """
    global _SPLIT_RE
    if _SPLIT_RE is None:
        import re as _re
        _SPLIT_RE = _re.compile(r"[,，;；、/|]+")
    out: list[str] = []
    for it in items:
        for part in _SPLIT_RE.split(str(it)):
            part = part.strip().strip("。.")
            if part and part not in out:
                out.append(part)
    return out


def infer_from_activity(settings: Settings, conn: sqlite3.Connection | None = None,
                        limit: int = 12) -> list[dict]:
    """从行为里推断关注点（只写 inferred，且带置信度）。"""
    own = conn is None
    conn = conn or store.connect(settings)
    try:
        rows = conn.execute(
            "SELECT doc_id, COUNT(*) c FROM citation_audit GROUP BY doc_id ORDER BY c DESC LIMIT ?",
            (limit,)).fetchall() if _has_col(conn, "citation_audit", "doc_id") else []
        out = []
        for r in rows:
            out.append(upsert(settings, "inferred", f"frequent_doc:{r['doc_id']}",
                              {"doc_id": r["doc_id"], "count": r["c"]},
                              confidence=min(0.9, 0.2 + r["c"] * 0.1), conn=conn))
        return out
    finally:
        if own:
            conn.close()


def _has_col(conn: sqlite3.Connection, table: str, col: str) -> bool:
    try:
        return any(r[1] == col for r in conn.execute(f"PRAGMA table_info({table})").fetchall())
    except sqlite3.OperationalError:
        return False
