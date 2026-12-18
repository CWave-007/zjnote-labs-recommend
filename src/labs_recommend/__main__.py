"""labs_recommend 命令行入口：仅提供 `--selftest`（不联网、不写库）。"""
from __future__ import annotations

import sys

from labs_recommend import __version__


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] not in ("--selftest", "-s"):
        print("用法: python -m labs_recommend --selftest")
        return 2
    print(f"labs_recommend {__version__} 自检")
    from labs_recommend import rank
    print(f"  rank 接口={[x for x in dir(rank) if x.islower() and not x.startswith('_')][:8]}")
    print("OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
