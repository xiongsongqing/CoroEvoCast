# -*- coding: utf-8 -*-
"""
无外部 pytest 依赖的标准库单元测试执行器 (scripts/run_unit_guards_stdlib.py)：
当远程服务器未预装 pytest 包时，自动执行 tests/test_vfinal_guards.py 中的全部 24 项测试。
"""

from __future__ import annotations

import inspect
from pathlib import Path
import sys
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


class _RaisesCtx:
    def __init__(self, exc_type: type[BaseException]) -> None:
        self.exc_type = exc_type

    def __enter__(self) -> "_RaisesCtx":
        return self

    def __exit__(self, exc_tp, exc_val, tb) -> bool:
        if exc_tp is None:
            raise AssertionError(f"Expected {self.exc_type.__name__} to be raised, but no exception was raised.")
        return issubclass(exc_tp, self.exc_type)


class _MiniPytestShim:
    class mark:
        @staticmethod
        def skipif(cond: bool, reason: str = ""):
            def _dec(fn):
                if cond:
                    fn._skip_reason = reason or "skipped"
                return fn

            return _dec

        @staticmethod
        def parametrize(argname: str, values: list):
            def _dec(fn):
                prev = getattr(fn, "_param_grid", [{}])
                fn._param_grid = [{**p, argname: v} for p in prev for v in values]
                return fn

            return _dec

    @staticmethod
    def raises(exc_type: type[BaseException]) -> _RaisesCtx:
        return _RaisesCtx(exc_type)


def main() -> None:
    try:
        import pytest as real_pytest  # noqa: F401
        import subprocess
        rc = subprocess.call([sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "tests/test_vfinal_guards.py", "-q"], cwd=str(PROJECT_ROOT))
        raise SystemExit(rc)
    except ImportError:
        sys.modules["pytest"] = _MiniPytestShim()  # type: ignore[assignment]

    import tests.test_vfinal_guards as tg

    passed = 0
    for cls_name, cls_obj in inspect.getmembers(tg, inspect.isclass):
        if not cls_name.startswith("Test"):
            continue
        inst = cls_obj()
        for m_name, m_fn in inspect.getmembers(inst, inspect.ismethod):
            if not m_name.startswith("test_"):
                continue
            if getattr(m_fn, "_skip_reason", None):
                print(f"[SKIP] {cls_name}.{m_name} ({getattr(m_fn, '_skip_reason')})", flush=True)
                continue
            grid = getattr(m_fn, "_param_grid", [{}])
            for kw in grid:
                m_fn(**kw)
                passed += 1
                print(f"[PASS] {cls_name}.{m_name} {kw if kw else ''}", flush=True)

    print(f"\n[ALL {passed} UNIT GUARD TESTS PASSED]", flush=True)


if __name__ == "__main__":
    main()
