"""system_ops 里几个容易出错的点。

``active_window`` 是 ``self.screen.look`` 的硬信息来源：读不到必须返回空串，
不能抛也不能返回半截垃圾——调用方靠空串决定要不要拼这段。
"""

from __future__ import annotations

import unittest

from xiaozhi_linux import system_ops as ops


class TestActiveWindow(unittest.TestCase):
    def test_returns_string_or_empty(self):
        got = ops.active_window()
        self.assertIsInstance(got, str)
        # 要么是窗口标题，要么是空串，不能是报错文本
        self.assertNotIn("没装", got)
        self.assertNotIn("Traceback", got)

    def test_no_crash_when_tools_missing(self):
        """xdotool/xprop 都没有时也要安静地返回空串。"""
        real = ops._which
        try:
            ops._which = lambda name: False
            self.assertEqual(ops.active_window(), "")
        finally:
            ops._which = real


class TestListWindows(unittest.TestCase):
    def test_returns_string(self):
        got = ops.list_windows()
        self.assertIsInstance(got, str)
        self.assertTrue(got)


if __name__ == "__main__":
    unittest.main()
