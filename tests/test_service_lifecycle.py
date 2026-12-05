"""服务生命周期：握手完成后必须继续守着，不能自己把自己关掉。

线上踩过的坑：`run()` 里 `_boot()` 一返回就直奔 `finally` 的 `shutdown()`，
连接刚握上手就被自己关掉（收包任务被静默 cancel），表现成「握手完就哑、
进程还活着、没有任何日志」。这里把它钉死。
"""

from __future__ import annotations

import asyncio
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from xiaozhi_linux import log  # noqa: E402
from xiaozhi_linux.config import Prefs  # noqa: E402
from xiaozhi_linux.service import AssistantService, State  # noqa: E402

log.setup("WARNING")


def _service(tmp: str) -> AssistantService:
    prefs = Prefs(str(Path(tmp) / "config.json"))
    prefs.audio_backend = "null"
    return AssistantService(prefs, on_event=lambda *_a: None)


class RunKeepsAliveTest(unittest.IsolatedAsyncioTestCase):
    async def test_boot_return_does_not_shutdown(self) -> None:
        """_boot 正常返回后，run() 必须继续跑，shutdown 不能被调用。"""
        with tempfile.TemporaryDirectory() as tmp:
            svc = _service(tmp)
            calls = {"boot": 0, "shutdown": 0}

            async def fake_boot() -> None:
                calls["boot"] += 1
                # 模拟「握上手」：状态进入 READY，然后 _boot 返回
                svc._set_state(State.READY, "已就绪")

            async def fake_shutdown() -> None:
                calls["shutdown"] += 1
                svc._stopped = True

            svc._boot = fake_boot  # type: ignore[method-assign]
            svc.shutdown = fake_shutdown  # type: ignore[method-assign]

            task = asyncio.create_task(svc.run())
            await asyncio.sleep(1.2)  # 足够跑过两个 0.5s 的守望周期

            self.assertEqual(calls["boot"], 1, "_boot 应该只跑一次")
            self.assertEqual(calls["shutdown"], 0, "握手完成后不该自己 shutdown")
            self.assertFalse(task.done(), "run() 应该还在守着")

            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):
                pass
            self.assertEqual(calls["shutdown"], 1, "被取消时才 shutdown")

    async def test_boot_exception_does_not_kill_run(self) -> None:
        """启动阶段抛异常，run() 也要守住并进入 ERROR，而不是直接退出。"""
        with tempfile.TemporaryDirectory() as tmp:
            svc = _service(tmp)
            calls = {"boot": 0, "shutdown": 0}

            async def boom() -> None:
                calls["boot"] += 1
                raise RuntimeError("ota 炸了")

            async def fake_shutdown() -> None:
                calls["shutdown"] += 1
                svc._stopped = True

            svc._boot = boom  # type: ignore[method-assign]
            svc.shutdown = fake_shutdown  # type: ignore[method-assign]

            task = asyncio.create_task(svc.run())
            await asyncio.sleep(0.8)

            self.assertIs(svc.state, State.ERROR, "启动出错应落到 ERROR")
            self.assertFalse(task.done(), "run() 不该因为启动出错就退出")
            self.assertEqual(calls["shutdown"], 0)

            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):
                pass

    async def test_error_without_retry_gets_rebooted(self) -> None:
        """ERROR 且没有重连/绑定在跑时，守望循环会隔一阵重跑 _boot。"""
        with tempfile.TemporaryDirectory() as tmp:
            svc = _service(tmp)
            calls = {"boot": 0}

            async def boot() -> None:
                calls["boot"] += 1
                svc._set_state(State.ERROR, "连不上")

            async def fake_shutdown() -> None:
                svc._stopped = True

            svc._boot = boot  # type: ignore[method-assign]
            svc.shutdown = fake_shutdown  # type: ignore[method-assign]
            svc._boot_retry_at = 0.0  # 立刻允许重试

            task = asyncio.create_task(svc.run())
            await asyncio.sleep(1.5)

            self.assertGreaterEqual(calls["boot"], 2, "应该已经自动重试过 _boot")

            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):
                pass


if __name__ == "__main__":
    unittest.main()
