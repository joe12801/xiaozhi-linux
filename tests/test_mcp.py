"""MCP 工具层测试。

不联网、不碰真实设备，只验：
- 工具注册表完整、schema 合法；
- JSON-RPC 的收发格式对；
- 工具在能力缺失时**如实说不行**，不谎报成功（这是 Android 版 v1.1.0 的教训）。
"""

from __future__ import annotations

import asyncio
import json
import tempfile
import unittest
from pathlib import Path

from xiaozhi_linux.config import Prefs
from xiaozhi_linux.mcp import McpServer


class McpTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.prefs = Prefs(Path(self.tmp) / "config.json")
        self.sent: list[dict] = []

        async def _send(payload):
            self.sent.append(payload)

        self.mcp = McpServer(self.prefs, _send)

    def tearDown(self):
        self.mcp.close()

    # ------------------------------------------------------------------ 注册表

    def test_tools_registered(self):
        names = self.mcp.tool_names()
        self.assertIn("self.application.launch", names)
        self.assertIn("self.get_device_status", names)
        self.assertIn("self.system.now", names)
        self.assertIn("self.audio_speaker.set_volume", names)
        self.assertIn("self.screen.capture", names)
        self.assertIn("self.screen.look", names)
        self.assertIn("self.camera.take_photo", names)
        self.assertIn("self.express.query", names)

    def test_screen_look_takes_no_args(self):
        """读屏不带问题——带问题的是 capture，两个别混。"""
        tool = next(t for t in self.mcp.tools if t.name == "self.screen.look")
        self.assertEqual(tool.params, [])
        self.assertEqual(tool.required, [])
        self.assertEqual(tool.schema()["properties"], {})

    def test_android_only_tools_are_absent(self):
        """手机专属的工具在 Linux 上不该注册，报上去只会让模型调了然后失败。"""
        names = self.mcp.tool_names()
        for gone in (
            "self.phone.call",
            "self.phone.hangup",
            "self.pdd.orders",
            "self.express.mine",
            "self.screen.task",
            "self.music.play",
        ):
            with self.subTest(gone=gone):
                self.assertNotIn(gone, names)

    def test_schema_shape(self):
        for t in self.mcp.tools:
            with self.subTest(name=t.name):
                s = t.schema()
                self.assertEqual(s["type"], "object")
                self.assertIsInstance(s["properties"], dict)
                self.assertIsInstance(s["required"], list)
                # 必填项必须是声明过的参数
                for r in s["required"]:
                    self.assertIn(r, s["properties"])
                # 每个参数都有类型和说明
                for pname, p in s["properties"].items():
                    self.assertIn("type", p, f"{t.name}.{pname} 缺 type")
                    self.assertIn("description", p, f"{t.name}.{pname} 缺 description")

    def test_tool_names_are_unique(self):
        names = self.mcp.tool_names()
        self.assertEqual(len(names), len(set(names)))

    # ------------------------------------------------------------------ JSON-RPC

    def _run(self, payload):
        asyncio.run(self.mcp.handle(payload))
        return self.sent[-1] if self.sent else None

    def test_initialize(self):
        resp = self._run({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
        self.assertEqual(resp["id"], 1)
        self.assertEqual(resp["result"]["protocolVersion"], "2024-11-05")
        self.assertEqual(resp["result"]["serverInfo"]["name"], "xiaozhi-linux")

    def test_initialize_reads_vision(self):
        self._run(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "capabilities": {"vision": {"url": "https://v.example/x", "token": "tk"}}
                },
            }
        )
        self.assertEqual(self.prefs.vision_url, "https://v.example/x")
        self.assertEqual(self.prefs.vision_token, "tk")

    def test_ping(self):
        resp = self._run({"jsonrpc": "2.0", "id": 2, "method": "ping"})
        self.assertEqual(resp["result"], {})

    def test_tools_list(self):
        resp = self._run({"jsonrpc": "2.0", "id": 3, "method": "tools/list"})
        tools = resp["result"]["tools"]
        self.assertEqual(len(tools), len(self.mcp.tools))
        for t in tools:
            self.assertIn("name", t)
            self.assertIn("description", t)
            self.assertIn("inputSchema", t)

    def test_tools_call(self):
        resp = self._run(
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {"name": "self.system.now", "arguments": {}},
            }
        )
        content = resp["result"]["content"]
        self.assertEqual(content[0]["type"], "text")
        self.assertTrue(content[0]["text"])
        self.assertIs(resp["result"]["isError"], False)

    def test_unknown_tool(self):
        resp = self._run(
            {"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "self.nope"}}
        )
        self.assertIn("error", resp)
        self.assertEqual(resp["error"]["code"], -32602)

    def test_unknown_method(self):
        resp = self._run({"jsonrpc": "2.0", "id": 6, "method": "whatever"})
        self.assertEqual(resp["error"]["code"], -32601)

    def test_notification_is_ignored(self):
        """没有 id 的通知不该回包。"""
        before = len(self.sent)
        asyncio.run(self.mcp.handle({"jsonrpc": "2.0", "method": "notifications/initialized"}))
        self.assertEqual(len(self.sent), before)

    def test_null_payload_is_ignored(self):
        before = len(self.sent)
        asyncio.run(self.mcp.handle(None))
        self.assertEqual(len(self.sent), before)

    def test_reply_is_valid_json(self):
        self._run({"jsonrpc": "2.0", "id": 7, "method": "tools/list"})
        json.dumps(self.sent[-1], ensure_ascii=False)  # 不能抛

    # ------------------------------------------------------------------ 诚实性

    def test_express_without_account_is_honest(self):
        """没配快递鸟账号要明说，不能编一个结果。"""
        text = self.mcp.run_for_debug(
            "self.express.query", {"code": "SF123", "shipper": "顺丰"}
        )
        self.assertIn("快递鸟", text)
        self.assertIn("没配", text)

    def test_express_without_code_is_honest(self):
        text = self.mcp.run_for_debug("self.express.query", {"shipper": "顺丰"})
        self.assertIn("单号", text)

    def test_express_without_shipper_is_honest(self):
        text = self.mcp.run_for_debug("self.express.query", {"code": "SF123"})
        self.assertIn("哪家快递", text)

    def test_express_unknown_shipper(self):
        self.prefs.express_ebusiness_id = "id"
        self.prefs.express_app_key = "key"
        text = self.mcp.run_for_debug(
            "self.express.query", {"code": "X1", "shipper": "火星快递"}
        )
        self.assertIn("不认得", text)

    def test_launch_empty_name(self):
        self.assertIn("哪个应用", self.mcp.run_for_debug("self.application.launch", {}))

    def test_launch_unknown_app_is_honest(self):
        text = self.mcp.run_for_debug(
            "self.application.launch", {"app_name": "这个应用肯定不存在xyz"}
        )
        self.assertIn("没找到", text)

    def test_now_returns_chinese_date(self):
        text = self.mcp.run_for_debug("self.system.now", {})
        self.assertIn("年", text)
        self.assertIn("星期", text)

    def test_device_status_has_fields(self):
        text = self.mcp.run_for_debug("self.get_device_status", {})
        for key in ("主机", "音量", "电量", "网络", "开机时长"):
            with self.subTest(key=key):
                self.assertIn(key, text)

    def test_run_for_debug_unknown_tool(self):
        self.assertIn("没有这个工具", self.mcp.run_for_debug("self.nope"))


if __name__ == "__main__":
    unittest.main()
