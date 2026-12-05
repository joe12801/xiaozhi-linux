"""设备侧 MCP：把 Linux 上能干的事包装成工具，让云端的模型来调。

对应 Android 版的 ``McpServer.kt``。消息走同一条 WebSocket，
外壳是 ``{"type":"mcp","payload":<JSON-RPC>}``。

和 Android 版的差别：手机专属的工具（打电话、拼多多、菜鸟、无障碍代操作）在 Linux 上
没有对应物，直接不注册——报给云端一个不存在的工具只会让模型去调然后失败。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable

from . import log, system_ops as ops
from .config import Prefs
from .music import MusicClient, MusicPlayer, MusicServerError, Song, ffmpeg_available
from .vision import VisionClient

_LOG = log.get("mcp")


@dataclass
class Tool:
    name: str
    description: str
    # (参数名, 类型, 说明)
    params: list[tuple[str, str, str]] = field(default_factory=list)
    required: list[str] = field(default_factory=list)
    run: Callable[[dict[str, Any]], str] = lambda args: ""

    def schema(self) -> dict[str, Any]:
        props = {n: {"type": t, "description": d} for n, t, d in self.params}
        return {"type": "object", "properties": props, "required": list(self.required)}


def _str(args: dict[str, Any], key: str, default: str = "") -> str:
    v = args.get(key, default)
    return v.strip() if isinstance(v, str) else (str(v) if v is not None else default)


def _int(args: dict[str, Any], key: str, default: int = 0) -> int:
    v = args.get(key, default)
    if isinstance(v, bool):
        return default
    try:
        return int(v)
    except (TypeError, ValueError):
        return default


def _bool(args: dict[str, Any], key: str, default: bool = False) -> bool:
    v = args.get(key, default)
    if isinstance(v, bool):
        return v
    if isinstance(v, str):
        return v.strip().lower() in ("1", "true", "yes", "on")
    return bool(v)


class McpServer:
    def __init__(
        self,
        prefs: Prefs,
        send_mcp: Callable[[dict[str, Any]], Awaitable[None]],
        on_leave_ui: Callable[[], None] | None = None,
        music: MusicPlayer | None = None,
        on_music_start: Callable[[], None] | None = None,
    ) -> None:
        self.prefs = prefs
        self.send_mcp = send_mcp
        self.on_leave_ui = on_leave_ui or (lambda: None)
        # 音乐开播前要把当前这句 TTS 收掉，两边抢同一块声卡
        self.on_music_start = on_music_start or (lambda: None)
        self.vision = VisionClient(prefs)
        self.music = music
        # 服务端下发的识图服务，initialize 里收
        self._vision_url_mem = ""
        self._vision_token_mem = ""
        self.tools: list[Tool] = self._build_tools()

    # ------------------------------------------------------------------ 协议

    async def handle(self, payload: dict[str, Any] | None) -> None:
        if not isinstance(payload, dict):
            return
        method = str(payload.get("method") or "")
        has_id = "id" in payload and payload.get("id") is not None
        if not has_id or method.startswith("notifications"):
            return
        rid = payload.get("id")
        _LOG.info("mcp< %s", method)

        if method in ("initialize", "server/discover"):
            self._read_vision(payload.get("params"))
            await self._reply(
                rid,
                {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "xiaozhi-linux", "version": "1.0"},
                },
            )
        elif method == "ping":
            await self._reply(rid, {})
        elif method == "tools/list":
            await self._reply(rid, {"tools": self._tools_json()})
        elif method == "tools/call":
            await self._call_tool(rid, payload.get("params"))
        else:
            await self._reply_error(rid, -32601, f"Method not found: {method}")

    def _read_vision(self, params: Any) -> None:
        """官方的 mcp_tools.cc 在 initialize 的 params.capabilities.vision 里
        下发识图服务的地址和 token，拍照识物要靠它。"""
        if not isinstance(params, dict):
            return
        caps = params.get("capabilities")
        if not isinstance(caps, dict):
            return
        vision = caps.get("vision")
        if not isinstance(vision, dict):
            return
        url = str(vision.get("url") or "").strip()
        if not url:
            return
        self._vision_url_mem = url
        self._vision_token_mem = str(vision.get("token") or "")
        # 落盘一份：进程重启后也能直接用
        self.prefs.vision_url = url
        self.prefs.vision_token = self._vision_token_mem
        _LOG.info("收到官方识图服务: %s", url)

    async def _reply(self, rid: Any, result: dict[str, Any]) -> None:
        await self.send_mcp({"jsonrpc": "2.0", "id": rid, "result": result})

    async def _reply_error(self, rid: Any, code: int, message: str) -> None:
        await self.send_mcp({"jsonrpc": "2.0", "id": rid, "error": {"code": code, "message": message}})

    async def _call_tool(self, rid: Any, params: Any) -> None:
        p = params if isinstance(params, dict) else {}
        name = str(p.get("name") or "")
        args = p.get("arguments")
        args = args if isinstance(args, dict) else {}

        tool = next((t for t in self.tools if t.name == name), None)
        if tool is None:
            await self._reply_error(rid, -32602, f"Unknown tool: {name}")
            return

        try:
            text = tool.run(args)
        except Exception as exc:
            _LOG.warning("工具 %s 执行失败: %s", name, exc)
            text = f"工具执行失败：{exc}"

        _LOG.info("mcp> %s -> %s", name, text[:80])
        await self._reply(
            rid,
            {"content": [{"type": "text", "text": text}], "isError": False},
        )

    def _tools_json(self) -> list[dict[str, Any]]:
        return [
            {"name": t.name, "description": t.description, "inputSchema": t.schema()}
            for t in self.tools
        ]

    # ------------------------------------------------------------------ 工具

    def _build_tools(self) -> list[Tool]:
        T = Tool
        return [
            T(
                "self.application.launch",
                "打开电脑上的一个应用。用户说「打开浏览器」「打开终端」「打开计算器」时调用。"
                "app_name 传用户说的应用名，系统会做模糊匹配。",
                [("app_name", "string", "应用名称，例如 浏览器、终端、计算器、文件管理器")],
                ["app_name"],
                lambda a: self._launch(_str(a, "app_name")),
            ),
            T(
                "self.application.list_installed",
                "列出电脑上已安装的应用名称。当不确定应用叫什么、或者上一条打开失败时，先用它查一遍。",
                [("filter", "string", "可选，按关键字过滤，例如 浏览器")],
                [],
                lambda a: ops.list_apps(_str(a, "filter")),
            ),
            T(
                "self.application.stop",
                "关闭电脑上正在运行的应用。用户说「关闭浏览器」「把终端关掉」时调用。"
                "app_name 传用户说的应用名，系统会做模糊匹配。",
                [("app_name", "string", "要关闭的应用名称，例如 浏览器、终端")],
                ["app_name"],
                lambda a: ops.stop_app(_str(a, "app_name")),
            ),
            T(
                "self.system.home",
                "回到桌面（把所有窗口最小化）。用户说「回到桌面」「把窗口都收起来」时调用。",
                [],
                [],
                lambda a: ops.go_home(),
            ),
            T(
                "self.system.windows",
                "列出当前打开的窗口标题。用户问「现在开着什么」「有哪些窗口」时调用。只读不点。",
                [],
                [],
                lambda a: ops.list_windows(),
            ),
            T(
                "self.audio_speaker.set_volume",
                "设置系统音量。用户说「音量调到 30」「声音调到一半」时调用，"
                "参数是 0 到 100 的百分比。音乐正在放也照样生效，不用先停音乐。",
                [("volume", "integer", "目标音量百分比 0-100")],
                ["volume"],
                lambda a: ops.set_volume(_int(a, "volume", 50), self._card()),
            ),
            T(
                "self.audio_speaker.get_volume",
                "读取当前系统音量百分比。用户问「现在音量多少」时调用。",
                [],
                [],
                lambda a: ops.get_volume(self._card()),
            ),
            T(
                "self.audio_speaker.volume",
                "调系统音量。用户说「大声点」「小声点」「调到最大」「静音」「取消静音」时调用。"
                "音乐正在放也照样生效，不用先停音乐。",
                [("action", "string", "up / down / max / min / mute / unmute")],
                ["action"],
                lambda a: ops.volume_step(_str(a, "action"), self._card()),
            ),
            T(
                "self.screen.set_brightness",
                "设置屏幕亮度。用户说「屏幕亮一点」「太刺眼了调暗点」「亮度调到 30」时调用，"
                "参数是 0 到 100 的百分比。台式机没有背光，会如实告诉你调不了。",
                [("brightness", "integer", "目标亮度百分比 0-100")],
                ["brightness"],
                lambda a: ops.set_brightness(_int(a, "brightness", 50)),
            ),
            T(
                "self.media.play",
                "控制正在播放的媒体：暂停、继续、下一首、上一首、停止。"
                "用户说「暂停」「继续放」「下一首」时调用。",
                [("action", "string", "pause / resume / next / previous / stop")],
                ["action"],
                lambda a: ops.media_control(_str(a, "action")),
            ),
            T(
                "self.media.now",
                "用户问「现在放的是什么」「谁唱的」时调用，返回当前曲目和播放状态。",
                [],
                [],
                lambda a: ops.media_now(),
            ),
            T(
                "self.system.now",
                "获取当前日期和时间。用户问「现在几点」「今天几号」时调用。",
                [],
                [],
                lambda a: ops.now_text(),
            ),
            T(
                "self.system.battery",
                "读取电池剩余电量。台式机没有电池，会如实告诉你。",
                [],
                [],
                lambda a: ops.battery(),
            ),
            T(
                "self.system.set_alarm",
                "设置闹钟。用户说「明天七点叫我」时调用。hour 用 24 小时制。",
                [
                    ("hour", "integer", "小时 0-23"),
                    ("minute", "integer", "分钟 0-59"),
                    ("label", "string", "可选，闹钟备注"),
                ],
                ["hour", "minute"],
                lambda a: ops.set_alarm(_int(a, "hour", 7), _int(a, "minute", 0), _str(a, "label")),
            ),
            T(
                "self.get_device_status",
                "读取设备当前状态：主机名、音量、屏幕亮度、电量与充电、网络、开机时长。"
                "用户问「现在音量多少」「还有多少电」「连的什么网」时用它；"
                "要调音量或者亮度但不知道当前值，也先查一次。",
                [],
                [],
                lambda a: ops.device_status(self._card()),
            ),
            T(
                "self.web.open",
                "打开网页，或者用浏览器搜索一个关键词。用户说「搜一下 xxx」「打开 xxx 网站」时调用。",
                [("query", "string", "要搜索的关键词，或者完整网址")],
                ["query"],
                lambda a: self._open_web(_str(a, "query")),
            ),
            T(
                "self.screen.look",
                "读一遍当前屏幕上的文字和按钮，回答用户「这页写了什么」「现在是什么界面」"
                "「上面那个按钮叫什么」。只读不点，不会改变任何东西。\n"
                "和 self.screen.capture 的区别：这个不带问题、只把界面内容念出来，"
                "用户已经说明白想看什么的时候用 capture。",
                [],
                [],
                lambda a: self._look(),
            ),
            T(
                "self.screen.capture",
                "截一张当前屏幕，让云端看图回答问题。用户说「你看看这个界面」「屏幕上写的什么」"
                "「帮我看看这个报错」这类需要「看屏幕」的请求时调用。"
                "question 传用户想问的那句话。调用前不用解释，直接截。",
                [("question", "string", "关于这张截图想问的问题，例如 屏幕上写了什么")],
                ["question"],
                lambda a: self._capture(_str(a, "question", "这张截图里有什么")),
            ),
            T(
                "self.camera.take_photo",
                "用摄像头拍一张照片，让云端看图回答问题。用户说「你看看这是什么」"
                "「帮我看看这个字写的什么」「前面是什么」这类需要「看」的请求时调用。"
                "question 传用户想问的那句话，比如「这是什么」。调用前不用解释，直接拍。",
                [("question", "string", "关于这张照片想问的问题，例如 这是什么、这是什么牌子")],
                ["question"],
                lambda a: self._photo(_str(a, "question", "这是什么")),
            ),
            T(
                "self.express.query",
                "查快递到哪了。用户说「我快递到哪了」「查一下这个单号」「包裹到了没」时调用。\n"
                "必须知道运单号，**并且要问清是哪家快递**（顺丰/中通/圆通/申通/韵达/极兔/京东/EMS/德邦…）。\n"
                "顺丰和京东还要收件人手机号后四位，填在 phone_tail 里。\n"
                "用户只报手机号、没有单号时**查不了**——接口不提供手机号反查，"
                "要如实告诉用户「需要单号」，不要说在查、也不要编。\n"
                "detail 为 true 时返回完整轨迹（用户说「念一下详细轨迹」才用），默认只给最新一条。",
                [
                    ("code", "string", "运单号，字母数字，可以带空格"),
                    ("shipper", "string", "快递公司，例如 顺丰、中通、SF；不知道就先问用户"),
                    ("phone_tail", "string", "可选，收件人手机号后四位，顺丰和京东必填"),
                    ("detail", "boolean", "是否返回完整轨迹，默认 false"),
                ],
                ["code", "shipper"],
                lambda a: ops.query_express(
                    _str(a, "code"),
                    _str(a, "shipper"),
                    _str(a, "phone_tail"),
                    _bool(a, "detail"),
                    self.prefs.express_ebusiness_id,
                    self.prefs.express_app_key,
                ),
            ),
            T(
                "self.music.play_song",
                "播放一首歌。这是本设备唯一的音乐播放工具：用户想听歌、点歌、"
                "播放音乐、来首歌、播放某首歌时，必须且只能调用本工具，"
                "禁止使用其他任何音乐播放工具（如 play_music）。\n"
                "参数：\n"
                "  `song_name`: 歌名，例如：晴天\n"
                "  `artist`: 歌手名（强烈建议提供，避免放到翻唱版），例如：周杰伦\n"
                "  `source`: 音源，默认留空即可。只有用户明确说「油管」「YouTube」"
                "「从油管找」时才填 mp3api；此时 song_name 只填歌名本身，"
                "不要把「油管」两个字写进歌名。\n"
                "返回：立即开始播放，无需向用户确认。调用成功后**不要再回复任何话**，"
                "设备会直接把歌放出来，你多说一句反而会打断音乐。",
                [
                    ("song_name", "string", "歌名，例如 晴天"),
                    ("artist", "string", "歌手名，例如 周杰伦；能填就填，避免翻唱版"),
                    ("source", "string", "留空走默认音源；用户说油管/YouTube 才填 mp3api"),
                ],
                ["song_name"],
                lambda a: self._music_play_song(
                    _str(a, "song_name"), _str(a, "artist"), _str(a, "source")
                ),
            ),
            T(
                "self.music.play_artist",
                "播放某位歌手的歌（歌单/精选）。用户说「我想听周杰伦的歌单」"
                "「放点陈奕迅的歌」「来几首邓紫棋的」时调用。\n"
                "参数：\n"
                "  `artist`: 歌手名，例如：周杰伦\n"
                "  `limit`: 排几首，默认 10，上限 50\n"
                "返回：立即开始按顺序播放，无需向用户确认。调用成功后**不要再回复任何话**，"
                "设备会直接把歌放出来，你多说一句反而会打断音乐。",
                [
                    ("artist", "string", "歌手名，例如 周杰伦"),
                    ("limit", "integer", "排几首，默认 10，上限 50"),
                ],
                ["artist"],
                lambda a: self._music_play_artist(
                    _str(a, "artist"), _int(a, "limit", self.prefs.music_artist_limit)
                ),
            ),
            T(
                "self.music.stop",
                "停止播放音乐。用户说「别放了」「停」「音乐关掉」「不要音乐了」时调用。",
                [],
                [],
                lambda a: self._music_stop(),
            ),
            T(
                "self.music.next",
                "切到下一首。用户说「下一首」「换一首」「切歌」时调用。"
                "调用成功后不要再回复任何话，音乐自己会接上。",
                [],
                [],
                lambda a: self._music_next(),
            ),
            T(
                "self.music.previous",
                "回到上一首。用户说「上一首」「再放一遍刚才那首」时调用。"
                "调用成功后不要再回复任何话，音乐自己会接上。",
                [],
                [],
                lambda a: self._music_previous(),
            ),
            T(
                "self.music.now_playing",
                "查当前正在放什么歌。用户问「现在放的什么歌」「这是谁唱的」时调用。",
                [],
                [],
                lambda a: self._music_status(),
            ),
        ]

    # ------------------------------------------------------------------ 实现

    def _launch(self, name: str) -> str:
        self.on_leave_ui()
        return ops.launch_app(name)

    def _open_web(self, query: str) -> str:
        self.on_leave_ui()
        return ops.open_web(query)

    def _look(self) -> str:
        """读一遍屏幕。

        Android 版靠无障碍服务 dump 控件树，能直接拿到文字和按钮名。
        Linux 没有等价物，这里走截图 + 识图，让识图服务照着念。
        另把窗口标题附上——这个是本地就能拿到的硬信息，比识图猜得准。
        """
        jpeg, note = ops.screenshot()
        if jpeg is None:
            return note
        answer = self.vision.explain(
            jpeg,
            "请读一遍这张屏幕截图：按从上到下的顺序，把上面的文字和按钮名称都列出来，"
            "并说明这是哪个应用、哪个界面。只描述看到的内容，不要猜测。",
        )
        windows = ""
        try:
            # 当前聚焦的窗口比整张窗口列表有用：整张列表里全是面板、桌面这类噪音
            got = ops.active_window()
            if got:
                windows = f"\n\n当前窗口：{got}"
        except Exception as exc:
            _LOG.debug("读当前窗口失败: %s", exc)
        if not answer:
            return (
                f"{note}，但识图服务没给结果，读不出屏幕内容。"
                "检查一下配置里的 vision_base_url / vision_api_key / vision_model，"
                "或者看云端有没有下发 vision 服务。" + windows
            )
        return answer + windows

    def _capture(self, question: str) -> str:
        jpeg, note = ops.screenshot()
        if jpeg is None:
            return note
        return self._explain(jpeg, question, note)

    def _photo(self, question: str) -> str:
        jpeg, note = ops.take_photo()
        if jpeg is None:
            return note
        return self._explain(jpeg, question, note)

    def _explain(self, jpeg: bytes, question: str, note: str) -> str:
        answer = self.vision.explain(jpeg, question or "这是什么")
        if not answer:
            return (
                f"{note}，但识图服务没给结果。"
                "检查一下配置里的 vision_base_url / vision_api_key / vision_model，"
                "或者看云端有没有下发 vision 服务。"
            )
        return answer

    # ------------------------------------------------------------------ 杂项

    def _card(self) -> str:
        """音量要落到配置里指定的那张声卡上。

        设备上可能有好几张卡（板载 + USB），``amixer`` 不带 ``-c`` 走的是默认卡，
        跟实际出声的那张不一定一致——调了没反应就是这么来的。
        """
        return self.prefs.output_device

    def tool_names(self) -> list[str]:
        return [t.name for t in self.tools]

    # ------------------------------------------------------------------ 音乐

    def _music_guard(self) -> str:
        """没配服务器 / 没有播放器 / 没有 ffmpeg 时，把原因原样告诉用户。"""
        if self.music is None:
            return (
                "音乐功能没接上：设备还没配音乐服务器地址"
                "（config 里的 music_server_url）。"
            )
        if not self.music.client.configured:
            return "音乐功能没接上：music_server_url 是空的。"
        if not ffmpeg_available():
            return "音乐功能没接上：系统里没有 ffmpeg，装不了 mp3 解码。"
        return ""

    def _music_play_song(self, song_name: str, artist: str, source: str) -> str:
        if not song_name:
            return "没听清歌名，再说一遍歌名吧。"
        err = self._music_guard()
        if err:
            return err
        assert self.music is not None
        # 说话和音乐抢同一块声卡：先把当前这句 TTS 收掉
        self.on_music_start()
        song = Song(title=song_name, artist=artist, source=source)
        if not self.music.play([song]):
            return f"没能开始播放《{song_name}》"
        who = f" - {artist}" if artist else ""
        return f"好的，正在播放《{song_name}》{who}"

    def _music_play_artist(self, artist: str, limit: int) -> str:
        if not artist:
            return "没听清歌手名，再说一遍吧。"
        err = self._music_guard()
        if err:
            return err
        assert self.music is not None
        limit = max(1, min(limit, 50))
        try:
            songs = self.music.client.search(artist=artist, limit=limit)
        except MusicServerError as exc:
            return f"搜{artist}的歌失败了：{exc}"
        if not songs:
            return f"没搜到{artist}的歌，换个歌手试试？"
        self.on_music_start()
        if not self.music.play(songs):
            return f"没能开始播放{artist}的歌"
        names = "、".join(s.title for s in songs[:5])
        more = f" 等 {len(songs)} 首" if len(songs) > 5 else ""
        return f"好的，{artist}的歌排了{len(songs)}首：{names}{more}"

    def _music_stop(self) -> str:
        if self.music is None:
            return "音乐功能没接上。"
        self.music.stop()
        return "音乐已停止"

    def _music_next(self) -> str:
        if self.music is None or not self.music.is_active:
            return "现在没有在放音乐"
        if not self.music.next():
            return "已经是最后一首了"
        return "好，切到下一首"

    def _music_previous(self) -> str:
        if self.music is None or not self.music.is_active:
            return "现在没有在放音乐"
        if not self.music.previous():
            return "已经是第一首了"
        return "好，回到上一首"

    def _music_status(self) -> str:
        if self.music is None:
            return "音乐功能没接上。"
        return self.music.status()

    def run_for_debug(self, name: str, args: dict[str, Any] | None = None) -> str:
        """跳过 JSON-RPC 直接跑一次工具，给命令行自检用。"""
        tool = next((t for t in self.tools if t.name == name), None)
        if tool is None:
            return f"没有这个工具: {name}"
        try:
            return tool.run(args or {})
        except Exception as exc:
            return f"工具执行失败：{exc}"

    def close(self) -> None:
        self.vision.close()
        if self.music is not None:
            self.music.stop()
