"""命令行入口。

    python -m xiaozhi_linux                 # 起服务
    python -m xiaozhi_linux --check         # 环境自检
    python -m xiaozhi_linux --list-devices  # 列音频设备
    python -m xiaozhi_linux --list-tools    # 列 MCP 工具
    python -m xiaozhi_linux --tool NAME [JSON]   # 直接跑一个工具
    python -m xiaozhi_linux --wake-word 天猫精灵   # 换唤醒词
"""

from __future__ import annotations

import argparse
import asyncio
import json
import signal
import sys

from . import __version__, log
from .config import Prefs

_LOG = log.get("cli")


def _print_event(kind: str, text: str) -> None:
    """把服务事件打到终端。"""
    if kind == "speech":
        print(f"\n🗣  你：{text}", flush=True)
    elif kind == "reply":
        print(f"🤖 小智：{text}", flush=True)
    elif kind == "state":
        print(f"   [{text}]", flush=True)
    elif kind == "bind":
        print(
            f"\n⚠️  设备还没绑定。到 https://xiaozhi.me 输入验证码：{text}\n"
            "   （绑好后这边会自动继续，不用重启）",
            flush=True,
        )
    elif kind == "alert":
        print(f"\n⚠️  {text}", flush=True)
    elif kind == "notify":
        print(f"\n🔔 提醒：{text}", flush=True)
    elif kind == "leave":
        pass


async def _run_service(prefs: Prefs) -> int:
    from .service import AssistantService

    svc = AssistantService(prefs, on_event=_print_event)

    stop = asyncio.Event()
    loop = asyncio.get_running_loop()

    def _request_stop() -> None:
        if not stop.is_set():
            stop.set()

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, _request_stop)
        except NotImplementedError:  # Windows
            pass

    # 键盘交互：回车 = 叫醒 / 开一轮；q = 退出
    async def _stdin_loop() -> None:
        while not stop.is_set():
            try:
                line = await asyncio.to_thread(sys.stdin.readline)
            except Exception:
                return
            if not line:
                return
            cmd = line.strip().lower()
            if cmd in ("q", "quit", "exit"):
                _request_stop()
                return
            if cmd in ("", "w", "wake", "talk"):
                if svc.asleep:
                    await svc.wake_up()
                elif svc.state.name in ("THINKING", "SPEAKING"):
                    await svc.interrupt()
                else:
                    await svc.start_talking("manual")
            elif cmd == "call":
                await svc.start_call()
            elif cmd == "end":
                await svc.end_call()
            elif cmd == "sleep":
                await svc.enter_rest("手动")
            elif cmd == "status":
                print(f"状态: {svc.state.name} / {svc.detail}", flush=True)

    runner = asyncio.create_task(svc.run())
    reader = asyncio.create_task(_stdin_loop())

    print(
        "小智 Linux 助手已启动。\n"
        "  回车      = 叫醒 / 开始说话（正在播报时就是打断）\n"
        "  call      = 接通话（麦克风常驻）\n"
        "  end       = 挂断通话\n"
        "  sleep     = 退出并交还麦克风\n"
        "  status    = 看当前状态\n"
        "  q         = 退出程序\n",
        flush=True,
    )

    await stop.wait()
    print("\n正在退出…", flush=True)
    reader.cancel()
    runner.cancel()
    for t in (reader, runner):
        try:
            await t
        except (asyncio.CancelledError, Exception):
            pass
    return 0


def _check(prefs: Prefs) -> int:
    """环境自检：把该有的东西一样样查一遍，缺什么直接说怎么装。"""
    print(f"小智 Linux 助手 v{__version__}\n")
    ok = True

    print("== 依赖 ==")
    for mod, hint in (
        ("websockets", "pip install websockets"),
        ("numpy", "pip install numpy"),
        ("requests", "pip install requests"),
        ("PIL", "pip install Pillow"),
    ):
        try:
            m = __import__(mod)
            print(f"  ✓ {mod:12s} {getattr(m, '__version__', '')}")
        except ImportError:
            print(f"  ✗ {mod:12s} 缺，{hint}")
            ok = False
    try:
        import sherpa_onnx

        print(f"  ✓ {'sherpa_onnx':12s} {getattr(sherpa_onnx, '__version__', '')}")
    except ImportError:
        print(f"  ✗ {'sherpa_onnx':12s} 缺，pip install sherpa-onnx（没有它唤醒词用不了）")

    print("\n== Opus ==")
    from .opus_codec import OpusUnavailable, available

    if available():
        print("  ✓ libopus 可用")
    else:
        print("  ✗ 找不到 libopus（语音编解码用不了）")
        print("    Debian/Ubuntu: sudo apt install libopus0")
        print("    Alpine: apk add opus   Arch: sudo pacman -S opus")
        ok = False

    print("\n== 音频后端 ==")
    from .audio_backends import list_devices, pick_backend

    backend = pick_backend(prefs.audio_backend, prefs.input_device, prefs.output_device)
    print(f"  当前后端: {backend.name}")
    if backend.name == "null":
        print("  ⚠️  没有可用的声卡，会跑在空跑模式（听不见也录不到，但链路能验证）")
    devs = list_devices()
    if devs["input"] or devs["output"]:
        print(f"  输入设备: {', '.join(devs['input']) or '无'}")
        print(f"  输出设备: {', '.join(devs['output']) or '无'}")

    print("\n== 唤醒词模型 ==")
    from .kws import KwsUnavailable, ensure_model

    try:
        ensure_model(prefs.models_dir / "kws")
        print(f"  ✓ 模型齐全 ({prefs.models_dir / 'kws'})")
    except KwsUnavailable as exc:
        print(f"  ✗ {exc}")
        ok = False

    print("\n== 配置 ==")
    print(f"  配置文件: {prefs.path}")
    print(f"  Device-Id: {prefs.device_id}")
    print(f"  已绑定: {'是' if prefs.activated else '否（首次运行要去 xiaozhi.me 绑）'}")
    print(f"  唤醒词: {prefs.wake_word}")

    print("\n== 网络 ==")
    try:
        import requests

        r = requests.get("https://api.tenclass.net/xiaozhi/ota/", timeout=8)
        print(f"  ✓ 小智服务端可达 (HTTP {r.status_code})")
    except Exception as exc:
        print(f"  ✗ 连不上小智服务端: {type(exc).__name__}")
        ok = False

    print("\n" + ("自检通过，可以直接运行 `python -m xiaozhi_linux`" if ok else "自检有 ✗ 项，按上面提示补齐"))
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="xiaozhi-linux",
        description="把 Linux 机器变成语音助手（phone-ai-assistant 的 Python 移植版）",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("--config", help="配置文件路径（默认 ~/.config/xiaozhi/config.json）")
    parser.add_argument("--models", help="模型目录（默认 <项目>/models）")
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    parser.add_argument("--backend", choices=["auto", "pulse", "alsa", "null"], help="音频后端")
    parser.add_argument("--input-device", help="指定输入设备")
    parser.add_argument("--output-device", help="指定输出设备")

    group = parser.add_mutually_exclusive_group()
    group.add_argument("--check", action="store_true", help="环境自检")
    group.add_argument("--list-devices", action="store_true", help="列出音频设备")
    group.add_argument("--list-tools", action="store_true", help="列出 MCP 工具")
    group.add_argument("--list-wake-words", action="store_true", help="列出预置唤醒词")
    group.add_argument("--tool", nargs="+", metavar=("NAME", "JSON"), help="直接跑一个 MCP 工具")
    group.add_argument("--wake-word", metavar="WORD", help="换唤醒词（中文或带调拼音）")
    group.add_argument("--reset-identity", action="store_true", help="重置设备身份（要重新绑定）")

    args = parser.parse_args(argv)
    log.setup(args.log_level)

    if args.models:
        import os

        os.environ["XIAOZHI_MODELS"] = args.models

    prefs = Prefs(args.config)
    if args.backend:
        prefs.audio_backend = args.backend
    if args.input_device:
        prefs.input_device = args.input_device
    if args.output_device:
        prefs.output_device = args.output_device

    if args.check:
        return _check(prefs)

    if args.list_devices:
        from .audio_backends import list_devices

        devs = list_devices()
        print(f"可用后端: {', '.join(devs['backend']) or '无（只能空跑）'}")
        print(f"\n输入设备:")
        for d in devs["input"] or ["（无）"]:
            print(f"  {d}")
        print(f"\n输出设备:")
        for d in devs["output"] or ["（无）"]:
            print(f"  {d}")
        return 0

    if args.list_tools:
        from .mcp import McpServer

        async def _noop(_p):
            return None

        mcp = McpServer(prefs, _noop)
        print(f"共 {len(mcp.tools)} 个工具:\n")
        for t in mcp.tools:
            req = f"  必填: {', '.join(t.required)}" if t.required else ""
            print(f"  {t.name}{req}")
            print(f"    {t.description.splitlines()[0]}")
        mcp.close()
        return 0

    if args.list_wake_words:
        from .wake_words import PRESETS

        print("预置唤醒词（换词不用重训模型）:\n")
        for p in PRESETS:
            mark = " ← 当前" if p.label == prefs.wake_word else ""
            print(f"  {p.label:8s}  {p.pinyin}{mark}")
        print(f"\n当前: {prefs.wake_word}")
        print("换成预置词:  python -m xiaozhi_linux --wake-word 天猫精灵")
        print("自定义拼音:  python -m xiaozhi_linux --wake-word 't iān m āo j īng l íng'")
        return 0

    if args.wake_word:
        from .kws import KwsUnavailable, ensure_model
        from .wake_words import install

        try:
            ensure_model(prefs.models_dir / "kws")
        except KwsUnavailable as exc:
            print(str(exc), file=sys.stderr)
            return 1
        line = install(prefs.models_dir / "kws", args.wake_word)
        prefs.wake_word = args.wake_word
        print(f"唤醒词已换成「{args.wake_word}」")
        print(f"  喂给模型的拼音: {line}")
        return 0

    if args.reset_identity:
        prefs.reset_identity()
        print("设备身份已重置。下次启动会被当成新设备，要到 xiaozhi.me 重新绑定。")
        return 0

    if args.tool:
        from .mcp import McpServer

        async def _noop(_p):
            return None

        name = args.tool[0]
        raw = args.tool[1] if len(args.tool) > 1 else "{}"
        try:
            tool_args = json.loads(raw)
        except json.JSONDecodeError as exc:
            print(f"参数不是合法 JSON: {exc}", file=sys.stderr)
            return 2
        mcp = McpServer(prefs, _noop)
        print(mcp.run_for_debug(name, tool_args))
        mcp.close()
        return 0

    try:
        return asyncio.run(_run_service(prefs))
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
