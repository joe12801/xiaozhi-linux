"""系统能力：把 Linux 上能干的活包成函数，给 MCP 工具层用。

Android 上这些事靠 ``AudioManager`` / ``BatteryManager`` / ``PackageManager`` /
``Settings`` 之类的系统服务。Linux 上没有统一接口，所以每一项都做成
「试几种方式，都不行就老实说不行」——**绝不能谎报成功**。

这是 Android 版 v1.1.0 修过的教训：音乐播放以前只要「有歌在播」就报成功，
实际可能是上一首还在放。现在每个操作都要能验证。
"""

from __future__ import annotations

import datetime as _dt
import os
import platform
import re
import shutil
import subprocess
import time
from pathlib import Path

from . import log

_LOG = log.get("sys")

_TIMEOUT = 8


def _run(cmd: list[str], timeout: int = _TIMEOUT) -> tuple[int, str, str]:
    """跑一条命令，返回 (返回码, stdout, stderr)。找不到命令返回 (-1, '', 'not found')。"""
    try:
        r = subprocess.run(cmd, capture_output=True, timeout=timeout, check=False)
        return (
            r.returncode,
            r.stdout.decode("utf-8", "replace").strip(),
            r.stderr.decode("utf-8", "replace").strip(),
        )
    except FileNotFoundError:
        return -1, "", "not found"
    except subprocess.TimeoutExpired:
        return -2, "", "timeout"
    except Exception as exc:
        return -3, "", str(exc)


def _which(name: str) -> bool:
    return shutil.which(name) is not None


# ------------------------------------------------------------------ 音量

# ALSA 上放音量的控件名各家不一样：声卡/板子不同，可能是 Master / Speaker / PCM /
# Headphone。这台随身 WiFi 刷的 Armbian 就只有 Speaker，写死 Master 必然调不动。
_PLAYBACK_CONTROLS = ("Master", "Speaker", "PCM", "Headphone", "Digital", "DAC")


def _alsa_card_args(card: str) -> list[str]:
    """``amixer`` 的选卡参数。``card`` 可以是 ``1`` / ``hw:1`` / ``plughw:1,0``。"""
    c = (card or "").strip()
    if not c:
        return []
    for prefix in ("plughw:", "hw:", "sysdefault:"):
        if c.startswith(prefix):
            c = c[len(prefix) :]
            break
    c = c.split(",", 1)[0].strip()
    return ["-c", c] if c.isdigit() else []


def _alsa_playback_control(card: str = "") -> str:
    """找出这张卡上真正能调放音量的控件名。找不到返回空串。"""
    if not _which("amixer"):
        return ""
    code, out, _ = _run(["amixer", *_alsa_card_args(card), "scontrols"])
    if code != 0:
        return ""
    names = re.findall(r"Simple mixer control '([^']+)'", out)
    for want in _PLAYBACK_CONTROLS:
        if want in names:
            return want
    # 名字不在候选里：有 pvolume 能力（能调放音量）的第一个也行
    for n in names:
        c2, o2, _ = _run(["amixer", *_alsa_card_args(card), "sget", n])
        if c2 == 0 and "pvolume" in o2:
            return n
    return ""


def _pulse_ok() -> bool:
    """pactl 装了不代表能用：这台设备上 PulseAudio 被屏蔽了，调用会直接失败。"""
    if not _which("pactl"):
        return False
    code, _, _ = _run(["pactl", "info"], timeout=3)
    return code == 0


def _alsa_get(card: str, control: str) -> int | None:
    """读 ALSA 放音量百分比。读不到返回 None。"""
    code, out, _ = _run(["amixer", *_alsa_card_args(card), "sget", control])
    if code != 0:
        return None
    m = re.search(r"\[(\d+)%\]", out)
    return int(m.group(1)) if m else None


def _alsa_set(card: str, control: str, value: str) -> bool:
    code, _, err = _run(["amixer", *_alsa_card_args(card), "sset", control, value])
    if code != 0:
        _LOG.warning("amixer sset %s %s 失败: %s", control, value, err)
        return False
    return True


def _alsa_persist() -> None:
    """把音量落盘，重启后还在。没权限就算了，不影响本次生效。"""
    if not _which("alsactl"):
        return
    _run(["alsactl", "store"], timeout=5)


def get_volume(card: str = "") -> str:
    """读当前音量百分比。"""
    if _pulse_ok():
        code, out, _ = _run(["pactl", "get-sink-volume", "@DEFAULT_SINK@"])
        if code == 0:
            m = re.search(r"(\d+)%", out)
            if m:
                return f"当前音量 {m.group(1)}%"
    ctl = _alsa_playback_control(card)
    if ctl:
        got = _alsa_get(card, ctl)
        if got is not None:
            return f"当前音量 {got}%"
    return "读不到音量：这张声卡上没有能调的放音控件"


def set_volume(percent: int, card: str = "") -> str:
    """把音量设成绝对值。``card`` 留空用默认卡；``plughw:1,0`` 这种也认。"""
    percent = max(0, min(100, int(percent)))
    if _pulse_ok():
        code, _, err = _run(["pactl", "set-sink-volume", "@DEFAULT_SINK@", f"{percent}%"])
        if code == 0:
            return f"音量调到 {percent}%"
        _LOG.warning("pactl 调音量失败: %s", err)
    ctl = _alsa_playback_control(card)
    if ctl and _alsa_set(card, ctl, f"{percent}%"):
        _alsa_persist()
        return f"音量调到 {percent}%"
    return "调不了音量：这张声卡上没有能调的放音控件"


def volume_step(action: str, card: str = "") -> str:
    """up / down / max / min / mute / unmute。

    步进按「读当前值再算」做，不用 ``amixer sset 10%+``：后者在某些驱动上
    是按 dB 换算的，跟界面上的百分比对不上，用户会觉得「怎么只变了一点」。
    """
    action = action.strip().lower()
    if action == "max":
        return set_volume(100, card)
    if action == "min":
        return set_volume(0, card)

    if action in ("mute", "unmute"):
        on = action == "mute"
        if _pulse_ok():
            code, _, _ = _run(
                ["pactl", "set-sink-mute", "@DEFAULT_SINK@", "1" if on else "0"]
            )
            if code == 0:
                return "已静音" if on else "已取消静音"
        ctl = _alsa_playback_control(card)
        if ctl and _alsa_set(card, ctl, "mute" if on else "unmute"):
            _alsa_persist()
            return "已静音" if on else "已取消静音"
        return "静音不了：这张声卡上没有能调的放音控件"

    if action not in ("up", "down"):
        return f"不认得「{action}」，可用：up / down / max / min / mute / unmute"

    step = 10
    cur: int | None = None
    if _pulse_ok():
        code, out, _ = _run(["pactl", "get-sink-volume", "@DEFAULT_SINK@"])
        if code == 0:
            m = re.search(r"(\d+)%", out)
            cur = int(m.group(1)) if m else None
    if cur is None:
        ctl = _alsa_playback_control(card)
        cur = _alsa_get(card, ctl) if ctl else None
    if cur is None:
        return "调不了音量：读不到当前值"

    target = max(0, min(100, cur + step if action == "up" else cur - step))
    if target == cur:
        return f"已经是{'最大' if action == 'up' else '最小'}了，音量 {cur}%"
    word = "调大" if action == "up" else "调小"
    return set_volume(target, card).replace("音量调到", f"音量{word}到")


# ------------------------------------------------------------------ 亮度


def get_brightness() -> str | None:
    """读背光亮度百分比。没有背光（台式机、容器）返回 None。"""
    for p in sorted(Path("/sys/class/backlight").glob("*/brightness")):
        maxp = p.parent / "max_brightness"
        try:
            cur = int(p.read_text().strip())
            top = int(maxp.read_text().strip()) if maxp.exists() else 0
            if top > 0:
                return f"{cur * 100 // top}%"
        except Exception:
            continue
    return None


def set_brightness(percent: int) -> str:
    percent = max(1, min(100, int(percent)))
    # 优先 brightnessctl（不需要 root）
    if _which("brightnessctl"):
        code, _, err = _run(["brightnessctl", "set", f"{percent}%"])
        if code == 0:
            return f"屏幕亮度调到 {percent}%"
        _LOG.warning("brightnessctl 失败: %s", err)
    # 退回直接写 sysfs（多数发行版要 root）
    for p in sorted(Path("/sys/class/backlight").glob("*/brightness")):
        maxp = p.parent / "max_brightness"
        try:
            top = int(maxp.read_text().strip()) if maxp.exists() else 100
            p.write_text(str(max(1, top * percent // 100)))
            return f"屏幕亮度调到 {percent}%"
        except PermissionError:
            return (
                "调不了亮度：没有写 /sys/class/backlight 的权限。"
                "装个 brightnessctl，或者给当前用户加 udev 规则。"
            )
        except Exception as exc:
            _LOG.warning("写 sysfs 亮度失败: %s", exc)
    return "这台机器没有可调的背光（台式机或容器）"


# ------------------------------------------------------------------ 电源


def battery() -> str:
    """读电池。台式机 / 容器没有电池，会如实说。"""
    for p in sorted(Path("/sys/class/power_supply").glob("BAT*")):
        try:
            cap = (p / "capacity").read_text().strip()
            status = (p / "status").read_text().strip()
            zh = {
                "Charging": "充电中",
                "Discharging": "放电中",
                "Full": "已充满",
                "Not charging": "没在充电",
            }.get(status, status)
            return f"电量 {cap}%，{zh}"
        except Exception:
            continue
    if _which("upower"):
        code, out, _ = _run(["upower", "-i", "/org/freedesktop/UPower/devices/battery_BAT0"])
        if code == 0:
            pct = re.search(r"percentage:\s+(\d+%)", out)
            state = re.search(r"state:\s+(\S+)", out)
            if pct:
                return f"电量 {pct.group(1)}" + (f"，{state.group(1)}" if state else "")
    return "这台机器没有电池（台式机或容器），插着电"


def now_text() -> str:
    """当前日期时间，中文格式。"""
    now = _dt.datetime.now()
    week = "一二三四五六日"[now.weekday()]
    return f"{now.year}年{now.month}月{now.day}日 星期{week} {now:%H:%M}"


def uptime_text() -> str:
    try:
        secs = float(Path("/proc/uptime").read_text().split()[0])
    except Exception:
        return "读不到开机时长"
    d, rem = divmod(int(secs), 86400)
    h, m = divmod(rem // 60, 60)
    parts = []
    if d:
        parts.append(f"{d} 天")
    if h:
        parts.append(f"{h} 小时")
    parts.append(f"{m} 分钟")
    return " ".join(parts)


def network_text() -> str:
    if _which("nmcli"):
        code, out, _ = _run(["nmcli", "-t", "-f", "ACTIVE,SSID", "dev", "wifi"])
        if code == 0:
            for line in out.splitlines():
                if line.startswith("yes:"):
                    return f"WiFi「{line.split(':', 1)[1]}」"
    if _which("iwgetid"):
        code, out, _ = _run(["iwgetid", "-r"])
        if code == 0 and out:
            return f"WiFi「{out}」"
    # 退回看网卡有没有 IP
    code, out, _ = _run(["ip", "-o", "-4", "addr", "show", "scope", "global"])
    if code == 0 and out:
        first = out.splitlines()[0]
        name = first.split()[1]
        ip = re.search(r"inet (\S+)", first)
        return f"有线/已连接（{name} {ip.group(1) if ip else ''}）".strip()
    return "读不到网络状态"


def hostname() -> str:
    try:
        return platform.node() or "未知主机"
    except Exception:
        return "未知主机"


def device_status(card: str = "") -> str:
    """合成一份设备状态，字段名尽量跟固件对齐。"""
    lines = [
        f"主机：{hostname()}（{platform.system()} {platform.machine()}）",
        f"音量：{get_volume(card)}",
    ]
    b = get_brightness()
    lines.append(f"屏幕亮度：{b or '不可调'}")
    lines.append(f"电量：{battery()}")
    lines.append(f"网络：{network_text()}")
    lines.append(f"开机时长：{uptime_text()}")
    return "\n".join(lines)


# ------------------------------------------------------------------ 应用


def _desktop_files() -> list[Path]:
    dirs = [
        Path.home() / ".local/share/applications",
        Path("/usr/share/applications"),
        Path("/usr/local/share/applications"),
        Path("/var/lib/snapd/desktop/applications"),
    ]
    out: list[Path] = []
    for d in dirs:
        if d.is_dir():
            out.extend(sorted(d.glob("*.desktop")))
    return out


def _parse_desktop(path: Path) -> dict[str, str] | None:
    """只读 [Desktop Entry] 段的 Name / Exec / NoDisplay / Hidden / Type。"""
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return None
    section = ""
    info: dict[str, str] = {}
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("[") and line.endswith("]"):
            section = line[1:-1]
            continue
        if section != "Desktop Entry" or "=" not in line or line.startswith("#"):
            continue
        key, _, val = line.partition("=")
        key = key.strip()
        # 跳过 Name[zh_CN] 这类本地化键，只留裸键
        if "[" in key:
            continue
        info.setdefault(key, val.strip())
    if info.get("Type") not in (None, "Application"):
        return None
    if info.get("NoDisplay", "").lower() == "true" or info.get("Hidden", "").lower() == "true":
        return None
    if not info.get("Exec") or not info.get("Name"):
        return None
    return info


def list_apps(keyword: str = "") -> str:
    """列出已安装的桌面应用。``keyword`` 留空列全部（会截断）。"""
    kw = keyword.strip().lower()
    names: list[str] = []
    seen: set[str] = set()
    for f in _desktop_files():
        info = _parse_desktop(f)
        if not info:
            continue
        name = info["Name"]
        if name in seen:
            continue
        if kw and kw not in name.lower() and kw not in f.stem.lower():
            continue
        seen.add(name)
        names.append(name)
    if not names:
        return f"没找到{'带「' + keyword + '」的' if kw else ''}应用"
    names.sort()
    if len(names) > 40:
        return "、".join(names[:40]) + f" …等 {len(names)} 个"
    return "、".join(names)


def find_app(name: str) -> tuple[str, list[str]] | None:
    """按名字模糊匹配一个应用，返回 (显示名, 命令行)。"""
    want = name.strip().lower()
    if not want:
        return None
    best: tuple[int, str, list[str]] | None = None
    for f in _desktop_files():
        info = _parse_desktop(f)
        if not info:
            continue
        label = info["Name"]
        stem = f.stem.lower()
        # 分数：完全相等 > 前缀 > 包含
        for cand in (label.lower(), stem):
            if cand == want:
                score = 3
            elif cand.startswith(want) or want.startswith(cand):
                score = 2
            elif want in cand or cand in want:
                score = 1
            else:
                continue
            if best is None or score > best[0]:
                cmd = _clean_exec(info["Exec"])
                if cmd:
                    best = (score, label, cmd)
            break
    if best is None:
        return None
    return best[1], best[2]


def _clean_exec(exec_line: str) -> list[str]:
    """去掉 .desktop Exec 里的 %U / %F 之类的占位符。"""
    parts: list[str] = []
    for tok in exec_line.split():
        if tok.startswith("%"):
            continue
        parts.append(tok)
    # 只有可执行文件存在才算数
    if not parts:
        return []
    exe = parts[0]
    if "/" in exe:
        return parts if Path(exe).exists() else []
    return parts if _which(exe) else []


def launch_app(name: str) -> str:
    """打开一个应用。真的起来了才报成功。"""
    want = name.strip()
    if not want:
        return "要打开哪个应用？"

    found = find_app(want)
    if found is None:
        # 也许用户说的就是一条命令
        if _which(want):
            ok, msg = _spawn([want])
            return f"已打开 {want}" if ok else f"打开 {want} 失败：{msg}"
        return f"没找到「{want}」这个应用，用 self.application.list_installed 查一下叫什么"

    label, cmd = found
    ok, msg = _spawn(cmd)
    if ok:
        return f"已打开 {label}"
    return f"打开 {label} 失败：{msg}"


def _spawn(cmd: list[str]) -> tuple[bool, str]:
    """起一个后台进程，并确认它真的活着。"""
    try:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        )
    except Exception as exc:
        return False, str(exc)
    # 起来 0.4 秒还没退出，才算真的跑起来了
    time.sleep(0.4)
    if proc.poll() is not None:
        return False, f"进程立刻退出了（退出码 {proc.returncode}）"
    return True, ""


def stop_app(name: str) -> str:
    """关掉一个应用。"""
    want = name.strip()
    if not want:
        return "要关掉哪个应用？"

    candidates: list[str] = []
    found = find_app(want)
    if found:
        candidates.append(found[1])
    candidates.append(want)
    candidates.append(want.replace(" ", "-").lower())

    for cand in candidates:
        code, _, _ = _run(["pkill", "-f", cand], timeout=5)
        if code == 0:
            return f"已关掉 {found[0] if found else want}"
    return f"没找到正在运行的「{want}」"


def list_windows() -> str:
    """列出当前窗口标题。"""
    if _which("wmctrl"):
        code, out, _ = _run(["wmctrl", "-l"])
        if code == 0:
            titles = [line.split(None, 3)[3] for line in out.splitlines() if len(line.split(None, 3)) >= 4]
            return "、".join(titles) if titles else "当前没有打开的窗口"
    if _which("xdotool"):
        code, out, _ = _run(["xdotool", "search", "--onlyvisible", "--name", "."])
        if code == 0 and out:
            ids = out.split()
            titles = []
            for i in ids[:20]:
                c, t, _ = _run(["xdotool", "getwindowname", i])
                if c == 0 and t:
                    titles.append(t)
            return "、".join(titles) if titles else "当前没有打开的窗口"
    return "读不到窗口列表：没装 wmctrl 或 xdotool"


def active_window() -> str:
    """当前聚焦的窗口标题。读不到就返回空串，调用方自己决定怎么兜。"""
    if _which("xdotool"):
        code, out, _ = _run(["xdotool", "getactivewindow", "getwindowname"])
        if code == 0 and out:
            return out
    if _which("xprop"):
        code, out, _ = _run(["xprop", "-root", "_NET_ACTIVE_WINDOW"])
        # 形如 _NET_ACTIVE_WINDOW(WINDOW): window id # 0x200003
        wid = out.rsplit("#", 1)[-1].strip() if "#" in out else ""
        if code == 0 and wid and wid != "0x0":
            code, name, _ = _run(["xprop", "-id", wid, "_NET_WM_NAME"])
            # 形如 _NET_WM_NAME(UTF8_STRING) = "标题"
            if code == 0 and "=" in name:
                title = name.rsplit("=", 1)[-1].strip().strip('"')
                if title:
                    return title
    return ""


def go_home() -> str:
    """回到桌面：把所有窗口最小化。"""
    if _which("wmctrl"):
        code, _, _ = _run(["wmctrl", "-m"])
        if code == 0:
            _run(["wmctrl", "-k", "on"])
            return "已回到桌面"
    if _which("xdotool"):
        code, _, _ = _run(["xdotool", "key", "super+d"])
        if code == 0:
            return "已回到桌面"
    return "回不了桌面：没装 wmctrl 或 xdotool"


# ------------------------------------------------------------------ 媒体


def media_control(action: str) -> str:
    """控制正在播放的媒体：pause / resume / next / previous。"""
    action = action.strip().lower()
    if _which("playerctl"):
        verb = {
            "pause": "pause",
            "resume": "play",
            "play": "play",
            "next": "next",
            "previous": "previous",
            "prev": "previous",
            "stop": "stop",
        }.get(action)
        if verb:
            code, _, err = _run(["playerctl", verb])
            if code == 0:
                return {
                    "pause": "已暂停",
                    "play": "已继续",
                    "next": "已切到下一首",
                    "previous": "已切到上一首",
                    "stop": "已停止",
                }[verb]
            return f"没有正在播放的媒体（{err[:60]}）"

    # 退回 xdotool 发媒体键
    if _which("xdotool"):
        key = {
            "pause": "XF86AudioPlay",
            "resume": "XF86AudioPlay",
            "play": "XF86AudioPlay",
            "next": "XF86AudioNext",
            "previous": "XF86AudioPrev",
            "prev": "XF86AudioPrev",
            "stop": "XF86AudioStop",
        }.get(action)
        if key:
            code, _, _ = _run(["xdotool", "key", key])
            if code == 0:
                return "已发送媒体键"
    return "控制不了媒体：没装 playerctl 或 xdotool"


def media_now() -> str:
    """当前在放什么。"""
    if _which("playerctl"):
        code, out, _ = _run(["playerctl", "metadata", "--format", "{{artist}} - {{title}}"])
        if code == 0 and out:
            status, _, _ = _run(["playerctl", "status"])
            zh = {"Playing": "正在播放", "Paused": "已暂停"}.get(status, status or "未知状态")
            return f"{zh}：{out}"
        return "现在没有在放东西"
    return "读不到播放状态：没装 playerctl"


# ------------------------------------------------------------------ 网页


def open_web(query: str) -> str:
    """打开网页，或者用浏览器搜一个关键词。"""
    q = query.strip()
    if not q:
        return "要搜什么？"
    if re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", q):
        url = q
    elif re.match(r"^[\w-]+(\.[\w-]+)+(/|$)", q):
        url = f"https://{q}"
    else:
        from urllib.parse import quote_plus

        url = f"https://www.bing.com/search?q={quote_plus(q)}"

    if not _which("xdg-open"):
        return f"打不开网页：没装 xdg-open。地址是 {url}"
    ok, msg = _spawn(["xdg-open", url])
    return f"已在浏览器打开 {url}" if ok else f"打开失败：{msg}"


# ------------------------------------------------------------------ 截图


def screenshot(out_path: Path | None = None) -> tuple[bytes | None, str]:
    """截一张屏，返回 (JPEG 字节, 说明)。"""
    if out_path is None:
        out_path = Path("/tmp/xiaozhi-shot.jpg")
    out_path = Path(out_path)

    # 优先用 Pillow 的 ImageGrab（X11 / Wayland 都能试）
    try:
        from PIL import ImageGrab

        img = ImageGrab.grab()
        import io

        buf = io.BytesIO()
        img.convert("RGB").save(buf, format="JPEG", quality=82)
        return buf.getvalue(), f"截图 {img.width}x{img.height}"
    except Exception as exc:
        _LOG.debug("ImageGrab 截不了: %s", exc)

    for cmd in (
        ["import", "-window", "root", str(out_path)],
        ["scrot", "-o", str(out_path)],
        ["gnome-screenshot", "-f", str(out_path)],
        ["spectacle", "-b", "-n", "-o", str(out_path)],
    ):
        if not _which(cmd[0]):
            continue
        code, _, err = _run(cmd, timeout=15)
        if code == 0 and out_path.exists():
            try:
                return out_path.read_bytes(), f"截图（{cmd[0]}）"
            except Exception as exc:
                return None, f"截图文件读不出来：{exc}"
        _LOG.warning("%s 截图失败: %s", cmd[0], err)

    return None, "截不了屏：没装 Pillow 的 ImageGrab、ImageMagick、scrot、gnome-screenshot 或 spectacle"


def take_photo(out_path: Path | None = None) -> tuple[bytes | None, str]:
    """用摄像头拍一张。"""
    if out_path is None:
        out_path = Path("/tmp/xiaozhi-cam.jpg")
    out_path = Path(out_path)

    if _which("fswebcam"):
        code, _, err = _run(
            ["fswebcam", "--no-banner", "-r", "1280x720", str(out_path)], timeout=20
        )
        if code == 0 and out_path.exists():
            return out_path.read_bytes(), "拍照（fswebcam）"
        _LOG.warning("fswebcam 失败: %s", err)

    if _which("ffmpeg"):
        for dev in ("/dev/video0", "/dev/video1"):
            if not Path(dev).exists():
                continue
            code, _, err = _run(
                ["ffmpeg", "-y", "-f", "video4linux2", "-i", dev, "-frames:v", "1", str(out_path)],
                timeout=20,
            )
            if code == 0 and out_path.exists():
                return out_path.read_bytes(), f"拍照（{dev}）"
        _LOG.warning("ffmpeg 拍照失败: %s", err)

    return None, "拍不了照：没装 fswebcam / ffmpeg，或者没有摄像头（/dev/video*）"


# ------------------------------------------------------------------ 闹钟


def set_alarm(hour: int, minute: int, label: str = "") -> str:
    """设闹钟。Linux 上没有统一闹钟接口，优先 ``at``，否则写一条 systemd 定时器。"""
    hour, minute = int(hour), int(minute)
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        return "时间不对：小时 0-23，分钟 0-59"

    now = _dt.datetime.now()
    target = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
    when = "今天" if target > now else "明天"
    if target <= now:
        target += _dt.timedelta(days=1)
    stamp = target.strftime("%Y-%m-%d %H:%M")

    if _which("at"):
        msg = label.strip() or "小智闹钟"
        try:
            r = subprocess.run(
                ["at", stamp],
                input=f"notify-send '小智闹钟' '{msg}'\n".encode(),
                capture_output=True,
                timeout=10,
                check=False,
            )
            if r.returncode == 0:
                return f"闹钟设好了：{when} {hour:02d}:{minute:02d}" + (f"（{msg}）" if label else "")
            err = r.stderr.decode("utf-8", "replace").strip()
            return f"at 拒绝了：{err[:80]}"
        except Exception as exc:
            return f"设闹钟失败：{exc}"

    # 退回 systemd 用户定时器
    if _which("systemctl"):
        unit = f"xiaozhi-alarm-{target:%Y%m%d-%H%M}"
        service = Path.home() / ".config/systemd/user" / f"{unit}.service"
        timer = Path.home() / ".config/systemd/user" / f"{unit}.timer"
        try:
            service.parent.mkdir(parents=True, exist_ok=True)
            msg = label.strip() or "小智闹钟"
            service.write_text(
                "[Unit]\nDescription=Xiaozhi alarm\n\n[Service]\nType=oneshot\n"
                f"ExecStart=/bin/sh -c \"notify-send '小智闹钟' '{msg}'\"\n",
                encoding="utf-8",
            )
            timer.write_text(
                "[Unit]\nDescription=Xiaozhi alarm timer\n\n[Timer]\n"
                f"OnCalendar={target:%Y-%m-%d %H:%M}:00\n"
                "Persistent=false\n\n[Install]\nWantedBy=timers.target\n",
                encoding="utf-8",
            )
            _run(["systemctl", "--user", "daemon-reload"])
            code, _, err = _run(["systemctl", "--user", "enable", "--now", f"{unit}.timer"])
            if code == 0:
                return f"闹钟设好了：{when} {hour:02d}:{minute:02d}（systemd 定时器）"
            return f"systemd 定时器没起来：{err[:80]}"
        except Exception as exc:
            return f"设闹钟失败：{exc}"

    return "设不了闹钟：没装 at，也没有 systemd"


# ------------------------------------------------------------------ 快递


def query_express(
    code: str, shipper: str, phone_tail: str = "", detail: bool = False,
    ebusiness_id: str = "", app_key: str = "",
) -> str:
    """快递鸟即时查询。账号没配就明说，不编。"""
    code = re.sub(r"\s+", "", code or "")
    shipper = (shipper or "").strip()
    if not code:
        return "查不了：没有运单号。快递接口不支持用手机号反查，必须知道单号。"
    if not shipper:
        return "查不了：得先知道是哪家快递（顺丰/中通/圆通/申通/韵达/极兔/京东/EMS/德邦…）。"
    if not ebusiness_id or not app_key:
        return (
            "查不了：还没配快递鸟账号。"
            "到 kdniao.com 注册（个人认证就有免费额度），把 EBusinessID 和 AppKey "
            "写进配置文件的 express_ebusiness_id / express_app_key。"
        )

    shipper_code = _shipper_code(shipper)
    if not shipper_code:
        return f"不认得「{shipper}」这家快递，支持：顺丰、中通、圆通、申通、韵达、极兔、京东、EMS、德邦、汇通、邮政。"

    import base64
    import hashlib
    import json

    import requests

    param = {"LogisticCode": code, "ShipperCode": shipper_code}
    if phone_tail:
        param["CustomerName"] = phone_tail
    body = {"EBusinessID": ebusiness_id, "RequestType": "1002", "DataType": "2"}
    body["DataSign"] = base64.b64encode(
        hashlib.md5((json.dumps(param, ensure_ascii=False) + app_key).encode()).digest()
    ).decode()
    body["RequestData"] = json.dumps(param, ensure_ascii=False)

    try:
        resp = requests.post(
            "https://api.kdniao.com/Ebusiness/EbusinessOrderHandle.aspx",
            data=body,
            timeout=20,
        )
        data = resp.json()
    except Exception as exc:
        return f"查快递失败：{exc}"

    if not data.get("Success"):
        return f"查不到：{data.get('Reason') or '接口没给原因'}"

    traces = data.get("Traces") or []
    if not traces:
        return "查到了单号，但还没有物流轨迹。"

    if detail:
        lines = [f"{t.get('AcceptTime', '')} {t.get('AcceptStation', '')}" for t in traces]
        return f"{shipper} {code} 的轨迹：\n" + "\n".join(lines)
    last = traces[-1]
    return f"{shipper} {code}：{last.get('AcceptTime', '')} {last.get('AcceptStation', '')}"


_SHIPPERS = {
    "顺丰": "SF", "sf": "SF", "shunfeng": "SF",
    "中通": "ZTO", "zto": "ZTO",
    "圆通": "YTO", "yto": "YTO",
    "申通": "STO", "sto": "STO",
    "韵达": "YD", "yd": "YD",
    "极兔": "JTSD", "jtsd": "JTSD",
    "京东": "JD", "jd": "JD",
    "ems": "EMS", "邮政": "EMS", "中国邮政": "EMS",
    "德邦": "DPK", "dpk": "DPK",
    "汇通": "HTKY", "百世": "HTKY",
    "天天": "HHTT",
}


def _shipper_code(name: str) -> str:
    return _SHIPPERS.get(name.strip().lower(), "") or _SHIPPERS.get(name.strip(), "")
