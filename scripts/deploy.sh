#!/usr/bin/env bash
# xiaozhi-linux 部署脚本 —— 面向 512MB 的 MSM8916 随身 WiFi（Debian 12 / aarch64）
#
# 用法：
#   bash deploy.sh              # 装依赖 + 写配置 + 自检
#   bash deploy.sh --no-config  # 只装依赖，不动配置
#
# 设计约束：
#   * 绝不装 pulseaudio（512MB 上它自己吃二三十兆）
#   * 音频走 ALSA 的 arecord/aplay，USB 声卡不是 card 0 时自动探测并写进配置
#   * 内存紧张时自动关掉打断监听（省约 20MB）

set -uo pipefail

REPO_URL="https://github.com/joe12801/xiaozhi-linux.git"
INSTALL_DIR="${INSTALL_DIR:-$HOME/xiaozhi-linux}"
CONFIG_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/xiaozhi"
CONFIG_FILE="$CONFIG_DIR/config.json"
WRITE_CONFIG=1
[ "${1:-}" = "--no-config" ] && WRITE_CONFIG=0

say()  { printf '\n\033[1;36m== %s\033[0m\n' "$*"; }
ok()   { printf '  \033[32m✓\033[0m %s\n' "$*"; }
warn() { printf '  \033[33m!\033[0m %s\n' "$*"; }
die()  { printf '  \033[31m✗\033[0m %s\n' "$*"; exit 1; }

# ───────────────────────── 0. 环境预检 ─────────────────────────
say "0. 环境预检"
ARCH="$(uname -m)"
GLIBC="$(ldd --version 2>&1 | head -1 | grep -oE '[0-9]+\.[0-9]+$' || echo 0)"
MEM_MB="$(awk '/MemTotal/{printf "%d", $2/1024}' /proc/meminfo)"
echo "  架构: $ARCH   glibc: $GLIBC   内存: ${MEM_MB}MB   Python: $(python3 -V 2>&1 | cut -d' ' -f2)"

case "$ARCH" in
  aarch64|arm64) ok "64 位 ARM，sherpa-onnx 有现成 wheel" ;;
  armv7l|armv7)  warn "32 位 ARM：sherpa-onnx 的 armv7l wheel 要求 glibc ≥ 2.35"
                 awk -v g="$GLIBC" 'BEGIN{exit !(g+0 < 2.35)}' && \
                   die "glibc $GLIBC 太旧，armv7l wheel 装不上。升级到 Debian 12 / Ubuntu 22.04+"
                 ok "glibc 满足 armv7l wheel 要求" ;;
  x86_64)        ok "x86_64，wheel 齐全" ;;
  *)             die "未知架构 $ARCH" ;;
esac

[ "$(id -u)" = "0" ] || warn "不是 root，apt 可能要 sudo"

# ───────────────────────── 1. 系统包 ─────────────────────────
say "1. 系统包（不装 pulseaudio）"
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq 2>/dev/null || warn "apt update 失败，继续尝试安装"
apt-get install -y -qq --no-install-recommends \
    python3 python3-pip python3-venv \
    python3-numpy python3-pil \
    alsa-utils libopus0 \
    git ca-certificates curl \
    xdg-utils 2>&1 | tail -3
ok "系统包装好"

# ───────────────────────── 2. 代码 ─────────────────────────
say "2. 拉取项目"
if [ -d "$INSTALL_DIR/.git" ]; then
  git -C "$INSTALL_DIR" pull -q --ff-only && ok "已更新到最新" || warn "git pull 跳过（本地有改动？）"
else
  git clone -q --depth 1 "$REPO_URL" "$INSTALL_DIR" && ok "克隆到 $INSTALL_DIR" \
    || die "克隆失败，检查网络"
fi

# ───────────────────────── 3. Python 依赖 ─────────────────────────
say "3. Python 依赖"
# Debian 12+ 的 PEP 668 会拦系统级 pip，用 venv 最稳
if [ ! -d "$INSTALL_DIR/.venv" ]; then
  python3 -m venv --system-site-packages "$INSTALL_DIR/.venv" \
    && ok "venv 建好（复用系统的 numpy/Pillow，省磁盘）" \
    || die "venv 建不起来，装 python3-venv"
fi
"$INSTALL_DIR/.venv/bin/pip" install -q --upgrade pip 2>&1 | tail -1
# numpy / Pillow 走系统包（--system-site-packages 已可见），只装这三个
"$INSTALL_DIR/.venv/bin/pip" install -q websockets sherpa-onnx requests 2>&1 | tail -3
"$INSTALL_DIR/.venv/bin/python" -c "
import websockets, sherpa_onnx, requests, numpy, PIL
print(f'  websockets {websockets.__version__}')
print(f'  sherpa_onnx {sherpa_onnx.__version__}')
print(f'  numpy {numpy.__version__}   Pillow {PIL.__version__}')
" || die "依赖校验失败"
ok "Python 依赖就绪"

# ───────────────────────── 4. 声卡探测 ─────────────────────────
say "4. 声卡探测"
CARD=""
if [ -d /dev/snd ]; then
  ok "/dev/snd 存在"
  if command -v arecord >/dev/null; then
    echo "  --- 采集设备 ---"
    arecord -l 2>/dev/null | grep -E "^card" | sed 's/^/    /' || echo "    （无）"
    echo "  --- 播放设备 ---"
    aplay -l 2>/dev/null | grep -E "^card" | sed 's/^/    /' || echo "    （无）"
    # 优先挑 USB 声卡（板载通常没有，或排在后面）
    USB_CARD="$(arecord -l 2>/dev/null | grep -iE 'usb|device' | grep -oE '^card [0-9]+' | head -1 | grep -oE '[0-9]+')"
    CARD="${USB_CARD:-$(arecord -l 2>/dev/null | grep -oE '^card [0-9]+' | head -1 | grep -oE '[0-9]+')}"
  fi
else
  warn "/dev/snd 不存在 —— 声卡没被识别"
  echo "    排查：dmesg | grep -i usb   看 USB 声卡有没有被认到"
  echo "    USB 声卡需要 host 模式：echo host > /sys/kernel/debug/usb/ci_hdrc.0/role"
  echo "    且必须用带独立供电的 USB hub，棒子的 USB 口带不动"
fi

if [ -n "$CARD" ]; then
  ok "选定声卡 card $CARD"
  # 用 plughw 而不是 hw：很多廉价 USB 声卡（如 C-Media 08bb:2902）播放只支持
  # 双声道、采集固定 44.1k。hw: 直通会直接报 "Channels count non available"，
  # plughw 让 ALSA 插件自动做声道/采样率转换，后端就能一直按单声道 16k/24k 走。
  IN_DEV="plughw:$CARD,0"
  OUT_DEV="plughw:$CARD,0"
else
  warn "没有可用声卡，配置留空（会跑 null 后端）"
  IN_DEV=""
  OUT_DEV=""
fi

# ───────────────────────── 4.5 排除 PulseAudio 抢占 ─────────────────────────
# 很多发行版自带 pulseaudio，且会被 systemd 用户会话 socket 激活。它一启动就
# 独占 /dev/snd/pcm*，arecord/aplay 全部 "Device or resource busy"。
say "4.5 排除 PulseAudio 抢占声卡"
if command -v pulseaudio >/dev/null || [ -e /etc/systemd/user/pulseaudio.service ]; then
  systemctl --user mask pulseaudio.socket pulseaudio.service 2>/dev/null && \
    ok "已屏蔽当前用户的 pulseaudio（socket + service）"
  systemctl --global mask pulseaudio.socket 2>/dev/null && \
    ok "已全局屏蔽 pulseaudio.socket"
  pkill -x pulseaudio 2>/dev/null && ok "已停掉正在跑的 pulseaudio" || true
  echo "    要用 PulseAudio 后端就别屏蔽，把配置里 audio_backend 改成 pulse 即可"
else
  ok "系统没有 pulseaudio，无需处理"
fi

# ───────────────────────── 4.6 音量 ─────────────────────────
# 踩过的坑：USB 声卡的 Mic 采集增益出厂常是 0%，arecord 能录到数据（底噪 rms≈50）
# 但说话几乎没幅度，唤醒词永远不命中；喇叭音量也可能被静音。
# 注意「能录音」不等于「能唤醒」，部署时必须把这两项拉起来并持久化。
say "4.6 音量"
if [ -n "$CARD" ] && command -v amixer >/dev/null; then
  for ctrl in Speaker Master PCM Headphone; do
    amixer -c "$CARD" sset "$ctrl" 100% unmute >/dev/null 2>&1 && ok "播放音量 $ctrl → 100%" && break
  done
  for ctrl in Mic Capture "Mic Capture"; do
    if amixer -c "$CARD" sset "$ctrl" capture 100% >/dev/null 2>&1; then
      ok "采集增益 $ctrl → 100%"
      break
    fi
  done
  # Auto Gain Control 会跟我们的自适应门限打架，关掉
  amixer -c "$CARD" sset "Auto Gain Control" off >/dev/null 2>&1 && ok "已关闭 Auto Gain Control"
  # 存进 /var/lib/alsa/asound.state，重启后由 alsa-restore 恢复
  alsactl store >/dev/null 2>&1 && ok "音量已持久化（alsactl store）"
  # 采集增益别为了「压回声」降下来：回声误判靠 barge_any_speech=false
  # 和 barge.py 的 HOT_BOOST_DB 解决，降增益只会让真人声唤不醒。
  # 实测 100%→70% 差 7.45dB，用喇叭播放的 TTS 做回环仍能命中，
  # 但真人说话就唤不醒了 —— 验证必须用真人声，不能只用喇叭回环。
  echo "    采集增益保持 100%。若底噪大到老误唤醒，先改 barge_any_speech，"
  echo "    真要降增益最多到 85%，降完务必用真人声验证还能唤醒："
  echo "      amixer -c $CARD sset Mic capture 85% && alsactl store"
else
  warn "跳过（没有声卡或没有 amixer）"
fi

# ───────────────────────── 5. 写配置 ─────────────────────────
if [ "$WRITE_CONFIG" = "1" ]; then
  say "5. 写配置"
  mkdir -p "$CONFIG_DIR"
  [ -f "$CONFIG_FILE" ] && cp "$CONFIG_FILE" "$CONFIG_FILE.bak.$(date +%s)" && ok "旧配置已备份"

  # 内存 < 400MB 就关掉打断监听，省一路线程约 20MB
  if [ "$MEM_MB" -lt 400 ]; then
    BARGE="false"; BARGE_NOTE="内存 ${MEM_MB}MB 偏紧，关掉打断（播报中只能喊唤醒词）"
  else
    BARGE="true";  BARGE_NOTE="内存够，开着人声打断"
  fi

  cat > "$CONFIG_FILE" <<EOF
{
  "audio_backend": "alsa",
  "input_device": "$IN_DEV",
  "output_device": "$OUT_DEV",
  "barge_in": $BARGE,
  "barge_any_speech": false,
  "wake_enabled": true,
  "greet_on_wake": true,
  "listen_timeout_s": 30
}
EOF
  ok "写入 $CONFIG_FILE"
  echo "    $BARGE_NOTE"
  echo "    回声消除：Linux 没有系统级 AEC，喇叭和麦克风贴近时回声会顶穿打断门限，"
  echo "    把播报自己掐掉（尾音丢一两个字）。所以 barge_any_speech 默认 false："
  echo "    打断必须喊唤醒词。实测采集增益别降，降了真人声唤不醒。"
  echo ""
  echo "    ⚠️ 改配置前必须先停服务：Prefs 启动时把配置读进内存，之后任何 set()"
  echo "    （比如 vision_token 落盘）都会把内存快照整份写回文件，"
  echo "    服务运行中在外部改的键会被无声冲掉。"
  echo "    正确顺序：停服务 → 改 config.json → 启动服务。"
  echo ""
  echo "    音乐（可选）：配 music_server_url 指向 MeowMusicServer，"
  echo "    例如 http://192.168.2.221:2233，需要系统里有 ffmpeg。"
fi

# ───────────────────────── 6. 冒烟测试 ─────────────────────────
say "6. 冒烟测试"
cd "$INSTALL_DIR" || die "进不去 $INSTALL_DIR"
export PYTHONPATH="$INSTALL_DIR"

echo "  --- 录音 1 秒（验证声卡真能采）---"
if [ -n "$CARD" ]; then
  # 注意：别用 `timeout` 去强杀 arecord/aplay —— 被 SIGTERM 打断时 USB 声卡的
  # PCM 句柄不会正常释放，内核里会留下一个已死进程的 owner_pid，之后所有
  # 打开都报 busy，只能 unbind/bind USB 设备复位。arecord 用 -d 1 自然结束。
  if arecord -D "$IN_DEV" -f S16_LE -r 16000 -c 1 -t raw -d 1 /tmp/xz-probe.raw 2>/dev/null \
     && [ -s /tmp/xz-probe.raw ]; then
    SZ=$(stat -c%s /tmp/xz-probe.raw)
    ok "采到 ${SZ} 字节（期望 32000）"
  else
    warn "录音失败 —— 声卡可能缺权限或被占用"
    echo "    排查：arecord -D $IN_DEV -f S16_LE -r 16000 -c 1 -d 1 /tmp/t.raw"
    echo "    若报 Device or resource busy：pkill -x pulseaudio；"
    echo "    仍不行就复位 USB：echo 1-1 > /sys/bus/usb/drivers/usb/unbind && \\"
    echo "                        echo 1-1 > /sys/bus/usb/drivers/usb/bind"
  fi
  rm -f /tmp/xz-probe.raw
else
  warn "跳过（没有声卡）"
fi

echo
echo "  --- 单元测试 ---"
if timeout 240 "$INSTALL_DIR/.venv/bin/python" -m unittest discover -s "$INSTALL_DIR/tests" 2>&1 | tail -4; then
  ok "单元测试跑完"
else
  warn "单元测试有失败项（上方有详情）"
fi

echo
echo "  --- 环境自检 ---"
timeout 90 "$INSTALL_DIR/.venv/bin/python" -m xiaozhi_linux --check 2>&1 | grep -vE '^\[?Xz' | tail -25

# ───────────────────────── 7. 收尾 ─────────────────────────
say "7. 完成"
cat <<EOF
  安装目录: $INSTALL_DIR
  配置:     $CONFIG_FILE
  解释器:   $INSTALL_DIR/.venv/bin/python

  启动:
    cd $INSTALL_DIR
    PYTHONPATH=. .venv/bin/python -m xiaozhi_linux

  首次运行会打印 6 位绑定验证码，去 https://xiaozhi.me 绑定设备。

  开机自启（可选）:
    sudo tee /etc/systemd/system/xiaozhi.service >/dev/null <<'UNIT'
[Unit]
Description=xiaozhi voice assistant
After=network-online.target sound.target
Wants=network-online.target

[Service]
Type=simple
User=$USER
WorkingDirectory=$INSTALL_DIR
Environment=PYTHONPATH=$INSTALL_DIR
ExecStart=$INSTALL_DIR/.venv/bin/python -u -m xiaozhi_linux --log-level INFO
Restart=always
RestartSec=5

# 声卡是独占的：非正常退出后残留的 arecord/aplay 会让下次启动抢不到设备。
# 这两行保证重启前一定把声卡交还干净。
ExecStopPost=/bin/sh -c 'pkill -f "arecord|aplay" 2>/dev/null; exit 0'

# 日志固定落盘到 /var/log —— 放 /tmp 的话设备一重启就没了，事后没法查。
StandardOutput=append:/var/log/xiaozhi.log
StandardError=append:/var/log/xiaozhi.log

[Install]
WantedBy=multi-user.target
UNIT
    sudo systemctl enable --now xiaozhi

  查看日志:
    sudo tail -f /var/log/xiaozhi.log
EOF
