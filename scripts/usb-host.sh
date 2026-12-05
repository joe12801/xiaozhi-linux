#!/usr/bin/env bash
# 随身 WiFi（MSM8916 / OpenStick Debian）USB host 模式切换
#
# 背景：棒子的 USB 口默认是 gadget（从）模式，只能当网卡被电脑认。
#       要接 USB 声卡必须切成 host（主）模式。
#
# ⚠️ 切完 USB 上的 SSH 会立刻断 —— 务必先配好 WiFi SSH 再切。
#
# 用法：
#   sudo bash usb-host.sh enable    # 切 host（接声卡）
#   sudo bash usb-host.sh disable   # 切回 gadget（USB 上网/SSH）
#   sudo bash usb-host.sh status    # 看当前模式
#   sudo bash usb-host.sh auto      # 装成开机自动 host

set -uo pipefail
ROLE_PATH="/sys/kernel/debug/usb/ci_hdrc.0/role"
ACTION="${1:-status}"

say()  { printf '\n\033[1;36m== %s\033[0m\n' "$*"; }
ok()   { printf '  \033[32m✓\033[0m %s\n' "$*"; }
warn() { printf '  \033[33m!\033[0m %s\n' "$*"; }
die()  { printf '  \033[31m✗\033[0m %s\n' "$*"; exit 1; }

# 高通 410 平台是 ci_hdrc，有些内核版本路径不同，挨个找
find_role() {
  for p in "$ROLE_PATH" \
           /sys/kernel/debug/usb/ci_hdrc.0/role \
           /sys/kernel/debug/usb/dwc3/role \
           /sys/class/udc/*/device/role; do
    [ -w "$p" ] && { echo "$p"; return 0; }
  done
  return 1
}

ROLE="$(find_role)" || die "找不到 USB role 节点。
  先挂 debugfs：mount -t debugfs none /sys/kernel/debug
  仍找不到说明这颗芯片/内核不支持切换，或不是高通 410 平台。"

case "$ACTION" in
  enable|host)
    say "切到 host 模式"
    warn "USB 上的 SSH 会立刻断开 —— 确认 WiFi SSH 可用再继续"
    echo "$ROLE" > "$ROLE_PATH" 2>/dev/null || echo host > "$ROLE"
    sleep 2
    ok "已切 host（当前: $(cat "$ROLE" 2>/dev/null || echo 未知)）"
    echo
    echo "  上电顺序很重要：先给 USB hub 通电 → hub 插棒子 → 声卡插 hub"
    echo "  棒子的 USB 口供电极弱，声卡必须走带独立供电的 hub。"
    echo
    echo "  验证声卡认到了："
    echo "    lsusb | grep -i audio"
    echo "    arecord -l && aplay -l"
    echo "    dmesg | tail -20    # 没反应八成是缺 snd-usb-audio 模块"
    ;;

  disable|gadget)
    say "切回 gadget 模式"
    echo "$ROLE" > "$ROLE_PATH" 2>/dev/null || echo gadget > "$ROLE"
    sleep 2
    ok "已切 gadget（当前: $(cat "$ROLE" 2>/dev/null || echo 未知)）"
    ;;

  auto)
    say "装开机自动 host"
    UNIT=/etc/systemd/system/usb-host.service
    cat > "$UNIT" <<EOF
[Unit]
Description=Switch USB to host mode (for USB sound card)
DefaultDependencies=no
After=local-fs.target
Before=network.target

[Service]
Type=oneshot
RemainAfterExit=yes
ExecStart=/bin/sh -c 'mountpoint -q /sys/kernel/debug || mount -t debugfs none /sys/kernel/debug; echo host > $ROLE'
ExecStop=/bin/sh -c 'echo gadget > $ROLE'

[Install]
WantedBy=sysinit.target
EOF
    systemctl daemon-reload
    systemctl enable usb-host.service >/dev/null 2>&1 && ok "已装 $UNIT（开机自动 host）"
    echo
    echo "  ⚠️ 装了这个之后 USB 上网/USB SSH 就没有了，只能走 WiFi。"
    echo "  撤销：systemctl disable --now usb-host.service && rm $UNIT"
    ;;

  status|*)
    say "当前 USB 模式"
    CUR="$(cat "$ROLE" 2>/dev/null || echo 读不到)"
    echo "  节点: $ROLE"
    echo "  模式: $CUR"
    echo
    case "$CUR" in
      *host*)   ok "host 模式 —— 可以接 USB 声卡" ;;
      *gadget*) warn "gadget 模式 —— 只能当网卡，接不了声卡（跑 sudo bash $0 enable）" ;;
      *)        warn "模式未知" ;;
    esac
    echo
    echo "  声卡状态:"
    if [ -d /dev/snd ]; then
      ok "/dev/snd 存在"
      command -v arecord >/dev/null && { arecord -l 2>/dev/null | grep -E '^card' | sed 's/^/    /' || echo "    无采集设备"; }
    else
      warn "/dev/snd 不存在 —— 声卡没被识别"
    fi
    ;;
esac
