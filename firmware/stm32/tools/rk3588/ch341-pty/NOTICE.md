# CH340 用户态串口桥

`ch341_pty.py` 由 Ives Iure Magalhaes Ancelmo 编写，来源为
`ch341-userspace-pty` 的 `7f5d54d`。该程序沿用 Linux 内核
`drivers/usb/serial/ch341.c` 的芯片初始化逻辑，按 GPL-2.0-only 分发。
完整许可证见 [LICENSE](LICENSE)。 [上游源码](https://github.com/ivesiure/ch341-userspace-pty/tree/7f5d54df0a52f27b744362f85872a4acf56590fa)

内核驱动原作者包括 Frank A Kingswood、Werner Cornelius、Simon Lipp 和 Johan Hovold。

课程实验版本增加了 USB 端口筛选、适配 STM32 一键烧录电路的 DTR/RTS 状态，以及预提交 USB IN 请求。
桥接程序独立运行，经 Linux 伪终端向收图脚本提供串口。
