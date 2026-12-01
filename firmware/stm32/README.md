# STM32F407 触发 + RK3588 识别链路

摄像头是 **HZF-5M-93（OV5693，5MP，USB UVC）**，这类 UVC 摄像头必须插在能跑 USB 主机和
MJPEG 解码的设备上。STM32F407 没有可用的 UVC 主机方案，也扛不住 5MP MJPEG 解码，
所以链路的正确分工是：

```
HZF-5M-93 ──USB──> RK3588 ──拍图/推理──> UART 921600 ──> STM32F407 ──> LED
                     ▲                                      │
                     └────────── TRIGGER,<seq> ─────────────┘
```

- STM32：按键触发 → 发 `TRIGGER,<seq>` → 等结果（3 s 超时）→ 点灯。
- RK3588：收到触发 → 从 USB 摄像头抓一帧 → 裁中间正方形 → 缩成 64×64 灰度 → 模型推理 → 回 `RESULT`。
- 两边都留了二进制图像帧协议：如果以后换成 DVP 并口摄像头（OV2640 等），把 STM32 切到
  `CAMERA_MODE=1`，图像就在 STM32 端缩好后直接发，3588 不用开摄像头。

目标开发板：**野火 F407 霸天虎 V1**（核心板 F407 Core，STM32F407ZGT6，25 MHz 晶振）。
目标芯片：**STM32F407ZGT6**（LQFP144，1 MB Flash，192 KB RAM = 128 KB SRAM + 64 KB CCM）。
链接脚本 `STM32F407ZGTx_FLASH.ld` 和启动文件、`-DSTM32F407xx` 都按这个型号，不用改。

## 1. 目录

```
firmware/stm32/
├── board/        时钟、LED、按键、XCLK、全部引脚定义（board_pins.h）
├── app/          状态机、串口协议、触发逻辑；DCMI 模式的摄像头与图像处理
├── core/         main、中断、HAL 配置
├── Drivers/      ST HAL + CMSIS（已裁剪，只留用到的模块）
├── tools/        PC 端串口模拟器
├── Makefile
└── STM32F407ZGTx_FLASH.ld
```

换板子改 `board/board_pins.h`；换摄像头传感器改 `app/camera_ov2640.c`（仅 DCMI 模式）。

## 2. 两种工作模式

| 模式 | 摄像头接哪 | 编译 | 说明 |
| --- | --- | --- | --- |
| `TRIGGER_ONLY`（默认） | 3588 的 USB 口 | `make` | STM32 只发触发，3588 拍照推理 |
| `DCMI` | STM32 的 DCMI 并口 | `make CAMERA_MODE=1` | STM32 采 128×128 RGB565，缩成 64×64 灰度后发二进制帧 |

默认模式占 13 KB Flash / 6 KB RAM；DCMI 模式约 19 KB Flash / 46 KB RAM（32 KB 是帧缓存）。

## 3. 接线

### 3.1 摄像头（默认模式）

HZF-5M-93 直接插 RK3588 的 USB3/USB2 口，5V 由 USB 供电，不需要接 STM32。
在 3588 上确认设备：`ls -l /dev/video*`，然后：

```bash
python edge/rk3588/serial_bridge.py --port /dev/ttyS3 --camera 0 --fake cup
```

### 3.2 STM32 ↔ RK3588 串口

| STM32F407 | RK3588 | 说明 |
| --- | --- | --- |
| PA9 (USART1_TX) | 对应 UART 的 RX | 3.3V TTL，交叉连接 |
| PA10 (USART1_RX) | 对应 UART 的 TX | 3.3V TTL，交叉连接 |
| GND | GND | **必须共地**，否则偶发丢包 |

默认 921600 8N1；改波特率只改 `LINK_UART_BAUD`，两侧要一致。3588 若是 RS232/RS485 电平，
中间要加电平转换。调试日志可选：USART3（PB10/PB11，115200），把 `BOARD_LOG_ENABLE` 改成 `1`。

霸天虎底板上 CH340 的 USB 转串口默认就并在 USART1（PA9/PA10）上，所以也可以直接把板上
`USB转串口` 那个 Mini USB 口插到 3588 的 USB，3588 上会多出 `/dev/ttyUSB0`，连线更省事；
CH340 跑 921600 偶发不稳时把两侧降到 460800。

### 3.3 板载外设（野火霸天虎 V1）

| 功能 | 引脚 | 有效电平 |
| --- | --- | --- |
| LED0（结果灯） | PF6（RGB 红灯） | 低电平亮 |
| LED1（心跳） | PF7（RGB 绿灯） | 低电平亮 |
| 按键（触发） | PA0（KEY1） | 按下为高 |

LED0：常亮 = 杯子；慢闪 500 ms = 瓶子；熄灭 = 空工位；快闪 100 ms = 采集/通信错误。

霸天虎的 RGB 灯是共阳接 3.3V，PF6/PF7/PF8 分别对应红/绿/蓝，所以固件里
`BOARD_LED_ACTIVE_LOW=1`；蓝色 PF8 没用到，想加第三种状态可以直接加。
KEY1（PA0）带外部下拉和硬件消抖，按下为高，`BOARD_KEY_ACTIVE_HIGH=1`。
换底板时只改 `board/board_pins.h` 里的 `BOARD_LED_*` / `BOARD_KEY_*`，逻辑不用动。

### 3.4 可选：DCMI 并口摄像头（OV2640）

仅当 `CAMERA_MODE=1` 时使用。下面的引脚是 OV2640 在正点原子探索者上的接法，霸天虎 V1
的摄像头座引脚不同，用 DCMI 前请按野火原理图改 `board_pins.h`，不要直接照抄：

| OV2640 | STM32F407 | 说明 |
| --- | --- | --- |
| D0 ~ D7 | PC6 ~ PC11（D6/D7 为 PE5/PE6） | AF13 |
| PCLK | PA6 | 上升沿采样 |
| HSYNC | PA4 | 高有效 |
| VSYNC | PB7 | 高有效 |
| SCL / SDA | PB8 / PB9 | SCCB，开漏 + 上拉 |
| XCLK | PA8 | TIM1_CH1 12 MHz（模块自带晶振时置 `CAM_XCLK_FROM_MCU=0`） |
| PWDN / RESET | GND / 3.3V | 模块自带上下拉时可不接 |

## 4. 协议

### 4.1 触发（默认模式，ASCII，换行结尾）

```
STM32 -> 3588:  TRIGGER,42
3588 -> STM32:  RESULT,42,cup,0.92
                ERROR,42,CAPTURE
```

- `seq` 从 1 递增，STM32 只认和当前序号匹配的回包，乱序/过期回包直接丢弃。
- 分数支持 `0.92` 或 `920` 两种写法。
- 启动握手：STM32 发 `HELLO,STM32F407,TRIGGER`、`READY`；`PING` 回 `PONG`。

### 4.2 二进制帧（仅 DCMI 模式）

```
A5 5A | ver(1) | type(1) | seq(2 LE) | len(2 LE) | meta0(2) | meta1(2) | payload(len) | crc16(2 LE)
```

- `type 0x01` 图像：`len=4096`，`meta0=64`，`meta1=64`，payload 为 64×64 灰度。
- `type 0x10` 结果：`label(1) | score(2 LE)`，label `0=empty 1=bottle 2=cup`。
- `type 0x11` 错误：`code(1)`，`1=采集 2=推理 3=超时`。
- CRC16-CCITT（`0x1021`，初值 `0xFFFF`），覆盖 `ver` 到 payload 末尾。

## 5. 构建与烧录

需要 `arm-none-eabi-gcc`（10.x 及以上）和 `make`：

```bash
cd firmware/stm32
make -j4                 # 默认：TRIGGER_ONLY
make -j4 CAMERA_MODE=1   # 可选：DCMI 并口摄像头
# 产物：build/stm32_cam_link.elf / .hex / .bin
```

Windows 下用 MSYS2（`pacman -S make mingw-w64-x86_64-arm-none-eabi-gcc`）或 WSL，
也可以把 `core/ board/ app/` 和 `Drivers/` 加进 STM32CubeIDE 工程编译。

烧录（任选其一）：

```bash
openocd -f interface/stlink.cfg -f target/stm32f4x.cfg \
  -c "program build/stm32_cam_link.elf verify reset exit"
st-flash write build/stm32_cam_link.bin 0x08000000
```

## 6. 联调步骤

1. **只接串口**：上电后 LED1 心跳；串口助手 921600 应看到 `HELLO...` 和 `READY`。
2. **PC 模拟 3588**（不接 3588、不接摄像头）：

   ```bash
   pip install pyserial
   python tools/peer_sim.py --port COM7 --baud 921600 --label cup
   ```

   按 PA0，模拟器打印 `TRIGGER,1` 并回 `RESULT,1,cup,0.92`，LED0 常亮。
   加 `--no-reply` 可验证 3 s 超时 + 快闪恢复。

3. **接 3588 + USB 摄像头**：

   ```bash
   pip install pyserial numpy opencv-python
   python edge/rk3588/serial_bridge.py --port /dev/ttyS3 --camera 0 --fake cup
   ```

   跑通后再去掉 `--fake`，加 `--weights` 用训练好的模型。

4. 看 3588 打印的拍照/推理耗时，与固件日志里的超时余量对照。

## 7. 常见问题

| 现象 | 先查什么 |
| --- | --- |
| 一直等不到结果 | 波特率、TX/RX 是否交叉、是否共地；先用 `peer_sim.py` 验板子 |
| 3588 回 `ERROR,CAPTURE` | `/dev/video0` 是否存在、权限、是否被别的进程占用；`--camera 1` 换个编号 |
| 识别结果老是 empty | 镜头对焦/补光；先用 `--fake` 确认链路，再看 64×64 灰度是否过暗（日志有 mean） |
| 偶发丢包 | 串口线过长/未共地；降到 460800 |
| 按键没反应 | PA0 是否被占用；按下是否为高电平（`BOARD_KEY_ACTIVE_HIGH`） |
| DCMI 模式读不到 ID | 摄像头供电、XCLK 12 MHz、SCL/SDA 上拉；日志会打 `id=0x....` |
| DCMI 采图超时 | PCLK/HSYNC/VSYNC 接线、AF13 是否正确 |
| 灰度图偏色/条纹 | DCMI 模式下调 `image_pipeline.c` 的 `IMG_RGB565_BYTE_SWAP` |

## 8. 资源占用

| 模式 | Flash | RAM |
| --- | --- | --- |
| TRIGGER_ONLY | 13 KB | 6 KB |
| DCMI | 19 KB | 46 KB |

F407ZGT6 有 1 MB Flash / 192 KB RAM，其中 128 KB SRAM 可被 DMA 访问、64 KB 在 CCM。
DMA 不能访问 CCM，DCMI 帧缓存必须留在 SRAM。
