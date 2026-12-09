/**
 * app_config.h —— 编译期选择工作模式
 *
 * 默认 TRIGGER_ONLY：摄像头是 USB UVC 模块（HZF-5M-93），必须插在 RK3588 上；
 * STM32 只负责按键触发、串口收发和点灯。
 *
 * 如果以后换成 DVP 并口摄像头（OV2640 等），把 APP_CAMERA_MODE 改成
 * APP_CAMERA_MODE_DCMI，STM32 就会自己采集、缩成 64x64 灰度再发。
 * APP_CAMERA_MODE_USB_UVC 通过 STM32 的 USB HOST 口采集 YUY2。
 * APP_CAMERA_MODE_WIFI_PROBE 通过 USART3 检查板载 ESP8266 的 AT 应答。
 * APP_CAMERA_MODE_WIFI_PREVIEW 在 USB_UVC 基础上提供 Wi-Fi 取景。
 */
#ifndef APP_CONFIG_H
#define APP_CONFIG_H

#define APP_CAMERA_MODE_TRIGGER_ONLY 0
#define APP_CAMERA_MODE_DCMI         1
#define APP_CAMERA_MODE_USB_PROBE    2
#define APP_CAMERA_MODE_USB_UVC      3
#define APP_CAMERA_MODE_WIFI_PROBE   4
#define APP_CAMERA_MODE_WIFI_PREVIEW 5

/* 默认：USB 摄像头接 3588，STM32 只发触发 */
#ifndef APP_CAMERA_MODE
#define APP_CAMERA_MODE APP_CAMERA_MODE_TRIGGER_ONLY
#endif

#define APP_USES_USB_UVC (APP_CAMERA_MODE == APP_CAMERA_MODE_USB_UVC || \
                          APP_CAMERA_MODE == APP_CAMERA_MODE_WIFI_PREVIEW)

/* 等 3588 回包的最长时间 */
#define APP_WAIT_TIMEOUT_MS     3000u
/* 出错后红灯快闪多久再回空闲 */
#define APP_ERR_HOLD_MS         2000u
/* 摄像头初始化失败后的重试间隔（仅 DCMI 模式） */
#define APP_CAM_RETRY_MS        1000u
/* 自动触发间隔（0 = 关闭，只按按键触发） */
#define APP_AUTO_TRIGGER_MS     0u

#endif /* APP_CONFIG_H */
