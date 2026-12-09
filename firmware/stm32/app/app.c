/**
 * app.c —— 按键触发 -> 通知 3588 -> 等结果 -> 点灯
 *
 * APP_CAMERA_MODE == TRIGGER_ONLY（默认）
 *   HZF-5M-93 是 USB UVC 摄像头，插在 RK3588 上；STM32 只发 "TRIGGER,<seq>"。
 * APP_CAMERA_MODE == DCMI
 *   并口摄像头（OV2640）接在 STM32 上，采集并缩成 64x64 灰度后发二进制帧。
 * APP_CAMERA_MODE == USB_PROBE
 *   在 STM32 的 USB HOST 口枚举摄像头，通过现有串口报告视频描述符。
 * APP_CAMERA_MODE == USB_UVC
 *   在 STM32 上采集 USB 摄像头的 YUY2 视频，按键发送 64x64 灰度帧。
 * APP_CAMERA_MODE == WIFI_PROBE
 *   用 USART3 验证板载 ESP8266 的 AT 应答，通过 USART1 打印结果。
 * APP_CAMERA_MODE == WIFI_PREVIEW
 *   用板载 ESP8266 提供浏览器取景，KEY1 仍经 USART1 向 RK3588 发送图像。
 */
#include "app.h"

#include <stdbool.h>
#include <stdint.h>

#include "app_config.h"
#include "board.h"
#include "link.h"
#include "log.h"

#if (APP_CAMERA_MODE == APP_CAMERA_MODE_DCMI)
#include "camera_ov2640.h"
#include "image_pipeline.h"
#elif (APP_CAMERA_MODE == APP_CAMERA_MODE_USB_PROBE)
#include "usb_camera_probe.h"
#elif APP_USES_USB_UVC
#include "usb_camera_uvc.h"
#elif (APP_CAMERA_MODE == APP_CAMERA_MODE_WIFI_PROBE)
#include "esp8266_probe.h"
#endif

#if (APP_CAMERA_MODE == APP_CAMERA_MODE_WIFI_PREVIEW)
#include "esp8266_preview.h"
#endif

typedef enum
{
    APP_ST_CAM_RETRY = 0,
    APP_ST_IDLE,
    APP_ST_WAIT_RESULT,
    APP_ST_ERROR_HOLD
} app_state_t;

typedef enum
{
    LED_OFF = 0,
    LED_ON,
    LED_SLOW,   /* 500ms 翻转 */
    LED_FAST    /* 100ms 翻转 */
} led_pattern_t;

static app_state_t app_state = APP_ST_CAM_RETRY;
static uint32_t state_tick;
static uint32_t wait_deadline;
static volatile bool trigger_req;
static uint16_t seq;

#if APP_CAMERA_MODE == APP_CAMERA_MODE_DCMI || APP_USES_USB_UVC
static uint8_t gray[LINK_IMG_BYTES];
#endif

static led_pattern_t led0_pattern;
static uint32_t led0_tick;
static bool led0_level;

static bool hb_on;
static uint32_t hb_tick;

#if (APP_CAMERA_MODE == APP_CAMERA_MODE_WIFI_PREVIEW)
static bool preview_started;
#endif

/* ------------------------------------------------------------------ */

static void led0_set(led_pattern_t p)
{
    led0_pattern = p;
    led0_tick = HAL_GetTick();
    led0_level = false;
    board_led(BOARD_LED0, false);
}

static void led_service(void)
{
    uint32_t now = HAL_GetTick();

    switch (led0_pattern)
    {
    case LED_ON:
        board_led(BOARD_LED0, true);
        break;
    case LED_SLOW:
    case LED_FAST:
        if ((now - led0_tick) >= (led0_pattern == LED_SLOW ? 500u : 100u))
        {
            led0_tick = now;
            led0_level = !led0_level;
            board_led(BOARD_LED0, led0_level);
        }
        break;
    case LED_OFF:
    default:
        board_led(BOARD_LED0, false);
        break;
    }

    /* LED1 心跳：每 1s 亮 60ms，说明主循环还活着 */
    if (!hb_on && (now - hb_tick) >= 1000u)
    {
        hb_on = true;
        hb_tick = now;
        board_led(BOARD_LED1, true);
    }
    else if (hb_on && (now - hb_tick) >= 60u)
    {
        hb_on = false;
        hb_tick = now;
        board_led(BOARD_LED1, false);
    }
}

/* ------------------------------------------------------------------ */

static void enter_error(const char *why)
{
    LOG("APP: error: %s\r\n", why);
    led0_set(LED_FAST);
    app_state = APP_ST_ERROR_HOLD;
    state_tick = HAL_GetTick();
}

#if (APP_CAMERA_MODE != APP_CAMERA_MODE_USB_PROBE && APP_CAMERA_MODE != APP_CAMERA_MODE_WIFI_PROBE)
static void next_seq(void)
{
    seq++;
    if (seq == 0u)
    {
        seq = 1u;
    }
}

static void wait_for_result(void)
{
    wait_deadline = HAL_GetTick() + APP_WAIT_TIMEOUT_MS;
    app_state = APP_ST_WAIT_RESULT;
}
#endif

#if (APP_CAMERA_MODE == APP_CAMERA_MODE_DCMI)
static void start_shot(void)
{
    cam_status_t st;
    uint32_t t0;
    uint32_t dt_cap;
    uint32_t t_send;
    image_stats_t stats;

    t0 = HAL_GetTick();
    st = camera_capture();
    dt_cap = HAL_GetTick() - t0;
    if (st != CAM_OK)
    {
        LOG("APP: capture failed (%d) after %ums\r\n", (int)st, (unsigned)dt_cap);
        enter_error("capture");
        return;
    }

    image_gray64_from_rgb565(camera_data(), gray);
    image_stats(gray, &stats);

    next_seq();

    t_send = HAL_GetTick();
    if (link_send_image(seq, gray, LINK_IMG_BYTES) != 0)
    {
        LOG("APP: send failed\r\n");
        enter_error("send");
        return;
    }

    LOG("APP: seq=%u cap=%ums send=%ums mean=%u min=%u max=%u\r\n",
        (unsigned)seq, (unsigned)dt_cap, (unsigned)(HAL_GetTick() - t_send),
        (unsigned)stats.mean, (unsigned)stats.min, (unsigned)stats.max);

    (void)dt_cap;
    (void)t_send;

    wait_for_result();
}
#elif (APP_CAMERA_MODE == APP_CAMERA_MODE_USB_PROBE)
static void start_shot(void)
{
    usb_camera_probe_report();
}
#elif (APP_CAMERA_MODE == APP_CAMERA_MODE_WIFI_PROBE)
static void start_shot(void)
{
    led0_set(esp8266_probe_run() ? LED_ON : LED_OFF);
}
#elif APP_USES_USB_UVC
static void start_shot(void)
{
    if (!usb_camera_uvc_capture(gray))
    {
        enter_error("capture");
        return;
    }

    next_seq();
    if (link_send_image(seq, gray, LINK_IMG_BYTES) != 0)
    {
        (void)link_send_text("USBHOST,SERIAL_SEND_ERROR\n");
        enter_error("send");
        return;
    }
    wait_for_result();
}
#else
static void start_shot(void)
{
    next_seq();

    if (link_send_trigger(seq) != 0)
    {
        LOG("APP: trigger send failed\r\n");
        enter_error("send");
        return;
    }

    LOG("APP: TRIGGER,%u sent\r\n", (unsigned)seq);
    wait_for_result();
}
#endif

static void on_result(const link_event_t *evt)
{
#if BOARD_LOG_ENABLE
    static const char *names[3] = {"empty", "bottle", "cup"};
#endif

    if (evt->seq != seq)
    {
        LOG("APP: stale result seq=%u (current %u)\r\n", (unsigned)evt->seq, (unsigned)seq);
        return;
    }

    LOG("APP: result seq=%u label=%u(%s) score=%u\r\n", (unsigned)evt->seq, (unsigned)evt->label,
        (evt->label < 3u) ? names[evt->label] : "?", (unsigned)evt->score);

    switch (evt->label)
    {
    case 2: /* cup */
        led0_set(LED_ON);
        break;
    case 1: /* bottle */
        led0_set(LED_SLOW);
        break;
    default: /* empty */
        led0_set(LED_OFF);
        break;
    }

    app_state = APP_ST_IDLE;
    state_tick = HAL_GetTick();
}

static void on_error(const link_event_t *evt)
{
    LOG("APP: peer error seq=%u code=%u\r\n", (unsigned)evt->seq, (unsigned)evt->error);
    enter_error("peer");
}

static void handle_event(const link_event_t *evt)
{
    switch (evt->type)
    {
    case LINK_EVT_RESULT:
        on_result(evt);
        break;
    case LINK_EVT_ERROR:
        on_error(evt);
        break;
    case LINK_EVT_PING:
        (void)link_send_text("PONG\n");
#if (APP_CAMERA_MODE == APP_CAMERA_MODE_WIFI_PROBE)
        /* PING,1 allows a PC to request the same test as KEY1. */
        if (evt->seq != 0u)
        {
            trigger_req = true;
        }
#endif
        break;
    default:
        break;
    }
}

/* ------------------------------------------------------------------ */

void app_init(void)
{
#if BOARD_LOG_ENABLE
    log_init();
#endif
    LOG("APP: boot, mode=%d\r\n", (int)APP_CAMERA_MODE);

    if (link_init() != 0)
    {
        LOG("APP: link init failed\r\n");
    }

    hb_tick = HAL_GetTick();

#if (APP_CAMERA_MODE == APP_CAMERA_MODE_DCMI)
    (void)link_send_text("HELLO,STM32F407,OV2640,64x64\n");

    if (camera_init() == CAM_OK)
    {
        app_state = APP_ST_IDLE;
        state_tick = HAL_GetTick();
        (void)link_send_text("READY\n");
        LOG("APP: camera ready\r\n");
    }
    else
    {
        app_state = APP_ST_CAM_RETRY;
        state_tick = HAL_GetTick();
        led0_set(LED_FAST);
    }
#elif (APP_CAMERA_MODE == APP_CAMERA_MODE_USB_PROBE)
    (void)link_send_text("HELLO,STM32F407,USB_HOST_PROBE\n");
    usb_camera_probe_init();
    app_state = APP_ST_IDLE;
    state_tick = HAL_GetTick();
#elif APP_USES_USB_UVC
    (void)link_send_text("HELLO,STM32F407,USB_UVC,YUY2\n");
    usb_camera_uvc_init();
    app_state = APP_ST_IDLE;
    state_tick = HAL_GetTick();
#elif (APP_CAMERA_MODE == APP_CAMERA_MODE_WIFI_PROBE)
    (void)link_send_text("HELLO,STM32F407,WIFI_PROBE\n");
    esp8266_probe_init();
    app_state = APP_ST_IDLE;
    state_tick = HAL_GetTick();
    (void)link_send_text("READY\n");
#else
    (void)link_send_text("HELLO,STM32F407,TRIGGER\n");
    app_state = APP_ST_IDLE;
    state_tick = HAL_GetTick();
    (void)link_send_text("READY\n");
    LOG("APP: trigger-only mode ready\r\n");
#endif
}

void app_task(void)
{
    link_event_t evt;
    uint32_t now = HAL_GetTick();

#if (APP_CAMERA_MODE == APP_CAMERA_MODE_USB_PROBE)
    usb_camera_probe_poll();
#elif APP_USES_USB_UVC
    usb_camera_uvc_poll();
#endif

    switch (app_state)
    {
#if (APP_CAMERA_MODE == APP_CAMERA_MODE_DCMI)
    case APP_ST_CAM_RETRY:
        if ((now - state_tick) >= APP_CAM_RETRY_MS)
        {
            state_tick = now;
            if (camera_init() == CAM_OK)
            {
                LOG("APP: camera ready\r\n");
                (void)link_send_text("READY\n");
                led0_set(LED_OFF);
                app_state = APP_ST_IDLE;
            }
        }
        break;
#endif

    case APP_ST_IDLE:
        if (trigger_req)
        {
            trigger_req = false;
            start_shot();
        }
#if (APP_AUTO_TRIGGER_MS > 0u)
        else if ((now - state_tick) >= APP_AUTO_TRIGGER_MS)
        {
            state_tick = now;
            start_shot();
        }
#endif
        break;

    case APP_ST_WAIT_RESULT:
        if ((int32_t)(now - wait_deadline) >= 0)
        {
            LOG("APP: result timeout seq=%u\r\n", (unsigned)seq);
            enter_error("timeout");
        }
        break;

    case APP_ST_ERROR_HOLD:
        if ((now - state_tick) >= APP_ERR_HOLD_MS)
        {
            led0_set(LED_OFF);
            app_state = APP_ST_IDLE;
            state_tick = now;
        }
        break;

    default:
        app_state = APP_ST_IDLE;
        break;
    }

    while (link_poll(&evt))
    {
        handle_event(&evt);
    }

    led_service();

#if (APP_CAMERA_MODE == APP_CAMERA_MODE_WIFI_PREVIEW)
    /* Let the USB camera finish its control transfers before enabling Wi-Fi. */
    if (!preview_started && app_state == APP_ST_IDLE &&
        (usb_camera_uvc_ready() || now - state_tick >= 4000u))
    {
        esp8266_preview_init();
        preview_started = true;
    }
    esp8266_preview_poll(app_state == APP_ST_IDLE && !trigger_req);
#endif
}

void app_trigger_from_isr(void)
{
    trigger_req = true;
}

void HAL_GPIO_EXTI_Callback(uint16_t GPIO_Pin)
{
    if (GPIO_Pin == BOARD_KEY_PIN)
    {
        app_trigger_from_isr();
    }
}
