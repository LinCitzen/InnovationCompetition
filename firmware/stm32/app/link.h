#ifndef LINK_H
#define LINK_H

#include <stdbool.h>
#include <stdint.h>

/* 帧格式（STM32 -> RK3588）
 *  0xA5 0x5A | ver | type | seq(2, LE) | len(2, LE) | meta0(2) | meta1(2) | payload | crc16(2, LE)
 *  crc16 覆盖 ver..payload 末尾（CCITT，初值 0xFFFF）
 *  IMG_GRAY64：payload 为 64x64 灰度，meta0=64(宽)，meta1=64(高)
 *  RK3588 回包同时支持二进制 RESULT/ERROR 帧和 ASCII 行：
 *    RESULT,<seq>,cup,0.92\n
 *    ERROR,<seq>,CAPTURE\n
 */

#define LINK_TYPE_IMG_GRAY64    0x01u
#define LINK_TYPE_RESULT        0x10u
#define LINK_TYPE_ERROR         0x11u

#define LINK_IMG_W              64u
#define LINK_IMG_H              64u
#define LINK_IMG_BYTES          (LINK_IMG_W * LINK_IMG_H)

typedef enum
{
    LINK_EVT_NONE = 0,
    LINK_EVT_RESULT,
    LINK_EVT_ERROR,
    LINK_EVT_PING
} link_event_type_t;

typedef struct
{
    link_event_type_t type;
    uint16_t seq;
    uint8_t label;     /* 0=empty 1=bottle 2=cup */
    uint16_t score;    /* 0..1000 */
    uint8_t error;     /* 1=CAPTURE 2=INFER 3=TIMEOUT 0xFF=未知 */
} link_event_t;

int link_init(void);

/* 发送一帧灰度图，同步等待发送完成；返回 0 成功 */
int link_send_image(uint16_t seq, const uint8_t *image, uint16_t len);

/* 触发式模式：发送 "TRIGGER,<seq>\n"，让 3588 自己拍照识别；返回 0 成功 */
int link_send_trigger(uint16_t seq);

/* 发送一行文本（如 PONG,7），仅在空闲时调用 */
int link_send_text(const char *line);

/* 取一个回包事件，没有则返回 false */
bool link_poll(link_event_t *evt);

bool link_tx_idle(void);

#endif /* LINK_H */
