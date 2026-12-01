#ifndef BOARD_H
#define BOARD_H

#include <stdbool.h>
#include <stdint.h>

#include "board_pins.h"

typedef enum
{
    BOARD_LED0 = 0,
    BOARD_LED1 = 1
} board_led_t;

/* 时钟、GPIO、按键中断、摄像头 XCLK 全部就绪 */
void board_init(void);

/* 不可恢复错误：停止中断，LED 快闪，等待复位 */
void board_fatal(void);

void board_led(board_led_t led, bool on);
void board_led_all(bool on);

/* 按键当前电平（已按 BOARD_KEY_ACTIVE_HIGH 归一化为“按下=1”） */
bool board_key_pressed(void);

void board_delay_ms(uint32_t ms);

#endif /* BOARD_H */
