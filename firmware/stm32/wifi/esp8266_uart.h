#ifndef ESP8266_UART_H
#define ESP8266_UART_H

#include "stm32f4xx_hal.h"

extern UART_HandleTypeDef esp8266_uart;

void esp8266_uart_init(void);
HAL_StatusTypeDef esp8266_uart_set_baud(uint32_t baud);
void esp8266_hold_reset(void);
void esp8266_release_reset(void);

#endif
