/**
 * log.c —— 可选调试串口（USART3，PB10/PB11，115200）
 *
 * 直接用寄存器初始化，不经过 HAL_UART_Init，
 * 避免和 link.c 里的 HAL_UART_MspInit 抢同一个弱函数。
 */
#include "log.h"

#if BOARD_LOG_ENABLE

#include <stdarg.h>
#include <stdio.h>

#include "stm32f4xx_hal.h"

void log_init(void)
{
    GPIO_InitTypeDef io = {0};
    uint32_t pclk = HAL_RCC_GetPCLK1Freq();
    uint32_t brr = (pclk * 16u + (BOARD_LOG_BAUD / 2u)) / BOARD_LOG_BAUD;

    __HAL_RCC_USART3_CLK_ENABLE();
    __HAL_RCC_GPIOB_CLK_ENABLE();

    io.Pin = BOARD_LOG_TX_PIN;
    io.Mode = GPIO_MODE_AF_PP;
    io.Pull = GPIO_NOPULL;
    io.Speed = GPIO_SPEED_FREQ_HIGH;
    io.Alternate = BOARD_LOG_AF;
    HAL_GPIO_Init(BOARD_LOG_TX_PORT, &io);

    BOARD_LOG_INSTANCE->BRR = (uint16_t)brr;
    BOARD_LOG_INSTANCE->CR1 = USART_CR1_TE | USART_CR1_UE;
    BOARD_LOG_INSTANCE->CR2 = 0u;
    BOARD_LOG_INSTANCE->CR3 = 0u;
}

void log_printf(const char *fmt, ...)
{
    char buf[96];
    va_list ap;
    const char *p;

    va_start(ap, fmt);
    (void)vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);

    for (p = buf; *p != '\0'; p++)
    {
        while ((BOARD_LOG_INSTANCE->SR & USART_SR_TXE) == 0u)
        {
        }
        BOARD_LOG_INSTANCE->DR = (uint16_t)(uint8_t)*p;
    }
}

#endif /* BOARD_LOG_ENABLE */
