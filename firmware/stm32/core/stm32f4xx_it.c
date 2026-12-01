/**
 * stm32f4xx_it.c —— 中断向量
 *
 * 注意：DCMI_IRQHandler / DMA2_Stream1_IRQHandler 在 camera_ov2640.c 里定义，
 * 这里不要重复定义。
 */
#include "stm32f4xx_it.h"

#include "board.h"
#include "stm32f4xx_hal.h"

extern UART_HandleTypeDef huart1;
extern DMA_HandleTypeDef hdma_usart1_tx;
extern DMA_HandleTypeDef hdma_usart1_rx;

void NMI_Handler(void)
{
    while (1)
    {
    }
}

void HardFault_Handler(void)
{
    board_fatal();
}

void MemManage_Handler(void)
{
    board_fatal();
}

void BusFault_Handler(void)
{
    board_fatal();
}

void UsageFault_Handler(void)
{
    board_fatal();
}

void SVC_Handler(void)
{
}

void DebugMon_Handler(void)
{
}

void PendSV_Handler(void)
{
}

void SysTick_Handler(void)
{
    HAL_IncTick();
}

void EXTI0_IRQHandler(void)
{
    HAL_GPIO_EXTI_IRQHandler(BOARD_KEY_PIN);
}

void USART1_IRQHandler(void)
{
    HAL_UART_IRQHandler(&huart1);
}

void DMA2_Stream7_IRQHandler(void)
{
    HAL_DMA_IRQHandler(&hdma_usart1_tx);
}

void DMA2_Stream5_IRQHandler(void)
{
    HAL_DMA_IRQHandler(&hdma_usart1_rx);
}
