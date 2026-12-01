/**
 * main.c —— 入口
 */
#include "stm32f4xx_hal.h"

#include "app.h"
#include "board.h"

void HAL_MspInit(void)
{
    /* 时钟、GPIO 都在 board_init / 各外设 MspInit 里配置 */
    __HAL_RCC_SYSCFG_CLK_ENABLE();
}

int main(void)
{
    HAL_Init();
    board_init();
    app_init();

    while (1)
    {
        app_task();
    }
}
