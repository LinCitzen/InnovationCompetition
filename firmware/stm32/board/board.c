/**
 * board.c —— 时钟、状态灯、按键、摄像头 XCLK
 */
#include "board.h"

static void clock_init(void);
static void gpio_init(void);
static void key_exti_init(void);
static void xclk_init(void);
static void error_blink(void);

void board_init(void)
{
    clock_init();
    gpio_init();
    key_exti_init();
    xclk_init();
    board_led_all(false);
}

/* ------------------------------------------------------------------ */
/* 168 MHz：HSE 25 MHz（霸天虎），失败时退回 HSI 16 MHz，保证还能跑     */
/* ------------------------------------------------------------------ */
static void clock_init(void)
{
    RCC_OscInitTypeDef osc = {0};
    RCC_ClkInitTypeDef clk = {0};
    HAL_StatusTypeDef st;

    __HAL_RCC_PWR_CLK_ENABLE();

    osc.OscillatorType = RCC_OSCILLATORTYPE_HSE;
    osc.HSEState = RCC_HSE_ON;
    osc.PLL.PLLState = RCC_PLL_ON;
    osc.PLL.PLLSource = RCC_PLLSOURCE_HSE;
    osc.PLL.PLLM = (HSE_VALUE / 1000000U); /* 25 MHz / 25 = 1 MHz 参考 */
    osc.PLL.PLLN = 336;               /* 1 MHz * 336 = 336 MHz VCO */
    osc.PLL.PLLP = RCC_PLLP_DIV2;     /* 168 MHz */
    osc.PLL.PLLQ = 7;                 /* 48 MHz（USB/SDIO 用） */
    st = HAL_RCC_OscConfig(&osc);

    if (st != HAL_OK)
    {
        /* 没有晶振或晶振不起振：改用内部 HSI */
        osc.OscillatorType = RCC_OSCILLATORTYPE_HSI;
        osc.HSIState = RCC_HSI_ON;
        osc.PLL.PLLSource = RCC_PLLSOURCE_HSI;
        osc.PLL.PLLM = 16;            /* 16 MHz / 16 = 1 MHz */
        if (HAL_RCC_OscConfig(&osc) != HAL_OK)
        {
            board_fatal();
        }
    }

    clk.ClockType = RCC_CLOCKTYPE_HCLK | RCC_CLOCKTYPE_SYSCLK |
                    RCC_CLOCKTYPE_PCLK1 | RCC_CLOCKTYPE_PCLK2;
    clk.SYSCLKSource = RCC_SYSCLKSOURCE_PLLCLK;
    clk.AHBCLKDivider = RCC_SYSCLK_DIV1;    /* HCLK 168 MHz */
    clk.APB1CLKDivider = RCC_HCLK_DIV4;     /* APB1  42 MHz，定时器 84 MHz */
    clk.APB2CLKDivider = RCC_HCLK_DIV2;     /* APB2  84 MHz，定时器 168 MHz */

    if (HAL_RCC_ClockConfig(&clk, FLASH_LATENCY_5) != HAL_OK)
    {
        board_fatal();
    }
}

static void gpio_init(void)
{
    GPIO_InitTypeDef io = {0};

    __HAL_RCC_GPIOA_CLK_ENABLE();
    __HAL_RCC_GPIOB_CLK_ENABLE();
    __HAL_RCC_GPIOC_CLK_ENABLE();
    __HAL_RCC_GPIOE_CLK_ENABLE();
    __HAL_RCC_GPIOF_CLK_ENABLE();

#if CAM_PWDN_ENABLED
    __HAL_RCC_GPIOG_CLK_ENABLE();
#endif
#if CAM_RESET_ENABLED
    __HAL_RCC_GPIOG_CLK_ENABLE();
#endif

    /* 状态灯 */
    io.Pin = BOARD_LED0_PIN | BOARD_LED1_PIN;
    io.Mode = GPIO_MODE_OUTPUT_PP;
    io.Pull = GPIO_NOPULL;
    io.Speed = GPIO_SPEED_FREQ_LOW;
    HAL_GPIO_Init(BOARD_LED_PORT, &io);
    board_led_all(false);

    /* 按键输入（EXTI 用不到上拉，外部已有） */
    io.Pin = BOARD_KEY_PIN;
    io.Mode = GPIO_MODE_IT_RISING;
    io.Pull = GPIO_NOPULL;
    io.Speed = GPIO_SPEED_FREQ_LOW;
#if BOARD_KEY_ACTIVE_HIGH
    HAL_GPIO_Init(BOARD_KEY_PORT, &io);
#else
    io.Mode = GPIO_MODE_IT_FALLING;
    HAL_GPIO_Init(BOARD_KEY_PORT, &io);
#endif

#if CAM_PWDN_ENABLED
    /* PWDN 低电平正常工作，先拉低 */
    HAL_GPIO_WritePin(CAM_PWDN_PORT, CAM_PWDN_PIN, GPIO_PIN_RESET);
    io.Pin = CAM_PWDN_PIN;
    io.Mode = GPIO_MODE_OUTPUT_PP;
    io.Pull = GPIO_NOPULL;
    io.Speed = GPIO_SPEED_FREQ_LOW;
    HAL_GPIO_Init(CAM_PWDN_PORT, &io);
#endif

#if CAM_RESET_ENABLED
    HAL_GPIO_WritePin(CAM_RESET_PORT, CAM_RESET_PIN, GPIO_PIN_SET);
    io.Pin = CAM_RESET_PIN;
    io.Mode = GPIO_MODE_OUTPUT_PP;
    io.Pull = GPIO_NOPULL;
    io.Speed = GPIO_SPEED_FREQ_LOW;
    HAL_GPIO_Init(CAM_RESET_PORT, &io);
#endif
}

static void key_exti_init(void)
{
    /* PA0 -> EXTI0 */
    __HAL_RCC_SYSCFG_CLK_ENABLE();
    SYSCFG->EXTICR[0] &= ~SYSCFG_EXTICR1_EXTI0;
    SYSCFG->EXTICR[0] |= SYSCFG_EXTICR1_EXTI0_PA;

    EXTI->IMR |= EXTI_IMR_MR0;
#if BOARD_KEY_ACTIVE_HIGH
    EXTI->RTSR |= EXTI_RTSR_TR0;
    EXTI->FTSR &= ~EXTI_FTSR_TR0;
#else
    EXTI->FTSR |= EXTI_FTSR_TR0;
    EXTI->RTSR &= ~EXTI_RTSR_TR0;
#endif

    HAL_NVIC_SetPriority(EXTI0_IRQn, 6, 0);
    HAL_NVIC_EnableIRQ(EXTI0_IRQn);
}

/* ------------------------------------------------------------------ */
/* XCLK：TIM1_CH1 在 PA8 上输出 12 MHz 方波（占空比 50%）               */
/* ------------------------------------------------------------------ */
static void xclk_init(void)
{
#if CAM_XCLK_FROM_MCU
    GPIO_InitTypeDef io = {0};
    uint32_t tim_clk;

    __HAL_RCC_TIM1_CLK_ENABLE();

    io.Pin = CAM_XCLK_PIN;
    io.Mode = GPIO_MODE_AF_PP;
    io.Pull = GPIO_NOPULL;
    io.Speed = GPIO_SPEED_FREQ_VERY_HIGH;
    io.Alternate = CAM_XCLK_AF;
    HAL_GPIO_Init(CAM_XCLK_PORT, &io);

    /* APB2 定时器时钟：APB2 分频不为 1 时是 2 倍 PCLK2 */
    tim_clk = HAL_RCC_GetPCLK2Freq();
    if ((RCC->CFGR & RCC_CFGR_PPRE2) != RCC_CFGR_PPRE2_DIV1)
    {
        tim_clk *= 2u;
    }

    CAM_XCLK_TIM_INSTANCE->PSC = 0u;
    CAM_XCLK_TIM_INSTANCE->ARR = (tim_clk / CAM_XCLK_HZ) - 1u;
    CAM_XCLK_TIM_INSTANCE->CCR1 = (CAM_XCLK_TIM_INSTANCE->ARR + 1u) / 2u;
    CAM_XCLK_TIM_INSTANCE->CCMR1 = (CAM_XCLK_TIM_INSTANCE->CCMR1 &
                                    ~TIM_CCMR1_OC1M) |
                                   (6u << TIM_CCMR1_OC1M_Pos); /* PWM1 */
    CAM_XCLK_TIM_INSTANCE->CCER |= TIM_CCER_CC1E;
    CAM_XCLK_TIM_INSTANCE->BDTR |= TIM_BDTR_MOE;
    CAM_XCLK_TIM_INSTANCE->CR1 |= TIM_CR1_CEN;
#endif
}

void board_led(board_led_t led, bool on)
{
#if BOARD_LED_ACTIVE_LOW
    GPIO_PinState level = on ? GPIO_PIN_RESET : GPIO_PIN_SET;
#else
    GPIO_PinState level = on ? GPIO_PIN_SET : GPIO_PIN_RESET;
#endif
    uint16_t pin = (led == BOARD_LED0) ? BOARD_LED0_PIN : BOARD_LED1_PIN;
    HAL_GPIO_WritePin(BOARD_LED_PORT, pin, level);
}

void board_led_all(bool on)
{
    board_led(BOARD_LED0, on);
    board_led(BOARD_LED1, on);
}

bool board_key_pressed(void)
{
    GPIO_PinState s = HAL_GPIO_ReadPin(BOARD_KEY_PORT, BOARD_KEY_PIN);
#if BOARD_KEY_ACTIVE_HIGH
    return (s == GPIO_PIN_SET);
#else
    return (s == GPIO_PIN_RESET);
#endif
}

void board_delay_ms(uint32_t ms)
{
    HAL_Delay(ms);
}

void board_fatal(void)
{
    __disable_irq();
    error_blink();
    while (1)
    {
    }
}

static void error_blink(void)
{
    /* 不依赖 SysTick，直接空转闪灯，方便肉眼判断“卡在初始化” */
    for (uint32_t i = 0; i < 8u; i++)
    {
        board_led_all(true);
        for (volatile uint32_t j = 0; j < 200000u; j++)
        {
        }
        board_led_all(false);
        for (volatile uint32_t j = 0; j < 200000u; j++)
        {
        }
    }
}
