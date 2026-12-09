#include "esp8266_uart.h"

#include "board_pins.h"

UART_HandleTypeDef esp8266_uart;

void esp8266_hold_reset(void)
{
    HAL_GPIO_WritePin(WIFI_ENABLE_PORT, WIFI_ENABLE_PIN, GPIO_PIN_RESET);
    HAL_GPIO_WritePin(WIFI_RESET_PORT, WIFI_RESET_PIN, GPIO_PIN_RESET);
}

void esp8266_release_reset(void)
{
    HAL_GPIO_WritePin(WIFI_ENABLE_PORT, WIFI_ENABLE_PIN, GPIO_PIN_SET);
    HAL_Delay(15);
    HAL_GPIO_WritePin(WIFI_RESET_PORT, WIFI_RESET_PIN, GPIO_PIN_SET);
}

void esp8266_uart_init(void)
{
    __HAL_RCC_GPIOB_CLK_ENABLE();
    __HAL_RCC_GPIOE_CLK_ENABLE();
    __HAL_RCC_GPIOG_CLK_ENABLE();
    __HAL_RCC_USART3_CLK_ENABLE();

    GPIO_InitTypeDef pins = {
        .Pin = WIFI_UART_PINS,
        .Mode = GPIO_MODE_AF_PP,
        .Pull = GPIO_PULLUP,
        .Speed = GPIO_SPEED_FREQ_VERY_HIGH,
        .Alternate = WIFI_UART_AF,
    };
    HAL_GPIO_Init(WIFI_UART_PORT, &pins);

    esp8266_hold_reset();
    pins.Mode = GPIO_MODE_OUTPUT_PP;
    pins.Pull = GPIO_NOPULL;
    pins.Speed = GPIO_SPEED_FREQ_LOW;
    pins.Pin = WIFI_ENABLE_PIN;
    HAL_GPIO_Init(WIFI_ENABLE_PORT, &pins);
    pins.Pin = WIFI_RESET_PIN;
    HAL_GPIO_Init(WIFI_RESET_PORT, &pins);

    esp8266_uart.Instance = WIFI_UART_INSTANCE;
    esp8266_uart.Init.WordLength = UART_WORDLENGTH_8B;
    esp8266_uart.Init.StopBits = UART_STOPBITS_1;
    esp8266_uart.Init.Parity = UART_PARITY_NONE;
    esp8266_uart.Init.Mode = UART_MODE_TX_RX;
    esp8266_uart.Init.HwFlowCtl = UART_HWCONTROL_NONE;
    esp8266_uart.Init.OverSampling = UART_OVERSAMPLING_16;
}

HAL_StatusTypeDef esp8266_uart_set_baud(uint32_t baud)
{
    esp8266_uart.Init.BaudRate = baud;
    HAL_StatusTypeDef status = HAL_UART_Init(&esp8266_uart);
    if (status == HAL_OK)
    {
        __HAL_UART_CLEAR_OREFLAG(&esp8266_uart);
    }
    return status;
}
