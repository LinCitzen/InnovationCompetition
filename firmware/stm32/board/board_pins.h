/**
 * board_pins.h —— 全部接线集中在这里
 *
 * 目标开发板：野火 F407 霸天虎 V1（核心板 EBF F407 Core，STM32F407ZGT6，25 MHz 晶振）。
 * 板载 RGB 灯：PF6=红、PF7=绿、PF8=蓝，共阳接 3.3V，低电平点亮；
 * 按键 KEY1 = PA0，外部下拉，按下为高电平。
 * 第一次上板请对照底板丝印逐项核对（README 里有核对清单）。
 */
#ifndef BOARD_PINS_H
#define BOARD_PINS_H

#include "stm32f4xx_hal.h"

/* ------------------------------------------------------------------ */
/* 状态灯：野火霸天虎 RGB 灯，PF6=红 / PF7=绿，共阳、低电平点亮          */
/* ------------------------------------------------------------------ */
#define BOARD_LED_PORT              GPIOF
#define BOARD_LED0_PIN              GPIO_PIN_6
#define BOARD_LED1_PIN              GPIO_PIN_7
#define BOARD_LED_ACTIVE_LOW        1

/* ------------------------------------------------------------------ */
/* 触发按键：霸天虎 KEY1（PA0），外部下拉，按下为高电平                */
/* ------------------------------------------------------------------ */
#define BOARD_KEY_PORT              GPIOA
#define BOARD_KEY_PIN               GPIO_PIN_0
#define BOARD_KEY_ACTIVE_HIGH       1

/* ------------------------------------------------------------------ */
/* 与 RK3588 通信的串口：USART1，PA9/PA10，921600 8N1                   */
/* TX 用 DMA2 Stream7 Channel4                                         */
/* ------------------------------------------------------------------ */
#define LINK_UART_INSTANCE          USART1
#define LINK_UART_IRQn              USART1_IRQn
#define LINK_UART_BAUD              921600u
#define LINK_UART_TX_PORT           GPIOA
#define LINK_UART_TX_PIN            GPIO_PIN_9
#define LINK_UART_RX_PORT           GPIOA
#define LINK_UART_RX_PIN            GPIO_PIN_10
#define LINK_UART_AF                GPIO_AF7_USART1
#define LINK_UART_TX_DMA_INSTANCE   DMA2_Stream7
#define LINK_UART_TX_DMA_CHANNEL    DMA_CHANNEL_4
#define LINK_UART_TX_DMA_IRQn       DMA2_Stream7_IRQn
#define LINK_UART_TX_DMA_IRQHandler DMA2_Stream7_IRQHandler

/* ------------------------------------------------------------------ */
/* 调试日志串口（可选）：USART3，PB10/PB11                             */
/* 打开后可以看采集、识别、超时的过程；默认关闭，避免占用引脚            */
/* ------------------------------------------------------------------ */
#define BOARD_LOG_ENABLE            0
#define BOARD_LOG_INSTANCE          USART3
#define BOARD_LOG_TX_PORT           GPIOB
#define BOARD_LOG_TX_PIN            GPIO_PIN_10
#define BOARD_LOG_BAUD              115200u
#define BOARD_LOG_AF                GPIO_AF7_USART3

/* 霸天虎 V1 板载 ESP8266，PB10/W_RX 与 PB11/W_TX 通过跳帽连接 */
#define WIFI_UART_INSTANCE         USART3
#define WIFI_UART_PORT             GPIOB
#define WIFI_UART_PINS             (GPIO_PIN_10 | GPIO_PIN_11)
#define WIFI_UART_AF               GPIO_AF7_USART3
#define WIFI_ENABLE_PORT           GPIOE
#define WIFI_ENABLE_PIN            GPIO_PIN_2
#define WIFI_RESET_PORT            GPIOG
#define WIFI_RESET_PIN             GPIO_PIN_15

/* ------------------------------------------------------------------ */
/* OV2640 DCMI 并口（AF13）                                            */
/* D0..D7 / PIXCLK / HSYNC / VSYNC                                     */
/* ------------------------------------------------------------------ */
#define CAM_AF                      GPIO_AF13_DCMI

#define CAM_D0_PORT                 GPIOC
#define CAM_D0_PIN                  GPIO_PIN_6
#define CAM_D1_PORT                 GPIOC
#define CAM_D1_PIN                  GPIO_PIN_7
#define CAM_D2_PORT                 GPIOC
#define CAM_D2_PIN                  GPIO_PIN_8
#define CAM_D3_PORT                 GPIOC
#define CAM_D3_PIN                  GPIO_PIN_9
#define CAM_D4_PORT                 GPIOC
#define CAM_D4_PIN                  GPIO_PIN_10
#define CAM_D5_PORT                 GPIOC
#define CAM_D5_PIN                  GPIO_PIN_11
#define CAM_D6_PORT                 GPIOE
#define CAM_D6_PIN                  GPIO_PIN_5
#define CAM_D7_PORT                 GPIOE
#define CAM_D7_PIN                  GPIO_PIN_6

#define CAM_PIXCLK_PORT             GPIOA
#define CAM_PIXCLK_PIN              GPIO_PIN_6
#define CAM_HSYNC_PORT              GPIOA
#define CAM_HSYNC_PIN               GPIO_PIN_4
#define CAM_VSYNC_PORT              GPIOB
#define CAM_VSYNC_PIN               GPIO_PIN_7

/* ------------------------------------------------------------------ */
/* SCCB（软件 I2C）：默认 PB8=SCL，PB9=SDA，开漏输出                     */
/* ------------------------------------------------------------------ */
#define CAM_SCL_PORT                GPIOB
#define CAM_SCL_PIN                 GPIO_PIN_8
#define CAM_SDA_PORT                GPIOB
#define CAM_SDA_PIN                 GPIO_PIN_9

/* ------------------------------------------------------------------ */
/* 摄像头 XCLK：默认由 TIM1_CH1 在 PA8 上输出 12 MHz 方波               */
/* 模块自带晶振时把 CAM_XCLK_FROM_MCU 改成 0                            */
/* ------------------------------------------------------------------ */
#define CAM_XCLK_FROM_MCU           1
#define CAM_XCLK_PORT               GPIOA
#define CAM_XCLK_PIN                GPIO_PIN_8
#define CAM_XCLK_AF                 GPIO_AF1_TIM1
#define CAM_XCLK_TIM_INSTANCE       TIM1
#define CAM_XCLK_HZ                 12000000u

/* ------------------------------------------------------------------ */
/* PWDN / RESET：模块上电默认接好时保持 0，不占用 MCU 引脚              */
/* 需要 MCU 控制时把 CAM_PWDN_ENABLED / CAM_RESET_ENABLED 改成 1        */
/* ------------------------------------------------------------------ */
#define CAM_PWDN_ENABLED            0
#define CAM_PWDN_PORT               GPIOG
#define CAM_PWDN_PIN                GPIO_PIN_9

#define CAM_RESET_ENABLED           0
#define CAM_RESET_PORT              GPIOG
#define CAM_RESET_PIN               GPIO_PIN_10

#endif /* BOARD_PINS_H */
