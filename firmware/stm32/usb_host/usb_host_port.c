/* USB-A host port on the Embedfire F407 Batianhu V1. */
#include "stm32f4xx_hal.h"
#include "usbh_core.h"

#include "app_config.h"

static HCD_HandleTypeDef hcd;

static USBH_StatusTypeDef host_status(HAL_StatusTypeDef status)
{
    if (status == HAL_OK)
    {
        return USBH_OK;
    }
    return status == HAL_BUSY ? USBH_BUSY : USBH_FAIL;
}

void HAL_HCD_MspInit(HCD_HandleTypeDef *handle)
{
    GPIO_InitTypeDef pins = {0};
    (void)handle;

    __HAL_RCC_GPIOA_CLK_ENABLE();
    pins.Pin = GPIO_PIN_11 | GPIO_PIN_12;
    pins.Mode = GPIO_MODE_AF_PP;
    pins.Pull = GPIO_NOPULL;
    pins.Speed = GPIO_SPEED_FREQ_VERY_HIGH;
    pins.Alternate = GPIO_AF10_OTG_FS;
    HAL_GPIO_Init(GPIOA, &pins);

    __HAL_RCC_USB_OTG_FS_CLK_ENABLE();
    HAL_NVIC_SetPriority(OTG_FS_IRQn, 5, 0);
    HAL_NVIC_EnableIRQ(OTG_FS_IRQn);
}

void HAL_HCD_MspDeInit(HCD_HandleTypeDef *handle)
{
    (void)handle;
    HAL_NVIC_DisableIRQ(OTG_FS_IRQn);
    __HAL_RCC_USB_OTG_FS_CLK_DISABLE();
    HAL_GPIO_DeInit(GPIOA, GPIO_PIN_11 | GPIO_PIN_12);
}

void OTG_FS_IRQHandler(void)
{
    HAL_HCD_IRQHandler(&hcd);
}

void HAL_HCD_SOF_Callback(HCD_HandleTypeDef *handle)
{
    USBH_LL_IncTimer(handle->pData);
}

void HAL_HCD_Connect_Callback(HCD_HandleTypeDef *handle)
{
    (void)USBH_LL_Connect(handle->pData);
}

void HAL_HCD_Disconnect_Callback(HCD_HandleTypeDef *handle)
{
    (void)USBH_LL_Disconnect(handle->pData);
}

void HAL_HCD_PortEnabled_Callback(HCD_HandleTypeDef *handle)
{
    USBH_LL_PortEnabled(handle->pData);
}

void HAL_HCD_PortDisabled_Callback(HCD_HandleTypeDef *handle)
{
    USBH_LL_PortDisabled(handle->pData);
}

USBH_StatusTypeDef USBH_LL_Init(USBH_HandleTypeDef *host)
{
    hcd.Instance = USB_OTG_FS;
    hcd.Init.Host_channels = 8;
    hcd.Init.speed = HCD_SPEED_FULL;
    hcd.Init.phy_itface = HCD_PHY_EMBEDDED;
    hcd.Init.dma_enable = DISABLE;
    hcd.Init.Sof_enable = ENABLE;
    hcd.Init.low_power_enable = DISABLE;
    /* The board powers the USB-A port directly. PA9/PA10 serve USART1. */
    hcd.Init.vbus_sensing_enable = DISABLE;
    hcd.pData = host;
    if (HAL_HCD_Init(&hcd) != HAL_OK)
    {
        return USBH_FAIL;
    }
#if APP_USES_USB_UVC
    /* Repartition the 320-word FS FIFO to fit an 800-byte isochronous IN
       packet plus receive status. Only EP0 uses transmit data. */
    enum { RX_WORDS = 224, NONPERIODIC_TX_WORDS = 64, PERIODIC_TX_WORDS = 32 };
    hcd.Instance->GRXFSIZ = RX_WORDS;
    hcd.Instance->DIEPTXF0_HNPTXFSIZ = (NONPERIODIC_TX_WORDS << 16) | RX_WORDS;
    hcd.Instance->HPTXFSIZ = (PERIODIC_TX_WORDS << 16) | (RX_WORDS + NONPERIODIC_TX_WORDS);
#endif
    host->pData = &hcd;
    USBH_LL_SetTimer(host, HAL_HCD_GetCurrentFrame(&hcd));
    return USBH_OK;
}

USBH_StatusTypeDef USBH_LL_DeInit(USBH_HandleTypeDef *host)
{
    return host_status(HAL_HCD_DeInit(host->pData));
}

USBH_StatusTypeDef USBH_LL_Start(USBH_HandleTypeDef *host)
{
    return host_status(HAL_HCD_Start(host->pData));
}

USBH_StatusTypeDef USBH_LL_Stop(USBH_HandleTypeDef *host)
{
    return host_status(HAL_HCD_Stop(host->pData));
}

USBH_StatusTypeDef USBH_LL_ResetPort(USBH_HandleTypeDef *host)
{
    return host_status(HAL_HCD_ResetPort(host->pData));
}

USBH_SpeedTypeDef USBH_LL_GetSpeed(USBH_HandleTypeDef *host)
{
    uint32_t speed = HAL_HCD_GetCurrentSpeed(host->pData);
    if (speed == HCD_DEVICE_SPEED_LOW)
    {
        return USBH_SPEED_LOW;
    }
    return speed == HCD_DEVICE_SPEED_HIGH ? USBH_SPEED_HIGH : USBH_SPEED_FULL;
}

USBH_StatusTypeDef USBH_LL_DriverVBUS(USBH_HandleTypeDef *host, uint8_t state)
{
    (void)host;
    (void)state;
    return USBH_OK;
}

USBH_StatusTypeDef USBH_LL_OpenPipe(USBH_HandleTypeDef *host, uint8_t pipe,
                                   uint8_t endpoint, uint8_t address, uint8_t speed,
                                   uint8_t type, uint16_t packet_size)
{
    return host_status(HAL_HCD_HC_Init(host->pData, pipe, endpoint, address, speed,
                                       type, packet_size));
}

USBH_StatusTypeDef USBH_LL_ActivatePipe(USBH_HandleTypeDef *host, uint8_t pipe)
{
    return host_status(HAL_HCD_HC_Activate(host->pData, pipe));
}

USBH_StatusTypeDef USBH_LL_ClosePipe(USBH_HandleTypeDef *host, uint8_t pipe)
{
    return host_status(HAL_HCD_HC_Halt(host->pData, pipe));
}

USBH_StatusTypeDef USBH_LL_SubmitURB(USBH_HandleTypeDef *host, uint8_t pipe,
                                    uint8_t direction, uint8_t type, uint8_t token,
                                    uint8_t *buffer, uint16_t length, uint8_t ping)
{
#if APP_USES_USB_UVC
    if (type == USBH_EP_CONTROL && token == USBH_PID_SETUP)
    {
        HCD_HandleTypeDef *controller = host->pData;
        /* The HAL flips toggle_out on SETUP completion. Reset it so the
           first control OUT data packet uses DATA1 on every request. */
        controller->hc[pipe].toggle_out = 0;
    }
#endif
    return host_status(HAL_HCD_HC_SubmitRequest(host->pData, pipe, direction, type,
                                                token, buffer, length, ping));
}

USBH_URBStateTypeDef USBH_LL_GetURBState(USBH_HandleTypeDef *host, uint8_t pipe)
{
    return (USBH_URBStateTypeDef)HAL_HCD_HC_GetURBState(host->pData, pipe);
}

uint32_t USBH_LL_GetLastXferSize(USBH_HandleTypeDef *host, uint8_t pipe)
{
    return HAL_HCD_HC_GetXferCount(host->pData, pipe);
}

USBH_StatusTypeDef USBH_LL_SetToggle(USBH_HandleTypeDef *host, uint8_t pipe, uint8_t toggle)
{
    HCD_HandleTypeDef *controller = host->pData;
    if (controller->hc[pipe].ep_is_in)
    {
        controller->hc[pipe].toggle_in = toggle;
    }
    else
    {
        controller->hc[pipe].toggle_out = toggle;
    }
    return USBH_OK;
}

uint8_t USBH_LL_GetToggle(USBH_HandleTypeDef *host, uint8_t pipe)
{
    HCD_HandleTypeDef *controller = host->pData;
    return controller->hc[pipe].ep_is_in ? controller->hc[pipe].toggle_in :
                                          controller->hc[pipe].toggle_out;
}

void USBH_Delay(uint32_t milliseconds)
{
    HAL_Delay(milliseconds);
}
