/**
 * camera_ov2640.c —— OV2640（SCCB 软件时序 + DCMI + DMA）
 */
#include "camera_ov2640.h"

#include "board.h"
#include "board_pins.h"
#include "log.h"
#include "ov2640_regs.h"

DCMI_HandleTypeDef hdcmi;
DMA_HandleTypeDef hdma_dcmi;

static uint16_t cam_frame[CAM_CROP_W * CAM_CROP_H] __attribute__((aligned(32)));
static volatile uint8_t cam_frame_event;

/* ---------------------------- SCCB --------------------------------- */

static void sccb_delay(void)
{
    for (volatile uint32_t i = 0; i < 40u; i++)
    {
        __NOP();
    }
}

static void scl_write(uint8_t level)
{
    HAL_GPIO_WritePin(CAM_SCL_PORT, CAM_SCL_PIN, level ? GPIO_PIN_SET : GPIO_PIN_RESET);
}

static void sda_write(uint8_t level)
{
    HAL_GPIO_WritePin(CAM_SDA_PORT, CAM_SDA_PIN, level ? GPIO_PIN_SET : GPIO_PIN_RESET);
}

static uint8_t sda_read(void)
{
    return (HAL_GPIO_ReadPin(CAM_SDA_PORT, CAM_SDA_PIN) == GPIO_PIN_SET) ? 1u : 0u;
}

static void sccb_start(void)
{
    sda_write(1);
    scl_write(1);
    sccb_delay();
    sda_write(0);
    sccb_delay();
    scl_write(0);
    sccb_delay();
}

static void sccb_stop(void)
{
    sda_write(0);
    scl_write(1);
    sccb_delay();
    sda_write(1);
    sccb_delay();
}

/* 返回 1 表示从机 ACK */
static uint8_t sccb_write_byte(uint8_t byte)
{
    uint8_t i;
    uint8_t ack;

    for (i = 0; i < 8u; i++)
    {
        sda_write((byte & 0x80u) ? 1u : 0u);
        byte <<= 1;
        sccb_delay();
        scl_write(1);
        sccb_delay();
        scl_write(0);
        sccb_delay();
    }

    sda_write(1); /* 释放 SDA，准备读 ACK */
    sccb_delay();
    scl_write(1);
    sccb_delay();
    ack = (sda_read() == 0u) ? 1u : 0u;
    scl_write(0);
    sccb_delay();
    return ack;
}

static uint8_t sccb_read_byte(void)
{
    uint8_t i;
    uint8_t value = 0u;

    sda_write(1); /* 输入模式：开漏 + 上拉 */
    for (i = 0; i < 8u; i++)
    {
        value <<= 1;
        scl_write(1);
        sccb_delay();
        value |= sda_read();
        scl_write(0);
        sccb_delay();
    }

    /* 主机 NACK */
    sda_write(1);
    sccb_delay();
    scl_write(1);
    sccb_delay();
    scl_write(0);
    sccb_delay();
    return value;
}

static uint8_t ov2640_write_reg(uint8_t reg, uint8_t value)
{
    uint8_t ack;

    sccb_start();
    ack = sccb_write_byte(0x42u);
    ack &= sccb_write_byte(reg);
    ack &= sccb_write_byte(value);
    sccb_stop();
    sccb_delay();
    return ack;
}

static uint8_t ov2640_read_reg(uint8_t reg)
{
    uint8_t value;

    sccb_start();
    sccb_write_byte(0x42u);
    sccb_write_byte(reg);
    sccb_stop();

    sccb_start();
    sccb_write_byte(0x43u);
    value = sccb_read_byte();
    sccb_stop();
    return value;
}

static void ov2640_write_seq(const ov2640_reg_t *seq, uint16_t len)
{
    uint16_t i;
    for (i = 0; i < len; i++)
    {
        ov2640_write_reg(seq[i].reg, seq[i].val);
    }
}

uint16_t camera_read_id(void)
{
    uint16_t id;
    id = (uint16_t)((uint16_t)ov2640_read_reg(0x0Au) << 8);
    id |= ov2640_read_reg(0x0Bu);
    return id;
}

/* ------------------------- DCMI / DMA ------------------------------ */

void HAL_DCMI_MspInit(DCMI_HandleTypeDef *dcmi)
{
    GPIO_InitTypeDef io = {0};

    __HAL_RCC_DCMI_CLK_ENABLE();
    __HAL_RCC_DMA2_CLK_ENABLE();

    io.Mode = GPIO_MODE_AF_PP;
    io.Pull = GPIO_NOPULL;
    io.Speed = GPIO_SPEED_FREQ_VERY_HIGH;
    io.Alternate = CAM_AF;

    io.Pin = CAM_D0_PIN;
    HAL_GPIO_Init(CAM_D0_PORT, &io);
    io.Pin = CAM_D1_PIN;
    HAL_GPIO_Init(CAM_D1_PORT, &io);
    io.Pin = CAM_D2_PIN;
    HAL_GPIO_Init(CAM_D2_PORT, &io);
    io.Pin = CAM_D3_PIN;
    HAL_GPIO_Init(CAM_D3_PORT, &io);
    io.Pin = CAM_D4_PIN;
    HAL_GPIO_Init(CAM_D4_PORT, &io);
    io.Pin = CAM_D5_PIN;
    HAL_GPIO_Init(CAM_D5_PORT, &io);
    io.Pin = CAM_D6_PIN;
    HAL_GPIO_Init(CAM_D6_PORT, &io);
    io.Pin = CAM_D7_PIN;
    HAL_GPIO_Init(CAM_D7_PORT, &io);

    io.Pin = CAM_PIXCLK_PIN;
    HAL_GPIO_Init(CAM_PIXCLK_PORT, &io);
    io.Pin = CAM_HSYNC_PIN;
    HAL_GPIO_Init(CAM_HSYNC_PORT, &io);
    io.Pin = CAM_VSYNC_PIN;
    HAL_GPIO_Init(CAM_VSYNC_PORT, &io);

    /* DCMI 中断 */
    HAL_NVIC_SetPriority(DCMI_IRQn, 5, 0);
    HAL_NVIC_EnableIRQ(DCMI_IRQn);

    /* DMA2 Stream1 Channel1：DCMI -> 内存 */
    hdma_dcmi.Instance = DMA2_Stream1;
    hdma_dcmi.Init.Channel = DMA_CHANNEL_1;
    hdma_dcmi.Init.Direction = DMA_PERIPH_TO_MEMORY;
    hdma_dcmi.Init.PeriphInc = DMA_PINC_DISABLE;
    hdma_dcmi.Init.MemInc = DMA_MINC_ENABLE;
    hdma_dcmi.Init.PeriphDataAlignment = DMA_PDATAALIGN_WORD;
    hdma_dcmi.Init.MemDataAlignment = DMA_MDATAALIGN_WORD;
    hdma_dcmi.Init.Mode = DMA_NORMAL;
    hdma_dcmi.Init.Priority = DMA_PRIORITY_VERY_HIGH;
    hdma_dcmi.Init.FIFOMode = DMA_FIFOMODE_DISABLE;
    if (HAL_DMA_Init(&hdma_dcmi) != HAL_OK)
    {
        board_fatal();
    }
    __HAL_LINKDMA(dcmi, DMA_Handle, hdma_dcmi);

    HAL_NVIC_SetPriority(DMA2_Stream1_IRQn, 5, 0);
    HAL_NVIC_EnableIRQ(DMA2_Stream1_IRQn);
}

static void sccb_gpio_init(void)
{
    GPIO_InitTypeDef io = {0};

    __HAL_RCC_GPIOB_CLK_ENABLE();

    io.Pin = CAM_SCL_PIN | CAM_SDA_PIN;
    io.Mode = GPIO_MODE_OUTPUT_OD;
    io.Pull = GPIO_PULLUP;
    io.Speed = GPIO_SPEED_FREQ_HIGH;
    HAL_GPIO_Init(CAM_SCL_PORT, &io);

    scl_write(1);
    sda_write(1);
}

static void dcmi_config(void)
{
    hdcmi.Instance = DCMI;
    hdcmi.Init.SynchroMode = DCMI_SYNCHRO_HARDWARE;
    hdcmi.Init.PCKPolarity = DCMI_PCKPOLARITY_RISING;
    hdcmi.Init.VSPolarity = DCMI_VSPOLARITY_HIGH;
    hdcmi.Init.HSPolarity = DCMI_HSPOLARITY_HIGH;
    hdcmi.Init.CaptureRate = DCMI_CR_ALL_FRAME;
    hdcmi.Init.ExtendedDataMode = DCMI_EXTEND_DATA_8B;
    hdcmi.Init.SyncroCode.FrameStartCode = 0u;
    hdcmi.Init.SyncroCode.LineStartCode = 0u;
    hdcmi.Init.SyncroCode.LineEndCode = 0u;
    hdcmi.Init.SyncroCode.FrameEndCode = 0u;
    hdcmi.Init.JPEGMode = DCMI_JPEG_DISABLE;

    if (HAL_DCMI_Init(&hdcmi) != HAL_OK)
    {
        board_fatal();
    }

    /* 128x128 中央窗口 */
    if (HAL_DCMI_ConfigCrop(&hdcmi, CAM_CROP_X_BYTES, CAM_CROP_Y_LINES,
                            CAM_CAPCNT, CAM_VLINE) != HAL_OK)
    {
        board_fatal();
    }
    HAL_DCMI_EnableCROP(&hdcmi);
    __HAL_DCMI_ENABLE_IT(&hdcmi, DCMI_IT_FRAME);
}

/* --------------------------- 对外接口 ------------------------------- */

cam_status_t camera_init(void)
{
    uint16_t id;
    uint8_t retry;

    sccb_gpio_init();
    HAL_Delay(20); /* 等 XCLK 稳定、模块上电复位完成 */

    id = camera_read_id();
    if (id != 0x2642u)
    {
        LOG("CAM: id=0x%04X, expect 0x2642\r\n", (unsigned)id);
        return CAM_ERR_ID;
    }

    /* 软复位 */
    ov2640_write_reg(0xFFu, 0x01u);
    ov2640_write_reg(0x12u, 0x80u);
    HAL_Delay(5);
    ov2640_write_reg(0xFFu, 0x01u);

    /* 默认参数 -> 尺寸前导 -> QVGA -> 格式前导 -> RGB565 */
    ov2640_write_seq(ov2640_init_regs, ov2640_init_regs_len);
    ov2640_write_seq(ov2640_size_preamble, ov2640_size_preamble_len);
    ov2640_write_seq(ov2640_qvga_regs, ov2640_qvga_regs_len);
    ov2640_write_seq(ov2640_format_preamble, ov2640_format_preamble_len);
    ov2640_write_seq(ov2640_rgb565_regs, ov2640_rgb565_regs_len);

    dcmi_config();

    /* 丢掉前两帧，等自动曝光/白平衡收敛 */
    for (retry = 0; retry < 2u; retry++)
    {
        (void)camera_capture();
    }

    LOG("CAM: OV2640 ready\r\n");
    return CAM_OK;
}

cam_status_t camera_capture(void)
{
    uint32_t t0;
    HAL_StatusTypeDef st;

    cam_frame_event = 0u;

    st = HAL_DCMI_Start_DMA(&hdcmi, DCMI_MODE_SNAPSHOT,
                            (uint32_t)cam_frame, CAM_FRAME_WORDS);
    if (st != HAL_OK)
    {
        (void)HAL_DCMI_Stop(&hdcmi);
        return CAM_ERR_HAL;
    }

    t0 = HAL_GetTick();
    while ((cam_frame_event == 0u) || (hdma_dcmi.State != HAL_DMA_STATE_READY))
    {
        if ((HAL_GetTick() - t0) > CAM_CAPTURE_TIMEOUT_MS)
        {
            (void)HAL_DCMI_Stop(&hdcmi);
            return CAM_ERR_TIMEOUT;
        }
    }

    (void)HAL_DCMI_Stop(&hdcmi);
    return CAM_OK;
}

const uint16_t *camera_data(void)
{
    return cam_frame;
}

/* --------------------------- 中断入口 ------------------------------- */

void DCMI_IRQHandler(void)
{
    HAL_DCMI_IRQHandler(&hdcmi);
}

void DMA2_Stream1_IRQHandler(void)
{
    HAL_DMA_IRQHandler(&hdma_dcmi);
}

void HAL_DCMI_FrameEventCallback(DCMI_HandleTypeDef *dcmi)
{
    (void)dcmi;
    cam_frame_event = 1u;
}
