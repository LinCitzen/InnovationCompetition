/**
 * link.c —— 与 RK3588 的串口链路（USART1 + DMA 收发 + 帧解析）
 */
#include "link.h"

#include <stdlib.h>
#include <string.h>

#include "board.h"
#include "board_pins.h"
#include "log.h"

#define LINK_RX_RING        1024u
#define LINK_TX_MAX         (14u + LINK_IMG_BYTES)
#define LINK_TX_TIMEOUT_MS  200u

UART_HandleTypeDef huart1;
DMA_HandleTypeDef hdma_usart1_tx;
DMA_HandleTypeDef hdma_usart1_rx;

static uint8_t rx_ring[LINK_RX_RING];
static uint32_t rx_tail;
static uint8_t tx_frame[LINK_TX_MAX];
static volatile uint8_t tx_done;
static volatile uint8_t tx_busy;

/* --------------------------- 工具函数 ------------------------------ */

static uint16_t crc16_update(uint16_t crc, uint8_t byte)
{
    uint8_t i;
    crc ^= (uint16_t)byte << 8;
    for (i = 0; i < 8u; i++)
    {
        if (crc & 0x8000u)
        {
            crc = (uint16_t)((crc << 1) ^ 0x1021u);
        }
        else
        {
            crc = (uint16_t)(crc << 1);
        }
    }
    return crc;
}

static uint16_t crc16(const uint8_t *data, uint16_t len)
{
    uint16_t crc = 0xFFFFu;
    uint16_t i;
    for (i = 0; i < len; i++)
    {
        crc = crc16_update(crc, data[i]);
    }
    return crc;
}

static int split_commas(char *s, char *out[], int max)
{
    int n = 0;
    out[n++] = s;
    while (*s != '\0' && n < max)
    {
        if (*s == ',')
        {
            *s = '\0';
            out[n++] = s + 1;
        }
        s++;
    }
    return n;
}

static uint8_t label_from_string(const char *s)
{
    if (strcmp(s, "empty") == 0)
    {
        return 0u;
    }
    if (strcmp(s, "bottle") == 0)
    {
        return 1u;
    }
    if (strcmp(s, "cup") == 0)
    {
        return 2u;
    }
    if (s[0] >= '0' && s[0] <= '9')
    {
        return (uint8_t)(s[0] - '0');
    }
    return 0xFFu;
}

/* "0.92" -> 920，"920" -> 920 */
static uint16_t score_from_string(const char *s)
{
    uint32_t value = 0u;
    uint32_t scale = 1000u;
    const char *p = s;

    if (*p == '-')
    {
        return 0u;
    }
    while (*p >= '0' && *p <= '9')
    {
        value = value * 10u + (uint32_t)(*p - '0');
        p++;
    }
    if (*p == '.')
    {
        p++;
        while (*p >= '0' && *p <= '9' && scale > 1u)
        {
            scale /= 10u;
            value += (uint32_t)(*p - '0') * scale;
            p++;
        }
        return (uint16_t)(value > 1000u ? 1000u : value);
    }
    /* 纯数字：小于等于 1 的按比例，其余按 0..1000 */
    if (value <= 1u && strchr(s, '.') == NULL)
    {
        return (uint16_t)(value * 1000u);
    }
    return (uint16_t)(value > 1000u ? 1000u : value);
}

static uint8_t error_from_string(const char *s)
{
    if (strcmp(s, "CAPTURE") == 0)
    {
        return 1u;
    }
    if (strcmp(s, "INFER") == 0)
    {
        return 2u;
    }
    if (strcmp(s, "TIMEOUT") == 0)
    {
        return 3u;
    }
    return 0xFFu;
}

/* --------------------------- 中断回调 ------------------------------ */

void HAL_UART_MspInit(UART_HandleTypeDef *huart)
{
    GPIO_InitTypeDef io = {0};

    if (huart->Instance != LINK_UART_INSTANCE)
    {
        return;
    }

    __HAL_RCC_USART1_CLK_ENABLE();
    __HAL_RCC_DMA2_CLK_ENABLE();

    io.Pin = LINK_UART_TX_PIN;
    io.Mode = GPIO_MODE_AF_PP;
    io.Pull = GPIO_NOPULL;
    io.Speed = GPIO_SPEED_FREQ_VERY_HIGH;
    io.Alternate = LINK_UART_AF;
    HAL_GPIO_Init(LINK_UART_TX_PORT, &io);

    io.Pin = LINK_UART_RX_PIN;
    io.Mode = GPIO_MODE_AF_PP;
    io.Pull = GPIO_PULLUP;
    io.Speed = GPIO_SPEED_FREQ_VERY_HIGH;
    io.Alternate = LINK_UART_AF;
    HAL_GPIO_Init(LINK_UART_RX_PORT, &io);

    /* TX：DMA2 Stream7 Channel4，普通模式 */
    hdma_usart1_tx.Instance = LINK_UART_TX_DMA_INSTANCE;
    hdma_usart1_tx.Init.Channel = LINK_UART_TX_DMA_CHANNEL;
    hdma_usart1_tx.Init.Direction = DMA_MEMORY_TO_PERIPH;
    hdma_usart1_tx.Init.PeriphInc = DMA_PINC_DISABLE;
    hdma_usart1_tx.Init.MemInc = DMA_MINC_ENABLE;
    hdma_usart1_tx.Init.PeriphDataAlignment = DMA_PDATAALIGN_BYTE;
    hdma_usart1_tx.Init.MemDataAlignment = DMA_MDATAALIGN_BYTE;
    hdma_usart1_tx.Init.Mode = DMA_NORMAL;
    hdma_usart1_tx.Init.Priority = DMA_PRIORITY_HIGH;
    hdma_usart1_tx.Init.FIFOMode = DMA_FIFOMODE_DISABLE;
    if (HAL_DMA_Init(&hdma_usart1_tx) != HAL_OK)
    {
        board_fatal();
    }
    __HAL_LINKDMA(huart, hdmatx, hdma_usart1_tx);

    /* RX：DMA2 Stream5 Channel4，循环模式，长期挂着 */
    hdma_usart1_rx.Instance = DMA2_Stream5;
    hdma_usart1_rx.Init.Channel = DMA_CHANNEL_4;
    hdma_usart1_rx.Init.Direction = DMA_PERIPH_TO_MEMORY;
    hdma_usart1_rx.Init.PeriphInc = DMA_PINC_DISABLE;
    hdma_usart1_rx.Init.MemInc = DMA_MINC_ENABLE;
    hdma_usart1_rx.Init.PeriphDataAlignment = DMA_PDATAALIGN_BYTE;
    hdma_usart1_rx.Init.MemDataAlignment = DMA_MDATAALIGN_BYTE;
    hdma_usart1_rx.Init.Mode = DMA_CIRCULAR;
    hdma_usart1_rx.Init.Priority = DMA_PRIORITY_HIGH;
    hdma_usart1_rx.Init.FIFOMode = DMA_FIFOMODE_DISABLE;
    if (HAL_DMA_Init(&hdma_usart1_rx) != HAL_OK)
    {
        board_fatal();
    }
    __HAL_LINKDMA(huart, hdmarx, hdma_usart1_rx);

    HAL_NVIC_SetPriority(LINK_UART_IRQn, 6, 0);
    HAL_NVIC_EnableIRQ(LINK_UART_IRQn);
    /* HAL needs the TX DMA interrupt to arm USART transmission completion. */
    HAL_NVIC_SetPriority(LINK_UART_TX_DMA_IRQn, 6, 0);
    HAL_NVIC_EnableIRQ(LINK_UART_TX_DMA_IRQn);
    HAL_NVIC_SetPriority(DMA2_Stream5_IRQn, 6, 0);
    HAL_NVIC_EnableIRQ(DMA2_Stream5_IRQn);
}

void HAL_UART_TxCpltCallback(UART_HandleTypeDef *huart)
{
    if (huart->Instance == LINK_UART_INSTANCE)
    {
        tx_done = 1u;
    }
}

void HAL_UART_ErrorCallback(UART_HandleTypeDef *huart)
{
    if (huart->Instance != LINK_UART_INSTANCE)
    {
        return;
    }
    LOG("LINK: uart error 0x%02X\r\n", (unsigned)huart->ErrorCode);
    (void)HAL_UART_Receive_DMA(&huart1, rx_ring, LINK_RX_RING);
}

int link_init(void)
{
    huart1.Instance = LINK_UART_INSTANCE;
    huart1.Init.BaudRate = LINK_UART_BAUD;
    huart1.Init.WordLength = UART_WORDLENGTH_8B;
    huart1.Init.StopBits = UART_STOPBITS_1;
    huart1.Init.Parity = UART_PARITY_NONE;
    huart1.Init.Mode = UART_MODE_TX_RX;
    huart1.Init.HwFlowCtl = UART_HWCONTROL_NONE;
    huart1.Init.OverSampling = UART_OVERSAMPLING_16;

    if (HAL_UART_Init(&huart1) != HAL_OK)
    {
        return -1;
    }

    if (HAL_UART_Receive_DMA(&huart1, rx_ring, LINK_RX_RING) != HAL_OK)
    {
        return -1;
    }

    rx_tail = 0u;
    tx_busy = 0u;
    tx_done = 0u;
    return 0;
}

bool link_tx_idle(void)
{
    return (tx_busy == 0u);
}

int link_send_image(uint16_t seq, const uint8_t *image, uint16_t len)
{
    uint16_t crc;
    uint32_t t0;

    if (tx_busy || len == 0u || len > LINK_IMG_BYTES)
    {
        return -1;
    }

    tx_frame[0] = 0xA5u;
    tx_frame[1] = 0x5Au;
    tx_frame[2] = 0x01u; /* version */
    tx_frame[3] = LINK_TYPE_IMG_GRAY64;
    tx_frame[4] = (uint8_t)(seq & 0xFFu);
    tx_frame[5] = (uint8_t)(seq >> 8);
    tx_frame[6] = (uint8_t)(len & 0xFFu);
    tx_frame[7] = (uint8_t)(len >> 8);
    tx_frame[8] = (uint8_t)(LINK_IMG_W & 0xFFu);
    tx_frame[9] = 0u;
    tx_frame[10] = (uint8_t)(LINK_IMG_H & 0xFFu);
    tx_frame[11] = 0u;
    memcpy(&tx_frame[12], image, len);

    crc = crc16(&tx_frame[2], (uint16_t)(10u + len));
    tx_frame[12u + len] = (uint8_t)(crc & 0xFFu);
    tx_frame[13u + len] = (uint8_t)(crc >> 8);

    tx_done = 0u;
    tx_busy = 1u;
    if (HAL_UART_Transmit_DMA(&huart1, tx_frame, (uint16_t)(14u + len)) != HAL_OK)
    {
        tx_busy = 0u;
        return -1;
    }

    t0 = HAL_GetTick();
    while (tx_done == 0u)
    {
        if ((HAL_GetTick() - t0) > LINK_TX_TIMEOUT_MS)
        {
            (void)HAL_UART_AbortTransmit(&huart1);
            tx_busy = 0u;
            return -1;
        }
    }

    tx_busy = 0u;
    return 0;
}

int link_send_text(const char *line)
{
    if (tx_busy)
    {
        return -1;
    }
    return (HAL_UART_Transmit(&huart1, (const uint8_t *)line, (uint16_t)strlen(line), 20u) == HAL_OK) ? 0 : -1;
}

int link_send_trigger(uint16_t seq)
{
    char buf[24];
    const char *prefix = "TRIGGER,";
    char digits[5];
    uint16_t value = seq;
    uint32_t len = 0u;
    uint32_t n = 0u;

    while (*prefix != '\0')
    {
        buf[len++] = *prefix++;
    }

    do
    {
        digits[n++] = (char)('0' + (value % 10u));
        value = (uint16_t)(value / 10u);
    } while (value != 0u);

    while (n > 0u)
    {
        buf[len++] = digits[--n];
    }

    buf[len++] = '\n';
    buf[len] = '\0';

    return link_send_text(buf);
}

/* --------------------------- 收包解析 ------------------------------ */

typedef enum
{
    PARSE_LINE = 0,
    PARSE_SOF,
    PARSE_HEADER,
    PARSE_PAYLOAD,
    PARSE_CRC,
    PARSE_SKIP
} parse_state_t;

static parse_state_t parse_state;
static uint8_t parse_hdr[10];
static uint8_t parse_hdr_cnt;
static uint16_t parse_len;
static uint16_t parse_skip;
static uint8_t parse_payload[8];
static uint8_t parse_payload_cnt;
static uint8_t parse_crc_cnt;
static uint16_t parse_crc_calc;
static uint16_t parse_crc_recv;

static char line_buf[64];
static uint8_t line_len;

static bool emit_result(link_event_t *evt, uint16_t seq, uint8_t label, uint16_t score)
{
    evt->type = LINK_EVT_RESULT;
    evt->seq = seq;
    evt->label = label;
    evt->score = score;
    return true;
}

static bool handle_line(char *line, link_event_t *evt)
{
    char *tok[5];
    int n;

    n = split_commas(line, tok, 5);
    if (n < 1)
    {
        return false;
    }

    if (strcmp(tok[0], "RESULT") == 0 && n >= 4)
    {
        uint16_t seq = (uint16_t)strtoul(tok[1], NULL, 10);
        uint8_t label = label_from_string(tok[2]);
        if (label == 0xFFu)
        {
            return false;
        }
        return emit_result(evt, seq, label, score_from_string(tok[3]));
    }

    if (strcmp(tok[0], "ERROR") == 0 && n >= 3)
    {
        evt->type = LINK_EVT_ERROR;
        evt->seq = (uint16_t)strtoul(tok[1], NULL, 10);
        evt->error = error_from_string(tok[2]);
        return true;
    }

    if (strcmp(tok[0], "PING") == 0)
    {
        evt->type = LINK_EVT_PING;
        evt->seq = (n >= 2) ? (uint16_t)strtoul(tok[1], NULL, 10) : 0u;
        return true;
    }

    return false;
}

static bool handle_binary(link_event_t *evt)
{
    uint16_t seq = (uint16_t)(parse_hdr[2] | ((uint16_t)parse_hdr[3] << 8));
    uint8_t type = parse_hdr[1];

    if (type == LINK_TYPE_RESULT && parse_len >= 3u)
    {
        return emit_result(evt, seq, parse_payload[0],
                           (uint16_t)(parse_payload[1] | ((uint16_t)parse_payload[2] << 8)));
    }
    if (type == LINK_TYPE_ERROR && parse_len >= 1u)
    {
        evt->type = LINK_EVT_ERROR;
        evt->seq = seq;
        evt->error = parse_payload[0];
        return true;
    }
    return false;
}

static bool feed_byte(uint8_t b, link_event_t *evt)
{
    switch (parse_state)
    {
    case PARSE_LINE:
        if (b == 0xA5u)
        {
            line_len = 0u;
            parse_state = PARSE_SOF;
            return false;
        }
        if (b == '\n' || b == '\r')
        {
            if (line_len > 0u)
            {
                line_buf[line_len] = '\0';
                line_len = 0u;
                return handle_line(line_buf, evt);
            }
            return false;
        }
        if (b >= 0x20u && b < 0x7Fu)
        {
            if (line_len < (sizeof(line_buf) - 1u))
            {
                line_buf[line_len++] = (char)b;
            }
        }
        else
        {
            line_len = 0u;
        }
        return false;

    case PARSE_SOF:
        if (b == 0x5Au)
        {
            parse_hdr_cnt = 0u;
            parse_state = PARSE_HEADER;
        }
        else if (b >= 0x20u && b < 0x7Fu)
        {
            line_len = 0u;
            line_buf[line_len++] = (char)b;
            parse_state = PARSE_LINE;
        }
        else
        {
            parse_state = PARSE_LINE;
        }
        return false;

    case PARSE_HEADER:
        parse_hdr[parse_hdr_cnt++] = b;
        if (parse_hdr_cnt >= sizeof(parse_hdr))
        {
            if (parse_hdr[0] != 0x01u)
            {
                parse_state = PARSE_LINE;
                return false;
            }
            parse_len = (uint16_t)(parse_hdr[4] | ((uint16_t)parse_hdr[5] << 8));
            parse_payload_cnt = 0u;
            parse_crc_cnt = 0u;
            parse_crc_calc = crc16(parse_hdr, sizeof(parse_hdr));
            if (parse_len > sizeof(parse_payload))
            {
                parse_skip = parse_len;
                parse_state = PARSE_SKIP;
            }
            else if (parse_len == 0u)
            {
                parse_state = PARSE_CRC;
            }
            else
            {
                parse_state = PARSE_PAYLOAD;
            }
        }
        return false;

    case PARSE_PAYLOAD:
        parse_payload[parse_payload_cnt++] = b;
        parse_crc_calc = crc16_update(parse_crc_calc, b);
        if (parse_payload_cnt >= parse_len)
        {
            parse_state = PARSE_CRC;
        }
        return false;

    case PARSE_SKIP:
        parse_crc_calc = crc16_update(parse_crc_calc, b);
        if (parse_skip == 0u)
        {
            parse_state = PARSE_CRC;
        }
        else
        {
            parse_skip--;
        }
        return false;

    case PARSE_CRC:
        if (parse_crc_cnt == 0u)
        {
            parse_crc_recv = b;
            parse_crc_cnt = 1u;
            return false;
        }
        parse_crc_recv |= (uint16_t)b << 8;
        parse_state = PARSE_LINE;
        if (parse_len <= sizeof(parse_payload) && parse_crc_recv == parse_crc_calc)
        {
            return handle_binary(evt);
        }
        return false;

    default:
        parse_state = PARSE_LINE;
        return false;
    }
}

bool link_poll(link_event_t *evt)
{
    uint32_t head;
    bool got = false;

    head = LINK_RX_RING - __HAL_DMA_GET_COUNTER(&hdma_usart1_rx);
    head %= LINK_RX_RING;

    evt->type = LINK_EVT_NONE;

    while (rx_tail != head)
    {
        uint8_t b = rx_ring[rx_tail];
        rx_tail = (rx_tail + 1u) % LINK_RX_RING;
        if (!got && feed_byte(b, evt))
        {
            got = true;
        }
    }
    return got;
}
