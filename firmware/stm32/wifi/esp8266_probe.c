#include "esp8266_probe.h"

#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "esp8266_uart.h"
#include "link.h"

enum
{
    ESP_BOOT_BAUD = 74880,
    ESP_BOOT_WAIT_MS = 800,
    AT_TIMEOUT_MS = 500,
    VERSION_TIMEOUT_MS = 900,
};

static uint8_t reply[512];

void esp8266_probe_init(void)
{
    esp8266_uart_init();
}

static bool set_baud(uint32_t baud)
{
    if (esp8266_uart_set_baud(baud) != HAL_OK)
    {
        (void)link_send_text("WIFI,UART_INIT_ERROR\n");
        return false;
    }
    return true;
}

/* Buffer the module's burst before reporting it on USART1. */
static size_t receive_reply(uint32_t timeout_ms)
{
    const uint32_t start = HAL_GetTick();
    size_t len = 0;
    while (len < sizeof(reply) && HAL_GetTick() - start < timeout_ms)
    {
        if (HAL_UART_Receive(&esp8266_uart, &reply[len], 1, 10) == HAL_OK)
        {
            len++;
        }
    }
    return len;
}

static bool report_reply(size_t len, const char *label)
{
    char message[160];
    bool ok = false;
    size_t begin = 0;
    for (size_t end = 0; end < len; end++)
    {
        if (reply[end] != '\r' && reply[end] != '\n')
        {
            continue;
        }

        size_t count = end - begin;
        bool printable = count != 0 && count <= 128;
        for (size_t i = begin; printable && i < end; i++)
        {
            printable = reply[i] >= 32 && reply[i] < 127;
        }
        if (printable)
        {
            snprintf(message, sizeof(message), "WIFI,%s,%.*s\n",
                     label, (int)count, (const char *)&reply[begin]);
            (void)link_send_text(message);
            if (count == 2 && memcmp(&reply[begin], "OK", 2) == 0)
            {
                ok = true;
            }
        }
        begin = end + 1;
    }
    return ok;
}

static size_t send_command(const char *command, uint32_t timeout_ms)
{
    __HAL_UART_CLEAR_OREFLAG(&esp8266_uart);
    if (HAL_UART_Transmit(&esp8266_uart, (const uint8_t *)command, (uint16_t)strlen(command), 50) != HAL_OK)
    {
        (void)link_send_text("WIFI,UART_TX_ERROR\n");
        return 0;
    }
    return receive_reply(timeout_ms);
}

bool esp8266_probe_run(void)
{
    static const uint32_t rates[] = {115200, 9600, 57600, 38400, 19200, 230400};
    char message[88];
    (void)link_send_text("WIFI,PROBE,USART3,PB10_PB11\n");

    /* On this baseboard PE2 drives CHIP_EN and PG15 drives EX_RSTB. */
    esp8266_hold_reset();
    HAL_Delay(25);
    if (!set_baud(ESP_BOOT_BAUD))
    {
        (void)link_send_text("WIFI,PROBE_DONE\n");
        return false;
    }
    esp8266_release_reset();
    size_t len = receive_reply(ESP_BOOT_WAIT_MS);
    snprintf(message, sizeof(message), "WIFI,BOOT,baud=%u,rx=%u\n",
             (unsigned)ESP_BOOT_BAUD, (unsigned)len);
    (void)link_send_text(message);
    (void)report_reply(len, "BOOT_LINE");

    for (size_t i = 0; i < sizeof(rates) / sizeof(rates[0]); i++)
    {
        uint32_t baud = rates[i];
        if (!set_baud(baud))
        {
            continue;
        }
        len = send_command("AT\r\n", AT_TIMEOUT_MS);
        bool ok = report_reply(len, "AT_RX");
        snprintf(message, sizeof(message), "WIFI,%s,baud=%lu,rx=%u\n",
                 ok ? "AT_OK" : "AT_NO_OK", (unsigned long)baud, (unsigned)len);
        (void)link_send_text(message);
        if (ok)
        {
            len = send_command("AT+GMR\r\n", VERSION_TIMEOUT_MS);
            (void)report_reply(len, "GMR_RX");
            (void)link_send_text("WIFI,PROBE_DONE\n");
            return true;
        }
    }
    (void)link_send_text("WIFI,NO_AT_REPLY\n");
    (void)link_send_text("WIFI,PROBE_DONE\n");
    return false;
}
