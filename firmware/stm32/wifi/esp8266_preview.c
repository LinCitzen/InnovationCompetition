#include "esp8266_preview.h"

#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "esp8266_uart.h"
#include "link.h"
#include "usb_camera_uvc.h"

#define PREVIEW_SSID "STM32-Preview"
#define PREVIEW_PASSWORD "preview3588"
#define PREVIEW_IP "192.168.4.1"

enum
{
    BOOT_BAUD = 115200,
    PREVIEW_BAUD = 460800,
    RX_BYTES = 4096,
    CONNECTIONS = 5,
    HTTP_HEADER_BYTES = 192,
    SEND_CHUNK_BYTES = 1460,
    AT_OK = 1u << 0,
    AT_PROMPT = 1u << 1,
    AT_SENT = 1u << 2,
    AT_ERROR = 1u << 3,
};

typedef enum
{
    HTTP_NONE,
    HTTP_PAGE,
    HTTP_FRAME,
    HTTP_OTHER,
} route_t;

typedef struct
{
    char first_line[64];
    unsigned first_line_bytes;
    uint32_t end_window;
    route_t route;
    bool ready;
    bool answered;
} request_t;

static const char page[] =
    "<!doctype html><html lang=zh-CN><meta charset=utf-8>"
    "<meta name=viewport content=\"width=device-width,initial-scale=1\">"
    "<title>工位相机</title>"
    "<style>body{font:16px system-ui;margin:0;background:#14171b;color:#edf0f5}"
    "main{width:min(86vw,480px);margin:48px auto}"
    "h1{margin:0 0 16px;font-size:24px}canvas{display:block;width:100%;aspect-ratio:1;"
    "background:#090b0d;image-rendering:pixelated;border-radius:8px}"
    "p{color:#b9c3d1;min-height:24px}</style>"
    "<main><h1>工位相机</h1><canvas id=frame width=64 height=64 aria-label=\"相机灰度画面\"></canvas>"
    "<p id=status role=status>正在等待画面…</p></main>"
    "<script>"
    "const ctx=document.querySelector('#frame').getContext('2d');"
    "const statusEl=document.querySelector('#status'),image=ctx.createImageData(64,64);"
    "let frames=0,previous=0;"
    "async function update(){"
      "const start=performance.now(),controller=new AbortController();"
      "const timer=setTimeout(()=>controller.abort(),4500);"
      "let interval=250;"
      "try{const res=await fetch('/frame',{cache:'no-store',signal:controller.signal});"
      "if(!res.ok)throw Error();"
      "const gray=new Uint8Array(await res.arrayBuffer());"
      "if(gray.length!==4096)throw Error();"
      "for(let i=0;i<gray.length;i++){const j=i*4;"
        "image.data[j]=image.data[j+1]=image.data[j+2]=gray[i];image.data[j+3]=255;}"
      "ctx.putImageData(image,0,0);"
      "const now=performance.now();"
      "const rate=previous?' · '+(1000/(now-previous)).toFixed(1)+' fps':'';"
      "statusEl.textContent='64 × 64 灰度 · 已接收 '+(++frames)+' 帧'+rate;"
      "previous=now;"
      "}catch{"
        "statusEl.textContent='等待相机画面，正在重试…';"
        "previous=0;interval=1000;"
      "}finally{"
        "clearTimeout(timer);setTimeout(update,Math.max(0,interval-performance.now()+start));"
      "}"
    "}update();"
    "</script></html>";

_Static_assert(LINK_IMG_W == 64u && LINK_IMG_H == 64u, "preview page expects 64x64");
_Static_assert(sizeof(page) <= LINK_IMG_BYTES, "preview response buffer is too small");

static volatile uint8_t rx_ring[RX_BYTES];
static volatile unsigned rx_head;
static volatile unsigned rx_tail;
static volatile bool rx_overflow;
static char at_line[96];
static unsigned at_line_bytes;
static bool at_line_long;
static unsigned at_replies;
static unsigned ipd_connection;
static unsigned ipd_remaining;
static request_t requests[CONNECTIONS];
static bool listening;

static struct
{
    uint8_t data[HTTP_HEADER_BYTES + LINK_IMG_BYTES];
    uint16_t length;
    uint16_t sent;
    unsigned connection;
    bool image;
} response;

void USART3_IRQHandler(void)
{
    USART_TypeDef *uart = esp8266_uart.Instance;
    uint32_t status = uart->SR;
    if ((status & (USART_SR_RXNE | USART_SR_ORE)) == 0u)
    {
        return;
    }

    /* Reading SR and then DR clears ORE on STM32F407. */
    uint8_t byte = (uint8_t)uart->DR;
    if ((status & USART_SR_ORE) != 0u)
    {
        rx_overflow = true;
    }
    if ((status & USART_SR_RXNE) != 0u)
    {
        unsigned next = (rx_head + 1u) % RX_BYTES;
        if (next == rx_tail)
        {
            rx_overflow = true;
        }
        else
        {
            rx_ring[rx_head] = byte;
            rx_head = next;
        }
    }
}

static void receive_http(request_t *request, uint8_t byte)
{
    if (request->ready || request->answered)
    {
        return;
    }
    if (request->route == HTTP_NONE)
    {
        if (byte == '\n')
        {
            if (strncmp(request->first_line, "GET / HTTP/", 11) == 0)
            {
                request->route = HTTP_PAGE;
            }
            else if (strncmp(request->first_line, "GET /frame HTTP/", 16) == 0)
            {
                request->route = HTTP_FRAME;
            }
            else
            {
                request->route = HTTP_OTHER;
            }
        }
        else if (request->first_line_bytes < sizeof(request->first_line) - 1u)
        {
            request->first_line[request->first_line_bytes++] = (char)byte;
        }
    }
    request->end_window = (request->end_window << 8) | byte;
    request->ready = request->end_window == 0x0d0a0d0au && request->route != HTTP_NONE;
}

static void receive_at_line(void)
{
    at_line[at_line_bytes] = '\0';
    if (strcmp(at_line, "OK") == 0)
    {
        at_replies |= AT_OK;
    }
    else if (strcmp(at_line, "SEND OK") == 0)
    {
        at_replies |= AT_SENT;
    }
    else if (strcmp(at_line, "ERROR") == 0 || strcmp(at_line, "FAIL") == 0 ||
             strcmp(at_line, "SEND FAIL") == 0 || strncmp(at_line, "busy", 4) == 0 ||
             strcmp(at_line, "link is not valid") == 0)
    {
        at_replies |= AT_ERROR;
    }
    else if (at_line[0] >= '0' && at_line[0] < '0' + CONNECTIONS &&
             (strcmp(at_line + 1, ",CONNECT") == 0 || strcmp(at_line + 1, ",CLOSED") == 0))
    {
        unsigned connection = (unsigned)(at_line[0] - '0');
        requests[connection] = (request_t){0};
        if (response.connection == connection)
        {
            response.length = 0u;
        }
    }
}

static bool start_ipd(void)
{
    if (at_line_bytes < 8u || strncmp(at_line, "+IPD,", 5) != 0 ||
        at_line[5] < '0' || at_line[5] >= '0' + CONNECTIONS ||
        at_line[6] != ',')
    {
        return false;
    }
    unsigned length = 0;
    for (unsigned i = 7; i < at_line_bytes; ++i)
    {
        if (at_line[i] < '0' || at_line[i] > '9' || length > 6553u)
        {
            return false;
        }
        length = length * 10u + (unsigned)(at_line[i] - '0');
    }
    ipd_connection = (unsigned)(at_line[5] - '0');
    ipd_remaining = length;
    at_line_bytes = 0u;
    return true;
}

static void receive_uart(void)
{
    while (rx_tail != rx_head)
    {
        uint8_t byte = rx_ring[rx_tail];
        rx_tail = (rx_tail + 1u) % RX_BYTES;
        if (ipd_remaining != 0u)
        {
            --ipd_remaining;
            receive_http(&requests[ipd_connection], byte);
        }
        else if (byte == '\n')
        {
            if (!at_line_long)
            {
                receive_at_line();
            }
            at_line_bytes = 0u;
            at_line_long = false;
        }
        else if (!at_line_long && byte == ':' && start_ipd())
        {
            /* The following bytes are TCP payload, including any newlines. */
        }
        else if (!at_line_long && byte == '>' && at_line_bytes == 0u)
        {
            at_replies |= AT_PROMPT;
        }
        else if (byte != '\r' && (byte != ' ' || at_line_bytes != 0u))
        {
            if (at_line_bytes < sizeof(at_line) - 1u)
            {
                at_line[at_line_bytes++] = (char)byte;
            }
            else
            {
                at_line_long = true;
            }
        }
    }
}

static bool wait_at(unsigned expected, uint32_t timeout_ms)
{
    uint32_t start = HAL_GetTick();
    do
    {
        receive_uart();
        if (rx_overflow || (at_replies & AT_ERROR) != 0u)
        {
            return false;
        }
        if ((at_replies & expected) != 0u)
        {
            return true;
        }
    } while (HAL_GetTick() - start < timeout_ms);
    return false;
}

static bool at_command(const char *command, unsigned expected, uint32_t timeout_ms)
{
    receive_uart();
    at_replies = 0;
    return HAL_UART_Transmit(&esp8266_uart, (const uint8_t *)command,
                             (uint16_t)strlen(command), 50) == HAL_OK &&
           wait_at(expected, timeout_ms);
}

static bool set_uart_baud(uint32_t baud)
{
    __HAL_UART_DISABLE_IT(&esp8266_uart, UART_IT_RXNE);
    if (esp8266_uart_set_baud(baud) != HAL_OK)
    {
        return false;
    }
    rx_tail = rx_head;
    rx_overflow = false;
    at_line_bytes = 0;
    at_line_long = false;
    ipd_remaining = 0;
    __HAL_UART_ENABLE_IT(&esp8266_uart, UART_IT_RXNE);
    return true;
}

static bool boot_at(void)
{
    esp8266_hold_reset();
    HAL_Delay(25);
    if (!set_uart_baud(BOOT_BAUD))
    {
        return false;
    }
    esp8266_release_reset();
    HAL_Delay(800);
    rx_tail = rx_head;
    rx_overflow = false;
    return at_command("AT\r\n", AT_OK, 500) || at_command("AT\r\n", AT_OK, 500);
}

static bool prepare_uart(void)
{
    if (!boot_at())
    {
        return false;
    }

    /* The command is volatile. Reset the module to recover its boot baud. */
    (void)at_command("AT+UART_CUR=460800,8,1,0,0\r\n", AT_OK, 150);
    HAL_Delay(80);
    if (set_uart_baud(PREVIEW_BAUD) && at_command("AT\r\n", AT_OK, 300))
    {
        (void)link_send_text("WIFI,UART,baud=460800\n");
        return true;
    }
    if (boot_at())
    {
        (void)link_send_text("WIFI,UART,baud=115200\n");
        return true;
    }
    return false;
}

static void stop_preview(void)
{
    listening = false;
    __HAL_UART_DISABLE_IT(&esp8266_uart, UART_IT_RXNE);
    esp8266_hold_reset();
}

void esp8266_preview_init(void)
{
    static const struct
    {
        const char *command;
        const char *stage;
    } setup[] = {
        {"ATE0\r\n", "ECHO"},
        {"AT+CWMODE_CUR=2\r\n", "MODE"},
        {"AT+CWSAP_CUR=\"" PREVIEW_SSID "\",\"" PREVIEW_PASSWORD "\",6,3\r\n", "AP"},
        {"AT+CIPAP_CUR=\"" PREVIEW_IP "\"\r\n", "IP"},
        {"AT+CWDHCP_CUR=0,1\r\n", "DHCP"},
        {"AT+CIPMODE=0\r\n", "TCP_MODE"},
        {"AT+CIPMUX=1\r\n", "TCP_MUX"},
        {"AT+CIPSERVER=1,80\r\n", "SERVER"},
        {"AT+CIPSTO=10\r\n", "TIMEOUT"},
    };

    esp8266_uart_init();
    HAL_NVIC_SetPriority(USART3_IRQn, 8, 0);
    HAL_NVIC_EnableIRQ(USART3_IRQn);
    if (!prepare_uart())
    {
        (void)link_send_text("WIFI,PREVIEW_ERROR,AT\n");
        stop_preview();
        return;
    }

    for (unsigned i = 0; i < sizeof(setup) / sizeof(setup[0]); ++i)
    {
        if (!at_command(setup[i].command, AT_OK, 1500))
        {
            char log[48];
            snprintf(log, sizeof(log), "WIFI,PREVIEW_ERROR,%s\n", setup[i].stage);
            (void)link_send_text(log);
            stop_preview();
            return;
        }
    }
    listening = true;
    (void)link_send_text("WIFI,AP_READY," PREVIEW_SSID ",http://" PREVIEW_IP "/\n");
}

static void queue_response(unsigned connection)
{
    request_t *request = &requests[connection];
    const char *status = "200 OK";
    const char *type = "text/html; charset=utf-8";
    const uint8_t *body = (const uint8_t *)page;
    unsigned body_bytes = sizeof(page) - 1u;
    bool image = false;

    if (request->route == HTTP_FRAME)
    {
        if (usb_camera_uvc_capture(response.data + HTTP_HEADER_BYTES))
        {
            type = "application/octet-stream";
            body = response.data + HTTP_HEADER_BYTES;
            body_bytes = LINK_IMG_BYTES;
            image = true;
        }
        else
        {
            status = "503 Service Unavailable";
            type = "text/plain";
            body = (const uint8_t *)"Camera unavailable\n";
            body_bytes = sizeof("Camera unavailable\n") - 1u;
        }
    }
    else if (request->route != HTTP_PAGE)
    {
        status = "404 Not Found";
        type = "text/plain";
        body = (const uint8_t *)"Not found\n";
        body_bytes = sizeof("Not found\n") - 1u;
    }

    unsigned header_bytes = (unsigned)snprintf((char *)response.data, HTTP_HEADER_BYTES,
              "HTTP/1.0 %s\r\nContent-Type: %s\r\nContent-Length: %u\r\n"
              "Connection: close\r\nCache-Control: no-store\r\n\r\n", status, type, body_bytes);
    if (header_bytes >= HTTP_HEADER_BYTES)
    {
        return;
    }

    memmove(response.data + header_bytes, body, body_bytes);
    request->answered = true;
    response.connection = connection;
    response.sent = 0;
    response.length = (uint16_t)(header_bytes + body_bytes);
    response.image = image;
}

static bool send_response_chunk(unsigned connection, unsigned count)
{
    char command[32];
    snprintf(command, sizeof(command), "AT+CIPSEND=%u,%u\r\n", connection, count);
    if (!at_command(command, AT_PROMPT, 350))
    {
        return false;
    }
    at_replies = 0;
    return HAL_UART_Transmit(&esp8266_uart, response.data + response.sent,
                             (uint16_t)count, 220) == HAL_OK &&
           wait_at(AT_SENT, 500);
}

void esp8266_preview_poll(bool capture_allowed)
{
    if (!listening)
    {
        return;
    }
    receive_uart();
    if (rx_overflow)
    {
        (void)link_send_text("WIFI,PREVIEW_ERROR,RX_OVERFLOW\n");
        stop_preview();
        return;
    }
    if (!capture_allowed)
    {
        return;
    }

    if (response.length != 0u)
    {
        unsigned connection = response.connection;
        unsigned left = (unsigned)(response.length - response.sent);
        unsigned count = left < SEND_CHUNK_BYTES ? left : SEND_CHUNK_BYTES;
        bool sent = send_response_chunk(connection, count);
        if (response.length != 0u)
        {
            response.sent += sent ? count : 0u;
            if (!sent || response.sent == response.length)
            {
                response.length = 0u;
                char close[24];
                snprintf(close, sizeof(close), "AT+CIPCLOSE=%u\r\n", connection);
                (void)at_command(close, AT_OK, 200);
                if (sent && response.image)
                {
                    (void)link_send_text("WIFI,FRAME_SENT,64x64\n");
                }
            }
        }
        return;
    }

    for (unsigned i = 0; i < CONNECTIONS; ++i)
    {
        if (requests[i].ready && !requests[i].answered)
        {
            queue_response(i);
            break;
        }
    }
}
