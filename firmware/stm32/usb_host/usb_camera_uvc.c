#include "usb_camera_uvc.h"

#include <stdio.h>
#include <string.h>

#include "stm32f4xx_hal.h"
#include "usbh_core.h"

enum
{
    USB_CLASS_VIDEO = 0x0e,
    UVC_SUBCLASS_CONTROL = 1,
    UVC_SUBCLASS_STREAMING = 2,
    UVC_DESC_INTERFACE = 0x24,
    UVC_VC_HEADER = 1,
    UVC_VS_FORMAT_UNCOMPRESSED = 4,
    UVC_VS_FRAME_UNCOMPRESSED = 5,
    UVC_SET_CUR = 0x01,
    UVC_GET_CUR = 0x81,
    UVC_PROBE_CONTROL = 1,
    UVC_COMMIT_CONTROL = 2,
    UVC_PAYLOAD_FID = 1u << 0,
    UVC_PAYLOAD_EOF = 1u << 1,
    UVC_PAYLOAD_ERROR = 1u << 6,
    UVC_MAX_HEADER_BYTES = 12,
    UVC_MAX_PACKET_BYTES = 800, /* USB OTG FS Rx FIFO budget in usb_host_port.c */
    UVC_WIDTH = 160,
    UVC_HEIGHT = 120,
    UVC_FPS = 10,
    UVC_INTERVAL = 10000000 / UVC_FPS, /* 100 ns units */
    UVC_FRAME_BYTES = UVC_WIDTH * UVC_HEIGHT * 2,
    UVC_NO_PIPE = 0xff,
    UVC_REQUEST_TIMEOUT_MS = 1000,
    UVC_CAPTURE_TIMEOUT_MS = 1000,
    UVC_URB_TIMEOUT_MS = 8,
    UVC_REOPEN_DELAY_MS = 2,
};

typedef enum
{
    SET_PROBE,
    READ_PROBE,
    SET_COMMIT,
    SELECT_ALTERNATE,
} uvc_setup_step_t;

static USBH_HandleTypeDef host;
static bool started;
static struct
{
    uint8_t interface_number;
    uint8_t format;
    uint8_t frame;
    uint8_t control_size;
    uint8_t alternate;
    uint8_t endpoint;
    uint16_t packet_size;
    uint8_t pipe;
    uvc_setup_step_t step;
    uint32_t step_tick;
    uint32_t submit_frame;
    uint32_t pipe_tick;
    bool ready;
    bool pending;
    bool reopening;
} stream;

static struct
{
    bool requested;
    bool have_fid;
    uint8_t fid;
    bool previous_eof;
    bool assembling;
    bool complete;
    uint32_t frame_bytes;
    uint32_t packets;
    uint32_t errors;
} capture;

static _Alignas(4) uint8_t control[48];
static _Alignas(4) uint8_t packet[UVC_MAX_PACKET_BYTES];
static uint8_t luma[UVC_WIDTH * UVC_HEIGHT];

static uint16_t read_u16(const uint8_t *p)
{
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static uint32_t read_u32(const uint8_t *p)
{
    return (uint32_t)read_u16(p) | ((uint32_t)read_u16(p + 2) << 16);
}

static void write_u32(uint8_t *p, uint32_t value)
{
    p[0] = (uint8_t)value;
    p[1] = (uint8_t)(value >> 8);
    p[2] = (uint8_t)(value >> 16);
    p[3] = (uint8_t)(value >> 24);
}

static bool select_profile(USBH_HandleTypeDef *active_host)
{
    static const uint8_t yuy2_guid[] = {
        'Y', 'U', 'Y', '2', 0, 0, 0x10, 0, 0x80, 0, 0, 0xaa, 0, 0x38, 0x9b, 0x71,
    };
    const uint8_t *d = active_host->device.CfgDesc_Raw;
    uint16_t length = active_host->device.CfgDesc.wTotalLength;
    if (active_host->device.speed != USBH_SPEED_FULL ||
        length > sizeof(active_host->device.CfgDesc_Raw))
    {
        return false;
    }

    uint8_t interface_number = 0;
    uint8_t subclass = 0;
    uint8_t yuy2_format = 0;
    const uint8_t *end = d + length;
    for (; d < end; d += d[0])
    {
        if (end - d < 2 || d[0] < 2 || d[0] > end - d)
        {
            return false;
        }
        if (d[1] == USB_DESC_TYPE_INTERFACE && d[0] >= 9)
        {
            interface_number = d[2];
            subclass = d[5] == USB_CLASS_VIDEO && d[3] == 0 ? d[6] : 0;
            yuy2_format = 0;
            continue;
        }
        if (d[1] != UVC_DESC_INTERFACE || d[0] < 3)
        {
            continue;
        }

        if (subclass == UVC_SUBCLASS_CONTROL && d[2] == UVC_VC_HEADER && d[0] >= 5)
        {
            uint16_t version = read_u16(d + 3);
            stream.control_size = version >= 0x0150 ? 48 : version >= 0x0110 ? 34 : 26;
        }
        else if (subclass == UVC_SUBCLASS_STREAMING && d[2] == UVC_VS_FORMAT_UNCOMPRESSED)
        {
            yuy2_format = 0;
            if (d[0] >= 27 && d[21] == 16 && memcmp(d + 5, yuy2_guid, sizeof(yuy2_guid)) == 0)
            {
                yuy2_format = d[3];
            }
        }
        else if (subclass == UVC_SUBCLASS_STREAMING && d[2] == UVC_VS_FRAME_UNCOMPRESSED &&
                 d[0] >= 26 && yuy2_format != 0 && stream.frame == 0 &&
                 read_u16(d + 5) == UVC_WIDTH && read_u16(d + 7) == UVC_HEIGHT &&
                 read_u32(d + 17) == UVC_FRAME_BYTES && read_u32(d + 21) == UVC_INTERVAL)
        {
            stream.interface_number = interface_number;
            stream.format = yuy2_format;
            stream.frame = d[3];
        }
    }
    return stream.control_size != 0 && stream.frame != 0;
}

/* select_profile has already checked the descriptor boundaries. */
static bool select_endpoint(USBH_HandleTypeDef *active_host, uint32_t payload_bytes)
{
    const uint32_t minimum = (UVC_FRAME_BYTES * UVC_FPS + 999u) / 1000u + UVC_MAX_HEADER_BYTES;
    if (payload_bytes < minimum)
    {
        payload_bytes = minimum;
    }

    const uint8_t *d = active_host->device.CfgDesc_Raw;
    const uint8_t *end = d + active_host->device.CfgDesc.wTotalLength;
    uint8_t alternate = 0;
    for (; d < end; d += d[0])
    {
        if (d[1] == USB_DESC_TYPE_INTERFACE && d[0] >= 9)
        {
            alternate = d[2] == stream.interface_number && d[5] == USB_CLASS_VIDEO &&
                        d[6] == UVC_SUBCLASS_STREAMING ? d[3] : 0;
        }
        else if (alternate != 0 && d[1] == USB_DESC_TYPE_ENDPOINT && d[0] >= 7 &&
                 (d[2] & USB_D2H) != 0 && (d[3] & 3u) == USBH_EP_ISO && d[6] == 1)
        {
            uint16_t size = read_u16(d + 4) & 0x7ffu;
            if (size >= payload_bytes && size <= UVC_MAX_PACKET_BYTES &&
                (stream.packet_size == 0 || size < stream.packet_size))
            {
                stream.packet_size = size;
                stream.alternate = alternate;
                stream.endpoint = d[2];
            }
        }
    }
    return stream.packet_size != 0;
}

static USBH_StatusTypeDef init_class(USBH_HandleTypeDef *active_host)
{
    memset(&stream, 0, sizeof(stream));
    stream.pipe = UVC_NO_PIPE;
    if (!select_profile(active_host))
    {
        (void)link_send_text("USBHOST,PROFILE_UNSUPPORTED,need=FS_YUY2_160x120_10fps\n");
        return USBH_FAIL;
    }

    memset(control, 0, sizeof(control));
    control[0] = 1; /* bmHint: keep the requested frame interval. */
    control[2] = stream.format;
    control[3] = stream.frame;
    write_u32(control + 4, UVC_INTERVAL);
    write_u32(control + 18, UVC_FRAME_BYTES);

    char line[88];
    snprintf(line, sizeof(line), "USBHOST,UVC_PROFILE,if=%u,format=%u,frame=%u,ctrl_bytes=%u\n",
             stream.interface_number, stream.format, stream.frame, stream.control_size);
    (void)link_send_text(line);
    stream.step_tick = HAL_GetTick();
    return USBH_OK;
}

static USBH_StatusTypeDef deinit_class(USBH_HandleTypeDef *active_host)
{
    if (stream.pipe != UVC_NO_PIPE)
    {
        /* ST USBH stops the host channels before calling DeInit on disconnect. */
        (void)USBH_FreePipe(active_host, stream.pipe);
        stream.pipe = UVC_NO_PIPE;
    }
    stream.ready = false;
    stream.pending = false;
    return USBH_OK;
}

static USBH_StatusTypeDef probe_or_commit(USBH_HandleTypeDef *active_host)
{
    if (active_host->RequestState == CMD_SEND)
    {
        bool reading = stream.step == READ_PROBE;
        uint8_t selector = stream.step == SET_COMMIT ? UVC_COMMIT_CONTROL : UVC_PROBE_CONTROL;
        active_host->Control.setup.b.bmRequestType =
            (reading ? USB_D2H : USB_H2D) | USB_REQ_TYPE_CLASS | USB_REQ_RECIPIENT_INTERFACE;
        active_host->Control.setup.b.bRequest = reading ? UVC_GET_CUR : UVC_SET_CUR;
        active_host->Control.setup.b.wValue.w = (uint16_t)selector << 8;
        active_host->Control.setup.b.wIndex.w = stream.interface_number;
        active_host->Control.setup.b.wLength.w = stream.control_size;
        if (reading)
        {
            memset(control, 0, sizeof(control));
        }
    }
    return USBH_CtlReq(active_host, control, stream.control_size);
}

static USBH_StatusTypeDef open_stream_pipe(USBH_HandleTypeDef *active_host)
{
    return USBH_LL_OpenPipe(active_host, stream.pipe, stream.endpoint,
                            active_host->device.address, active_host->device.speed,
                            USBH_EP_ISO, stream.packet_size);
}

static USBH_StatusTypeDef setup_stream(USBH_HandleTypeDef *active_host)
{
    static const char *const steps[] = {"SET_PROBE", "GET_PROBE", "COMMIT", "SET_INTERFACE"};
    unsigned control_state = active_host->Control.state;
    USBH_StatusTypeDef status = stream.step == SELECT_ALTERNATE ?
        USBH_SetInterface(active_host, stream.interface_number, stream.alternate) :
        probe_or_commit(active_host);
    char line[120];

    if (status == USBH_BUSY && HAL_GetTick() - stream.step_tick < UVC_REQUEST_TIMEOUT_MS)
    {
        return USBH_BUSY;
    }
    if (status != USBH_OK)
    {
        snprintf(line, sizeof(line), "USBHOST,UVC_SETUP_ERROR,stage=%s,status=%u,ctrl_state=%u\n",
                 steps[stream.step], (unsigned)status, control_state);
        (void)link_send_text(line);
        return USBH_FAIL;
    }
    if (stream.step == READ_PROBE)
    {
        uint32_t frame_bytes = read_u32(control + 18);
        uint32_t payload_bytes = read_u32(control + 22);
        if (USBH_LL_GetLastXferSize(active_host, active_host->Control.pipe_in) != stream.control_size ||
            control[2] != stream.format || control[3] != stream.frame ||
            read_u32(control + 4) != UVC_INTERVAL ||
            (frame_bytes != 0 && frame_bytes != UVC_FRAME_BYTES) ||
            !select_endpoint(active_host, payload_bytes))
        {
            snprintf(line, sizeof(line), "USBHOST,PROBE_UNSUPPORTED,format=%u,frame=%u,interval=%lu,"
                     "frame_bytes=%lu,payload=%lu\n", control[2], control[3],
                     (unsigned long)read_u32(control + 4), (unsigned long)frame_bytes,
                     (unsigned long)payload_bytes);
            (void)link_send_text(line);
            return USBH_FAIL;
        }
        if (frame_bytes == 0)
        {
            write_u32(control + 18, UVC_FRAME_BYTES);
        }
        if (payload_bytes == 0)
        {
            write_u32(control + 22, stream.packet_size);
        }
    }
    if (stream.step != SELECT_ALTERNATE)
    {
        stream.step++;
        stream.step_tick = HAL_GetTick();
        return USBH_BUSY;
    }

    stream.pipe = USBH_AllocPipe(active_host, stream.endpoint);
    if (stream.pipe == UVC_NO_PIPE || open_stream_pipe(active_host) != USBH_OK)
    {
        (void)deinit_class(active_host);
        (void)link_send_text("USBHOST,STREAM_PIPE_ERROR\n");
        return USBH_FAIL;
    }
    stream.ready = true;
    stream.submit_frame = active_host->Timer - 1u;
    snprintf(line, sizeof(line), "USBHOST,UVC_READY,160x120,YUY2,10fps,alt=%u,ep=0x%02x,packet=%u\n",
             stream.alternate, stream.endpoint, stream.packet_size);
    (void)link_send_text(line);
    (void)link_send_text("READY\n");
    return USBH_OK;
}

static void discard_frame(void)
{
    if (capture.requested)
    {
        capture.assembling = false;
        capture.errors++;
    }
}

static void receive_packet(uint32_t size)
{
    if (!capture.requested || capture.complete || size == 0)
    {
        return;
    }
    capture.packets++;
    if (size > stream.packet_size || size < 2 || packet[0] < 2 || packet[0] > size)
    {
        discard_frame();
        return;
    }

    uint8_t flags = packet[1];
    uint8_t fid = flags & UVC_PAYLOAD_FID;
    bool new_fid = capture.have_fid && fid != capture.fid;
    if (new_fid && capture.assembling && capture.frame_bytes == UVC_FRAME_BYTES)
    {
        capture.complete = true;
        return;
    }
    if (new_fid || capture.previous_eof)
    {
        capture.assembling = true;
        capture.frame_bytes = 0;
    }
    capture.have_fid = true;
    capture.fid = fid;
    capture.previous_eof = (flags & UVC_PAYLOAD_EOF) != 0;
    if ((flags & UVC_PAYLOAD_ERROR) != 0)
    {
        discard_frame();
        return;
    }
    if (!capture.assembling)
    {
        return;
    }

    uint32_t bytes = size - packet[0];
    if (bytes > UVC_FRAME_BYTES - capture.frame_bytes)
    {
        discard_frame();
        return;
    }
    const uint8_t *payload = packet + packet[0];
    /* YUY2 is Y0 U Y1 V. Use the frame offset even when an ISO packet ends
       halfway through a pixel. */
    for (uint32_t i = capture.frame_bytes & 1u; i < bytes; i += 2u)
    {
        luma[(capture.frame_bytes + i) / 2u] = payload[i];
    }
    capture.frame_bytes += bytes;
    if (capture.previous_eof)
    {
        capture.complete = capture.frame_bytes == UVC_FRAME_BYTES;
        capture.assembling = false;
    }
}

static USBH_StatusTypeDef poll_stream(USBH_HandleTypeDef *active_host)
{
    if (!stream.ready)
    {
        return USBH_OK;
    }
    if (stream.reopening)
    {
        if (HAL_GetTick() - stream.pipe_tick < UVC_REOPEN_DELAY_MS)
        {
            return USBH_OK;
        }
        stream.reopening = false;
        if (open_stream_pipe(active_host) != USBH_OK)
        {
            (void)deinit_class(active_host);
            (void)link_send_text("USBHOST,STREAM_PIPE_ERROR\n");
            return USBH_FAIL;
        }
    }
    if (stream.pending)
    {
        USBH_URBStateTypeDef state = USBH_LL_GetURBState(active_host, stream.pipe);
        if (state == USBH_URB_IDLE)
        {
            if (HAL_GetTick() - stream.pipe_tick >= UVC_URB_TIMEOUT_MS)
            {
                discard_frame();
                stream.pending = false;
                (void)USBH_LL_ClosePipe(active_host, stream.pipe);
                stream.pipe_tick = HAL_GetTick();
                stream.reopening = true;
            }
            return USBH_OK;
        }
        stream.pending = false;
        if (state == USBH_URB_DONE)
        {
            receive_packet(USBH_LL_GetLastXferSize(active_host, stream.pipe));
        }
        else
        {
            discard_frame();
        }
    }

    if (active_host->Timer != stream.submit_frame)
    {
        stream.submit_frame = active_host->Timer;
        if (USBH_LL_SubmitURB(active_host, stream.pipe, 1, USBH_EP_ISO, USBH_PID_DATA,
                              packet, stream.packet_size, 0) == USBH_OK)
        {
            stream.pending = true;
            stream.pipe_tick = HAL_GetTick();
        }
        else
        {
            discard_frame();
        }
    }
    return USBH_OK;
}

static USBH_ClassTypeDef uvc_class = {
    .Name = "UVC",
    .ClassCode = USB_CLASS_VIDEO,
    .Init = init_class,
    .DeInit = deinit_class,
    .Requests = setup_stream,
    .BgndProcess = poll_stream,
};

static void on_host_event(USBH_HandleTypeDef *active_host, uint8_t event)
{
    (void)active_host;
    switch (event)
    {
    case HOST_USER_CONNECTION:
        (void)link_send_text("USBHOST,ATTACHED\n");
        break;
    case HOST_USER_DISCONNECTION:
        (void)link_send_text("USBHOST,DISCONNECTED\n");
        break;
    case HOST_USER_UNRECOVERED_ERROR:
        (void)link_send_text("USBHOST,CONTROL_ERROR\n");
        break;
    default:
        break;
    }
}

void usb_camera_uvc_init(void)
{
    (void)USBH_Init(&host, on_host_event, 0);
    if (host.pData == NULL || USBH_RegisterClass(&host, &uvc_class) != USBH_OK ||
        USBH_Start(&host) != USBH_OK)
    {
        (void)link_send_text("USBHOST,INIT_ERROR\n");
        return;
    }
    started = true;
}

void usb_camera_uvc_poll(void)
{
    if (started)
    {
        (void)USBH_Process(&host);
    }
}

bool usb_camera_uvc_ready(void)
{
    return stream.ready;
}

static void resize_center_crop(uint8_t gray[LINK_IMG_BYTES])
{
    const unsigned left = (UVC_WIDTH - UVC_HEIGHT) / 2u;
    for (unsigned y = 0; y < LINK_IMG_H; y++)
    {
        unsigned y0 = y * UVC_HEIGHT / LINK_IMG_H;
        unsigned y1 = (y + 1u) * UVC_HEIGHT / LINK_IMG_H;
        for (unsigned x = 0; x < LINK_IMG_W; x++)
        {
            unsigned x0 = left + x * UVC_HEIGHT / LINK_IMG_W;
            unsigned x1 = left + (x + 1u) * UVC_HEIGHT / LINK_IMG_W;
            unsigned sum = 0;
            for (unsigned row = y0; row < y1; row++)
            {
                for (unsigned col = x0; col < x1; col++)
                {
                    sum += luma[row * UVC_WIDTH + col];
                }
            }
            gray[y * LINK_IMG_W + x] = (uint8_t)(sum / ((x1 - x0) * (y1 - y0)));
        }
    }
}

bool usb_camera_uvc_capture(uint8_t gray[LINK_IMG_BYTES])
{
    if (!stream.ready)
    {
        (void)link_send_text("USBHOST,CAMERA_NOT_READY\n");
        return false;
    }

    memset(&capture, 0, sizeof(capture));
    capture.requested = true;
    uint32_t started_at = HAL_GetTick();
    while (!capture.complete && stream.ready && HAL_GetTick() - started_at < UVC_CAPTURE_TIMEOUT_MS)
    {
        usb_camera_uvc_poll();
    }
    capture.requested = false;

    if (!capture.complete)
    {
        char line[112];
        snprintf(line, sizeof(line), "USBHOST,CAPTURE_FAILED,packets=%lu,frame_bytes=%lu,errors=%lu\n",
                 (unsigned long)capture.packets, (unsigned long)capture.frame_bytes,
                 (unsigned long)capture.errors);
        (void)link_send_text(line);
        return false;
    }

    resize_center_crop(gray);
    return true;
}
