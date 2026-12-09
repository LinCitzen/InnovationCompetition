#include "usb_camera_probe.h"

#include "link.h"
#include "usbh_core.h"

#include <stdbool.h>
#include <stdio.h>

enum
{
    USB_CLASS_VIDEO = 0x0e,
    USB_SUBCLASS_VIDEO_STREAMING = 0x02,
    USB_DESC_TYPE_CLASS_INTERFACE = 0x24,
    VS_FORMAT_UNCOMPRESSED = 0x04,
    VS_FRAME_UNCOMPRESSED = 0x05,
    VS_FORMAT_MJPEG = 0x06,
    VS_FRAME_MJPEG = 0x07,
};

static USBH_HandleTypeDef host;
static bool started;
static bool configured;

static unsigned read_u16(const uint8_t *data)
{
    return (unsigned)data[0] | ((unsigned)data[1] << 8);
}

static uint32_t read_u32(const uint8_t *data)
{
    return (uint32_t)read_u16(data) | ((uint32_t)read_u16(data + 2) << 16);
}

static void report_formats(const uint8_t *descriptor, unsigned length)
{
    char line[128];
    bool video_streaming = false;
    unsigned interface = 0;
    unsigned alternate = 0;
    unsigned format = 0;

    while (length >= 2)
    {
        unsigned size = descriptor[0];
        if (size < 2 || size > length)
        {
            (void)link_send_text("USBHOST,DESCRIPTOR_TRUNCATED\n");
            break;
        }

        if (descriptor[1] == USB_DESC_TYPE_INTERFACE && size >= 9)
        {
            interface = descriptor[2];
            alternate = descriptor[3];
            format = 0;
            video_streaming = descriptor[5] == USB_CLASS_VIDEO &&
                              descriptor[6] == USB_SUBCLASS_VIDEO_STREAMING;
            if (descriptor[5] == USB_CLASS_VIDEO)
            {
                snprintf(line, sizeof(line), "USBHOST,VIDEO_INTERFACE,if=%u,alt=%u,subclass=%u\n",
                         interface, alternate, descriptor[6]);
                (void)link_send_text(line);
            }
        }
        else if (video_streaming && descriptor[1] == USB_DESC_TYPE_CLASS_INTERFACE && size >= 4)
        {
            unsigned subtype = descriptor[2];
            if (subtype == VS_FORMAT_MJPEG || (subtype == VS_FORMAT_UNCOMPRESSED && size >= 9))
            {
                format = descriptor[3];
                const char *fourcc = subtype == VS_FORMAT_MJPEG ? "MJPG" :
                                     (const char *)(descriptor + 5);
                snprintf(line, sizeof(line), "USBHOST,FORMAT,if=%u,format=%u,fourcc=%.4s\n",
                         interface, format, fourcc);
                (void)link_send_text(line);
            }
            else if ((subtype == VS_FRAME_MJPEG || subtype == VS_FRAME_UNCOMPRESSED) && size >= 26)
            {
                snprintf(line, sizeof(line),
                         "USBHOST,FRAME,format=%u,frame=%u,%ux%u,max_bytes=%lu,interval_100ns=%lu\n",
                         format, descriptor[3], read_u16(descriptor + 5), read_u16(descriptor + 7),
                         (unsigned long)read_u32(descriptor + 17),
                         (unsigned long)read_u32(descriptor + 21));
                (void)link_send_text(line);
            }
        }
        else if (video_streaming && descriptor[1] == USB_DESC_TYPE_ENDPOINT &&
                 size >= 7 && (descriptor[2] & 0x80u))
        {
            snprintf(line, sizeof(line), "USBHOST,VIDEO_IN,if=%u,alt=%u,ep=0x%02x,type=%u,max_packet=%u\n",
                     interface, alternate, descriptor[2], descriptor[3] & 3u,
                     read_u16(descriptor + 4) & 0x7ffu);
            (void)link_send_text(line);
        }

        descriptor += size;
        length -= size;
    }
}

void usb_camera_probe_report(void)
{
    char line[112];
    if (!configured)
    {
        snprintf(line, sizeof(line), "USBHOST,WAITING_FOR_CAMERA,started=%u,state=%u,enum=%u,connected=%u\n",
                 started, (unsigned)host.gState, (unsigned)host.EnumState,
                 host.device.is_connected);
        (void)link_send_text(line);
        return;
    }

    unsigned length = host.device.CfgDesc.wTotalLength;
    snprintf(line, sizeof(line), "USBHOST,ENUM_OK,vid=%04x,pid=%04x,speed=%u,config_bytes=%u\n",
             host.device.DevDesc.idVendor, host.device.DevDesc.idProduct,
             host.device.speed, length);
    (void)link_send_text(line);
    report_formats(host.device.CfgDesc_Raw, length);
}

static void on_host_event(USBH_HandleTypeDef *active_host, uint8_t event)
{
    (void)active_host;
    switch (event)
    {
    case HOST_USER_CONNECTION:
        (void)link_send_text("USBHOST,ATTACHED\n");
        break;
    case HOST_USER_DISCONNECTION:
        configured = false;
        (void)link_send_text("USBHOST,DISCONNECTED\n");
        break;
    case HOST_USER_UNRECOVERED_ERROR:
        configured = false;
        (void)link_send_text("USBHOST,ENUM_ERROR\n");
        break;
    default:
        break;
    }
}

void usb_camera_probe_init(void)
{
    (void)USBH_Init(&host, on_host_event, 0);
    if (host.pData == NULL || USBH_Start(&host) != USBH_OK)
    {
        (void)link_send_text("USBHOST,INIT_ERROR\n");
        return;
    }
    started = true;
}

void usb_camera_probe_poll(void)
{
    if (started)
    {
        (void)USBH_Process(&host);
        if (host.gState == HOST_CHECK_CLASS && !configured)
        {
            configured = true;
            usb_camera_probe_report();
        }
    }
}
