#ifndef USB_CAMERA_UVC_H
#define USB_CAMERA_UVC_H

#include <stdbool.h>
#include <stdint.h>

#include "link.h"

void usb_camera_uvc_init(void);
void usb_camera_uvc_poll(void);
bool usb_camera_uvc_ready(void);
bool usb_camera_uvc_capture(uint8_t gray[LINK_IMG_BYTES]);

#endif
