#ifndef CAMERA_OV2640_H
#define CAMERA_OV2640_H

#include <stdbool.h>
#include <stdint.h>

/* 传感器输出 320x240 RGB565，DCMI 裁出中央 128x128，再 2x2 平均成 64x64 灰度 */
#define CAM_SENSOR_W        320u
#define CAM_SENSOR_H        240u

#define CAM_CROP_W          128u
#define CAM_CROP_H          128u
/* DCMI 裁剪水平偏移按“像素时钟”计，RGB565 每个像素 2 个时钟 */
#define CAM_CROP_X_BYTES    (((CAM_SENSOR_W - CAM_CROP_W) / 2u) * 2u) /* 192 */
#define CAM_CROP_Y_LINES    ((CAM_SENSOR_H - CAM_CROP_H) / 2u)        /* 56  */
#define CAM_CAPCNT          (CAM_CROP_W * 2u - 1u)                    /* 255 */
#define CAM_VLINE           (CAM_CROP_H - 1u)                         /* 127 */
#define CAM_FRAME_BYTES     (CAM_CROP_W * CAM_CROP_H * 2u)            /* 32768 */
#define CAM_FRAME_WORDS     (CAM_FRAME_BYTES / 4u)                    /* 8192 */

#define CAM_CAPTURE_TIMEOUT_MS  300u

typedef enum
{
    CAM_OK = 0,
    CAM_ERR_ID,       /* SCCB 读不到 0x26/0x42，检查供电、XCLK、SCL/SDA */
    CAM_ERR_HAL,      /* DCMI/DMA 启动失败 */
    CAM_ERR_TIMEOUT   /* 超时没有收到整帧，检查 PIXCLK/HSYNC/VSYNC/数据线 */
} cam_status_t;

cam_status_t camera_init(void);

/* 采一帧，成功后 camera_data() 指向 128x128 RGB565 原始数据 */
cam_status_t camera_capture(void);

const uint16_t *camera_data(void);

/* 读一次传感器 ID（0x26/0x42 为 OV2640） */
uint16_t camera_read_id(void);

#endif /* CAMERA_OV2640_H */
