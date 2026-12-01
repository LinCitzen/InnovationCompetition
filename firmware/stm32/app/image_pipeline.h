#ifndef IMAGE_PIPELINE_H
#define IMAGE_PIPELINE_H

#include <stdint.h>

/* 128x128 RGB565 -> 64x64 灰度（2x2 平均），像素值 0..255 */
void image_gray64_from_rgb565(const uint16_t *src, uint8_t *dst);

typedef struct
{
    uint8_t min;
    uint8_t max;
    uint8_t mean;
} image_stats_t;

/* 统计亮度，用于判断过曝/全黑/镜头没打开 */
void image_stats(const uint8_t *gray, image_stats_t *stats);

#endif /* IMAGE_PIPELINE_H */
