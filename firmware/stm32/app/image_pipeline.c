/**
 * image_pipeline.c —— RGB565 -> 64x64 灰度
 *
 * OV2640 的 RGB565 是高字节先出，DCMI 把它放在 32 位字的低 8 位，
 * 读成 uint16_t 时高低字节是反的，所以默认交换。
 * 如果画面颜色明显不对（偏色、条纹），把 IMG_RGB565_BYTE_SWAP 改成 0 试一次。
 */
#include "image_pipeline.h"

#include "camera_ov2640.h"
#include "link.h"

#ifndef IMG_RGB565_BYTE_SWAP
#define IMG_RGB565_BYTE_SWAP 1
#endif

void image_gray64_from_rgb565(const uint16_t *src, uint8_t *dst)
{
    uint32_t y;
    uint32_t x;

    for (y = 0; y < LINK_IMG_H; y++)
    {
        for (x = 0; x < LINK_IMG_W; x++)
        {
            uint32_t sr = 0u;
            uint32_t sg = 0u;
            uint32_t sb = 0u;
            uint32_t dy;
            uint32_t dx;

            for (dy = 0; dy < 2u; dy++)
            {
                const uint16_t *row = &src[((y * 2u) + dy) * CAM_CROP_W + (x * 2u)];
                for (dx = 0; dx < 2u; dx++)
                {
                    uint16_t p = row[dx];
#if IMG_RGB565_BYTE_SWAP
                    p = (uint16_t)((p >> 8) | (p << 8));
#endif
                    uint8_t r5 = (uint8_t)((p >> 11) & 0x1Fu);
                    uint8_t g6 = (uint8_t)((p >> 5) & 0x3Fu);
                    uint8_t b5 = (uint8_t)(p & 0x1Fu);

                    sr += ((uint32_t)r5 << 3) | ((uint32_t)r5 >> 2);
                    sg += ((uint32_t)g6 << 2) | ((uint32_t)g6 >> 4);
                    sb += ((uint32_t)b5 << 3) | ((uint32_t)b5 >> 2);
                }
            }

            sr >>= 2; /* 4 像素平均 */
            sg >>= 2;
            sb >>= 2;

            /* 灰度：77R + 151G + 28B，右移 8 */
            dst[(y * LINK_IMG_W) + x] =
                (uint8_t)(((sr * 77u) + (sg * 151u) + (sb * 28u)) >> 8);
        }
    }
}

void image_stats(const uint8_t *gray, image_stats_t *stats)
{
    uint32_t i;
    uint32_t sum = 0u;
    uint8_t min = 0xFFu;
    uint8_t max = 0u;

    for (i = 0; i < LINK_IMG_BYTES; i++)
    {
        uint8_t v = gray[i];
        sum += v;
        if (v < min)
        {
            min = v;
        }
        if (v > max)
        {
            max = v;
        }
    }

    stats->min = min;
    stats->max = max;
    stats->mean = (uint8_t)(sum / LINK_IMG_BYTES);
}
