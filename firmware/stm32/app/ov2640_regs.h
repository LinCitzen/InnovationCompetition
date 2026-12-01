#ifndef OV2640_REGS_H
#define OV2640_REGS_H

#include <stdint.h>

typedef struct {
    uint8_t reg;
    uint8_t val;
} ov2640_reg_t;

extern const ov2640_reg_t ov2640_init_regs[];
extern const uint16_t ov2640_init_regs_len;

extern const ov2640_reg_t ov2640_size_preamble[];
extern const uint16_t ov2640_size_preamble_len;

extern const ov2640_reg_t ov2640_qvga_regs[];
extern const uint16_t ov2640_qvga_regs_len;

extern const ov2640_reg_t ov2640_format_preamble[];
extern const uint16_t ov2640_format_preamble_len;

extern const ov2640_reg_t ov2640_rgb565_regs[];
extern const uint16_t ov2640_rgb565_regs_len;

#endif /* OV2640_REGS_H */
