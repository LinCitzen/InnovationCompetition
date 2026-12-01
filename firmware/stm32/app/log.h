#ifndef LOG_H
#define LOG_H

#include "board_pins.h"

#if BOARD_LOG_ENABLE
void log_init(void);
void log_printf(const char *fmt, ...);
#define LOG(...) log_printf(__VA_ARGS__)
#else
#define LOG(...) ((void)0)
#endif

#endif /* LOG_H */
