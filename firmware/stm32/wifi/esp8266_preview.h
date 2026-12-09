#ifndef ESP8266_PREVIEW_H
#define ESP8266_PREVIEW_H

#include <stdbool.h>

void esp8266_preview_init(void);
void esp8266_preview_poll(bool capture_allowed);

#endif
