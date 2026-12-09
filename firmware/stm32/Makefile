TARGET  = stm32_cam_link
BUILD   = build

PREFIX  = arm-none-eabi-
CC      = $(PREFIX)gcc
AS      = $(PREFIX)gcc -x assembler-with-cpp
CP      = $(PREFIX)objcopy
SZ      = $(PREFIX)size

C_SOURCES  = $(wildcard core/*.c) $(wildcard board/*.c) $(wildcard app/*.c) \
             $(wildcard Drivers/STM32F4xx_HAL_Driver/Src/*.c) \
             Drivers/CMSIS/Device/ST/STM32F4xx/Source/Templates/system_stm32f4xx.c

ASM_SOURCES = Drivers/CMSIS/Device/ST/STM32F4xx/Source/Templates/gcc/startup_stm32f407xx.s

C_INCLUDES  = -Icore -Iboard -Iapp \
              -IDrivers/STM32F4xx_HAL_Driver/Inc \
              -IDrivers/CMSIS/Device/ST/STM32F4xx/Include \
              -IDrivers/CMSIS/Include

MCU      = -mcpu=cortex-m4 -mthumb -mfpu=fpv4-sp-d16 -mfloat-abi=hard
CAMERA_MODE ?= 0
DEFS     = -DSTM32F407xx -DUSE_HAL_DRIVER -DAPP_CAMERA_MODE=$(CAMERA_MODE)

ifneq ($(filter 2 3 5,$(CAMERA_MODE)),)
ifeq ($(CAMERA_MODE),2)
C_SOURCES += usb_host/usb_camera_probe.c
else
C_SOURCES += usb_host/usb_camera_uvc.c
endif
C_SOURCES += usb_host/usb_host_port.c $(wildcard usb_host/vendor/Core/Src/*.c) \
             $(wildcard usb_host/vendor/HAL/*.c)
C_INCLUDES += -Iusb_host -Iusb_host/vendor/Core/Inc
DEFS += -DHAL_HCD_MODULE_ENABLED
endif

ifneq ($(filter 4 5,$(CAMERA_MODE)),)
C_SOURCES += wifi/esp8266_uart.c
C_INCLUDES += -Iwifi
endif
ifeq ($(CAMERA_MODE),4)
C_SOURCES += wifi/esp8266_probe.c
endif
ifeq ($(CAMERA_MODE),5)
C_SOURCES += wifi/esp8266_preview.c
endif

OPT      = -O2
DEBUG    = -g3 -gdwarf-2

CFLAGS   = $(MCU) $(DEFS) $(C_INCLUDES) $(OPT) $(DEBUG) -std=gnu11 -Wall \
           -ffunction-sections -fdata-sections -fno-common
ASFLAGS  = $(MCU) $(OPT) $(DEBUG) -Wall -fdata-sections -ffunction-sections
LDFLAGS  = $(MCU) -TSTM32F407ZGTx_FLASH.ld --specs=nano.specs --specs=nosys.specs \
           -Wl,--gc-sections -Wl,-Map=$(BUILD)/$(TARGET).map,--cref -Wl,--print-memory-usage

all: $(BUILD)/$(TARGET).elf $(BUILD)/$(TARGET).hex $(BUILD)/$(TARGET).bin

ifeq ($(CAMERA_MODE),5)
$(addprefix $(BUILD)/,app.o esp8266_preview.o esp8266_uart.o): OPT = -Os
endif

OBJECTS  = $(addprefix $(BUILD)/,$(notdir $(C_SOURCES:.c=.o)))
vpath %.c $(sort $(dir $(C_SOURCES)))
OBJECTS += $(addprefix $(BUILD)/,$(notdir $(ASM_SOURCES:.s=.o)))
vpath %.s $(sort $(dir $(ASM_SOURCES)))

$(BUILD)/%.o: %.c Makefile | $(BUILD)
	$(CC) -c $(CFLAGS) $< -o $@

$(BUILD)/%.o: %.s Makefile | $(BUILD)
	$(AS) -c $(ASFLAGS) $< -o $@

$(BUILD)/$(TARGET).elf: $(OBJECTS) Makefile
	$(CC) $(OBJECTS) $(LDFLAGS) -o $@
	$(SZ) $@

$(BUILD)/%.hex: $(BUILD)/%.elf | $(BUILD)
	$(CP) $< $@ -O ihex

$(BUILD)/%.bin: $(BUILD)/%.elf | $(BUILD)
	$(CP) -O binary $< $@

$(BUILD):
	mkdir -p $@

clean:
	rm -rf $(BUILD)

.PHONY: all clean
