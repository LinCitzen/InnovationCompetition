"""Encode one RK3588 PPU max-pooling task from the device plan."""

from dataclasses import dataclass

from ..program import RegisterWrite, TaskProgram, single_core_tail

SOURCE_ADDRESS = 0x701C
DESTINATION_ADDRESS = 0x6070
PPU, PPU_RDMA = 0x4001, 0x8001
PPU_ENABLE_MASK, PPU_INT_MASK = 0x60, 0xC00


@dataclass(frozen=True)
class MaxPool2DAttributes:
    kernel_shape: tuple[int, ...]
    strides: tuple[int, ...]
    pads: tuple[int, ...]


def encode_pool_task(image, output, tile, attributes, source, destination, op_idx):
    _, _, in_h, in_w, channels = image.packed_shape
    _, _, out_h, out_w = tile
    kernel_h, kernel_w = attributes.kernel_shape
    stride_h, stride_w = attributes.strides
    kernel_config = (((stride_h - 1) << 20) | ((stride_w - 1) << 16)
                     | ((kernel_h - 1) << 8) | (kernel_w - 1))
    # PPU and PPU_RDMA registers follow the Mesa Rocket register map.
    # The PPU walks one NC1HWC2 plane even when the producer reserved padding.
    input_line_bytes = in_w * channels * 2
    ppu_config = (
        (0x600C, in_w - 1), (0x6010, in_h - 1), (0x6014, channels - 1),
        (0x6018, out_w - 1), (0x601C, out_h - 1), (0x6020, channels - 1),
        (0x6024, 0x11),  # Max pooling with PPU_RDMA as the source.
        (0x6034, kernel_config), (0x6038, 0), (0x603C, 0),
        (0x6040, 0), (0x6044, 0), (0x6048, 0),  # Unpadded window.
        (DESTINATION_ADDRESS, destination),
        (0x607C, output.size), (0x6084, output.size | 2), (0x60DC, 3),
    )
    rdma_config = (
        (0x700C, in_w - 1), (0x7010, in_h - 1), (0x7014, channels - 1),
        (SOURCE_ADDRESS, source),
        (0x7024, input_line_bytes), (0x7028, input_line_bytes * in_h), (0x7030, 2),
    )
    registers = (
        RegisterWrite(0x6004, 0xE, PPU),
        RegisterWrite(0x7004, 0xE, PPU_RDMA),
        *(RegisterWrite(reg, value, PPU) for reg, value in ppu_config),
        *(RegisterWrite(reg, value, PPU_RDMA) for reg, value in rdma_config),
    )
    return TaskProgram(
        op_idx=op_idx,
        output_tile=tile,
        enable_mask=PPU_ENABLE_MASK,
        int_mask=PPU_INT_MASK,
        register_count=len(registers),
        writes=registers + single_core_tail(PPU_ENABLE_MASK),
    )
