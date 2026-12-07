"""Emit RK3588 DPU and RDMA tasks for the supported feature layout conversions."""

from dataclasses import dataclass

from ..program import RegisterWrite, TaskProgram, single_core_tail

DPU, DPU_RDMA = 0x1001, 0x2001
SOURCE_ADDRESS, DESTINATION_ADDRESS = 0x5018, 0x4020
ENABLE_MASK, INT_MASK = 0x18, 0x300


@dataclass(frozen=True)
class RepackMode:
    surface_pixels: int
    destination_stride: int
    write_hw: tuple[int, int]
    destination_surface: int
    channel_groups: int = 1
    cube_notch: int = 0
    source_line_notch: int = 0
    source_surface_notch: int = 0


def encode_repack_task(*, op_idx, source, destination, dma_hwc, tile, mode, chain_to_next=False):
    dma_h, dma_w, channels = dma_hwc
    channel_limit = channels - 1
    cube_channels = (channel_limit << 16) | channel_limit
    write_h, write_w = mode.write_hw
    wdma_geometry = ((write_h - 1) << 16) | (write_w - 1)
    dpu_config = (
        (0x400C, (mode.surface_pixels << 9) | 0x1E5),
        (0x4010, 0x24000001), (0x4014, 0),
        (DESTINATION_ADDRESS, destination),
        (0x4024, mode.destination_stride),
        (0x4030, dma_w - 1), (0x4034, dma_h - 1), (0x4038, mode.cube_notch), (0x403C, cube_channels),
        (0x4040, 0x53), (0x4044, 0), (0x4048, 0), (0x404C, 0),
        (0x4050, 0x080007FE), (0x4054, 0),
        (0x4058, (1 << 27) | ((mode.channel_groups - 1) << 16) | channel_limit), (0x405C, wdma_geometry),
        (0x4060, 0x53), (0x4064, 0), (0x4068, 0), (0x406C, 0),
        (0x4070, 0x383), (0x4074, 0), (0x4078, 1), (0x407C, 0),
        (0x4080, 0), (0x4084, 1), (0x4088, 0),
        *((reg, 0) for reg in range(0x4090, 0x40B0, 4)),
        (0x40C0, mode.destination_surface), (0x40C4, 0),
        *((reg, 0) for reg in range(0x4100, 0x4130, 4)),
    )
    rdma_config = (
        (0x500C, dma_w - 1), (0x5010, dma_h - 1), (0x5014, channel_limit),
        (SOURCE_ADDRESS, source),
        (0x501C, 0), (0x5020, 0), (0x5028, 0), (0x502C, 0),
        (0x5034, 1), (0x5038, 0), (0x5040, 0), (0x5044, 0xF821),
        (0x5048, mode.source_line_notch), (0x504C, mode.source_surface_notch), (0x5064, 0), (0x5068, 0x01010101), (0x506C, 0),
    )
    registers = (
        RegisterWrite(0x4004, 0xE, DPU),
        RegisterWrite(0x5004, 0xE, DPU_RDMA),
        *(RegisterWrite(reg, value, DPU) for reg, value in dpu_config),
        *(RegisterWrite(reg, value, DPU_RDMA) for reg, value in rdma_config),
    )
    return TaskProgram(
        op_idx=op_idx,
        output_tile=tile,
        enable_mask=ENABLE_MASK,
        int_mask=INT_MASK,
        register_count=len(registers),
        writes=registers + single_core_tail(ENABLE_MASK),
        chain_to_next=chain_to_next,
    )
