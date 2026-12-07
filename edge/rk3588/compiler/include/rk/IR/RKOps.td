include "mlir/IR/OpBase.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

def RK_Dialect : Dialect {
  let name = "rk";
  let cppNamespace = "::rk";
  let summary = "RK3588 target IR";
}

def RK_Conv2DOp : Op<RK_Dialect, "conv2d", [Pure]> {
  let summary = "Static NCHW convolution with an OIHW filter";
  let description = [{
    Convolves the input with the filter and optionally applies ReLU.
    Padding is ordered as top, left, bottom, right.
    The activation attributes preserve the TOP convolution semantics.
  }];

  let arguments = (ins
    F32Tensor:$input,
    F32Tensor:$weight,
    I64ArrayAttr:$kernel_shape,
    I64ArrayAttr:$strides,
    I64ArrayAttr:$pads,
    I64ArrayAttr:$dilations,
    I64Attr:$group,
    BoolAttr:$do_relu,
    F64Attr:$relu_limit
  );
  let results = (outs F32Tensor:$output);
  let hasVerifier = 1;
}

def RK_DeviceConv2DOp : Op<RK_Dialect, "device_conv2d", [Pure]> {
  let summary = "Convolution with an explicit RK3588 device plan";
  let description = [{
    Tensor types describe the logical interface. Packed shapes describe the
    physical buffers. Feature shapes use NC1HWC2 order; the filter uses
    [O1, I1, KH, KW, O2, I2]. Output tiles use [top, left, height, width].
    Buffer offsets are in bytes, relative to the feature or constant region.
  }];

  let arguments = (ins
    F32Tensor:$input,
    F32Tensor:$weight,
    I64ArrayAttr:$strides,
    I64ArrayAttr:$pads,
    BoolAttr:$do_relu,
    TypeAttr:$storage_type,
    I64ArrayAttr:$input_packed_shape,
    I64ArrayAttr:$weight_packed_shape,
    I64ArrayAttr:$output_packed_shape,
    I64ArrayAttr:$output_tile,
    I64Attr:$core_count,
    I64Attr:$input_offset,
    I64Attr:$weight_offset,
    I64Attr:$output_offset
  );
  let results = (outs F32Tensor:$output);
  let hasVerifier = 1;
}

def RK_MaxPool2DOp : Op<RK_Dialect, "max_pool2d", [Pure]> {
  let summary = "Static NCHW max pooling with floor output sizing";
  let description = [{
    Each output is the maximum of one window in the corresponding input
    channel. This form supports pooling without padding or fused activation.
  }];

  let arguments = (ins
    F32Tensor:$input,
    I64ArrayAttr:$kernel_shape,
    I64ArrayAttr:$strides,
    I64ArrayAttr:$pads
  );
  let results = (outs F32Tensor:$output);
  let hasVerifier = 1;
}

def RK_DeviceMaxPool2DOp : Op<RK_Dialect, "device_max_pool2d", [Pure]> {
  let summary = "Max pooling with an explicit RK3588 device plan";
  let description = [{
    One PPU task computes the full output. Feature buffers are FP16 in
    NC1HWC2 order and use byte offsets in the feature region.
  }];

  let arguments = (ins
    F32Tensor:$input,
    I64ArrayAttr:$kernel_shape,
    I64ArrayAttr:$strides,
    I64ArrayAttr:$pads,
    TypeAttr:$storage_type,
    I64ArrayAttr:$input_packed_shape,
    I64ArrayAttr:$output_packed_shape,
    I64ArrayAttr:$output_tile,
    I64Attr:$core_count,
    I64Attr:$input_offset,
    I64Attr:$output_offset
  );
  let results = (outs F32Tensor:$output);
  let hasVerifier = 1;
}

def RK_FlattenOp : Op<RK_Dialect, "flatten", [Pure]> {
  let summary = "Flatten a static NCHW tensor to a batch and feature matrix";
  let description = [{
    Axis 1 preserves the batch and combines the channel, height and width
    dimensions in that order.
  }];

  let arguments = (ins F32Tensor:$input, I64Attr:$axis);
  let results = (outs F32Tensor:$output);
  let hasVerifier = 1;
}

def RK_DeviceFlattenOp : Op<RK_Dialect, "device_flatten", [Pure]> {
  let summary = "Flatten with an explicit RK3588 layout conversion plan";
  let description = [{
    The source is an NC1HWC2 feature buffer. One DPU task with RDMA writes
    a contiguous FP16 vector in logical NCHW order. The DMA shape factors
    the contiguous input spatial plane into rows and columns. Buffer
    offsets refer to the input, secondary feature record and output.
  }];

  let arguments = (ins
    F32Tensor:$input,
    I64Attr:$axis,
    TypeAttr:$storage_type,
    I64ArrayAttr:$input_packed_shape,
    I64ArrayAttr:$output_packed_shape,
    I64ArrayAttr:$dma_shape,
    I64ArrayAttr:$output_tile,
    I64Attr:$core_count,
    I64Attr:$input_offset,
    I64Attr:$secondary_offset,
    I64Attr:$output_offset
  );
  let results = (outs F32Tensor:$output);
  let hasVerifier = 1;
}

def RK_MatMulOp : Op<RK_Dialect, "matmul", [Pure]> {
  let summary = "Static rank-2 matrix multiplication with constant bias";

  let arguments = (ins F32Tensor:$input, F32Tensor:$weight, F32Tensor:$bias);
  let results = (outs F32Tensor:$output);
  let hasVerifier = 1;
}

def RK_DeviceMatMulOp : Op<RK_Dialect, "device_matmul", [Pure]> {
  let summary = "MatMul lowered to a feature repack and a full-window RK3588 convolution";
  let description = [{
    The logical interface is [1,8192] to [1,3]. The input vector is
    packed as an NC1HWC2 feature view, then one biased convolution
    computes the scores. The output view and vector use the feature
    region offsets selected for this two-task schedule.
  }];

  let arguments = (ins
    F32Tensor:$input,
    F32Tensor:$weight,
    F32Tensor:$bias,
    TypeAttr:$storage_type,
    TypeAttr:$bias_storage_type,
    I64Attr:$core_count,
    I64ArrayAttr:$feature_view,
    I64ArrayAttr:$feature_packed_shape,
    I64ArrayAttr:$weight_packed_shape,
    I64ArrayAttr:$feature_offsets,
    I64ArrayAttr:$score_offsets
  );
  let results = (outs F32Tensor:$output);
  let hasVerifier = 1;
}

include "rk/IR/RKTasks.td"
