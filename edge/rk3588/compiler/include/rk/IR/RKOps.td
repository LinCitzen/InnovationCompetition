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
