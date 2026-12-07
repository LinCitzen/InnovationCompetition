def RK_BufferOp : Op<RK_Dialect, "buffer"> {
  let summary = "Physical tensor storage in a planned feature or constant region";
  let description = [{
    The byte memref describes the allocation extent. Offsets are relative
    to the feature region, or to the independent constant blob if named.
    The optional source associates a function input or TOP weight with it.
  }];
  let arguments = (ins Optional<F32Tensor>:$source,
    I64Attr:$id, I64ArrayAttr:$logical_shape, I64ArrayAttr:$packed_shape,
    TypeAttr:$storage_type, StrAttr:$layout, I64Attr:$offset,
    OptionalAttr<StrAttr>:$blob, OptionalAttr<StrAttr>:$packing,
    OptionalAttr<StrAttr>:$weight_key,
    OptionalAttr<I64ArrayAttr>:$values);
  let results = (outs AnyMemRef:$buffer);
  let hasVerifier = 1;
}

def RK_TaskConv2DOp : Op<RK_Dialect, "task_conv2d"> {
  let summary = "One convolution task on the RK3588 CNA and DPU";
  let description = [{
    The output tile is [top, left, height, width]. An input_tile records the
    corresponding unpadded input window for a height-tiling plan, with
    task-local pads. Register-specific fields are supplied for executable
    whole-output tasks.
  }];
  let arguments = (ins
    Arg<AnyMemRef, "feature input", [MemRead]>:$input,
    Arg<AnyMemRef, "packed filter", [MemRead]>:$weight,
    Arg<AnyMemRef, "feature output", [MemWrite]>:$output,
    Arg<Optional<AnyMemRef>, "bias", [MemRead]>:$bias,
    I64Attr:$node, I64ArrayAttr:$input_hw, I64ArrayAttr:$tile,
    OptionalAttr<I64ArrayAttr>:$input_tile,
    I64ArrayAttr:$strides, I64ArrayAttr:$pads, BoolAttr:$do_relu,
    StrAttr:$input_mode, OptionalAttr<I64Attr>:$feature_grains,
    OptionalAttr<I64Attr>:$data_entries, OptionalAttr<I64Attr>:$line_stride,
    OptionalAttr<I64Attr>:$surface_stride, OptionalAttr<BoolAttr>:$chain_to_next);
  let hasVerifier = 1;
}

def RK_TaskMaxPool2DOp : Op<RK_Dialect, "task_max_pool2d"> {
  let summary = "One max-pooling task on the RK3588 PPU";
  let arguments = (ins
    Arg<AnyMemRef, "feature input", [MemRead]>:$input,
    Arg<AnyMemRef, "feature output", [MemWrite]>:$output,
    I64Attr:$node, I64ArrayAttr:$tile, I64ArrayAttr:$kernel_shape,
    I64ArrayAttr:$strides, I64ArrayAttr:$pads, OptionalAttr<BoolAttr>:$chain_to_next);
  let hasVerifier = 1;
}

def RK_TaskRepackOp : Op<RK_Dialect, "task_repack"> {
  let summary = "One feature layout conversion task on the RK3588 DPU and RDMA";
  let arguments = (ins
    Arg<AnyMemRef, "source buffer", [MemRead]>:$source,
    Arg<AnyMemRef, "destination buffer", [MemWrite]>:$destination,
    I64Attr:$node, I64ArrayAttr:$tile, I64ArrayAttr:$dma_hwc,
    I64Attr:$surface_pixels, I64Attr:$destination_stride,
    I64ArrayAttr:$write_hw, I64Attr:$destination_surface,
    I64Attr:$channel_groups, I64ArrayAttr:$cube_notches,
    I64Attr:$source_line_notch, I64Attr:$source_surface_notch,
    BoolAttr:$chain_to_next);
  let hasVerifier = 1;
}

def RK_ModelNodeOp : Op<RK_Dialect, "model_node"> {
  let summary = "Runtime graph node and its input and output bindings";
  let arguments = (ins Variadic<AnyMemRef>:$buffers, StrAttr:$kind,
    I64Attr:$input_count, OptionalAttr<I64Attr>:$axis);
  let hasVerifier = 1;
}

def RK_ResultOp : Op<RK_Dialect, "result"> {
  let summary = "Associate a planned output buffer with the logical function result";
  let arguments = (ins Arg<AnyMemRef, "output buffer", [MemRead]>:$buffer);
  let results = (outs F32Tensor:$output);
  let hasVerifier = 1;
}
