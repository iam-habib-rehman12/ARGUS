---
name: edge-profiling-gate
description: Procedure for running synthetic edge profiling gate checks on candidate architectures.
---

# Synthetic Edge Profiling Gate Procedure

## Purpose
Evaluate candidate acoustic anomaly detection architectures against low-cost edge hardware constraints (ARM Cortex-M / Raspberry Pi / embedded Linux) before committing to complex domain-generalization or noise-robust architectures.

## Invariants
1. **Peak RAM over Parameter Count**: Low-cost edge microcontrollers and DSPs are constrained by Tensor Arena / peak activation RAM, not just Flash parameter weights.
2. **INT8 Operator Set Compatibility**: All operations must map to supported embedded runtime kernels (e.g. CMSIS-NN, TFLite Micro). Zero unsupported operators allowed.
3. **No Tracked Binary Exports**: Model export checks (ONNX / TFLite) must run in-memory or in temporary directories and never commit `.onnx` or `.tflite` binaries to the repository.

## Execution Steps
1. Instantiate candidate PyTorch model and set to evaluation mode (`eval()`).
2. Pass a synthetic input tensor `(1, 1, n_frames, n_mels)` through the architecture.
3. Layer-Wise Memory and Compute Profiling:
   - Compute Multiply-Accumulate operations (MACs) per layer and total MACs.
   - Profile activation tensor shapes; calculate peak activation RAM (tensor arena buffer size for consecutive input/output buffers).
   - Compute parameter count and Flash storage requirements for FP32 (4 bytes/param) and INT8 (1 byte/param).
4. Operator Compatibility Audit:
   - Verify every module belongs to supported INT8 operator types: `Conv2d`, `DepthwiseConv2d`, `BatchNorm2d`, `ReLU6`, `AdaptiveAvgPool2d`, `Linear`, `Flatten`.
   - Assert `unsupported_op_count == 0`.
5. In-Memory ONNX Export:
   - Export model to an in-memory `io.BytesIO()` buffer using `torch.onnx.export`.
   - Assert export succeeds without graph errors.
6. Gate Decision:
   - Compare observed metrics against hardware budget in configuration.
   - Assert all thresholds pass before clearing the architecture for downstream training.
