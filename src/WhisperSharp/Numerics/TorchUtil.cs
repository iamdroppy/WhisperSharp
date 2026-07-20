using TorchSharp;
using static TorchSharp.torch;

namespace WhisperSharp.Numerics;

/// <summary>
/// Shared TorchSharp helpers: device/dtype resolution and tensor ↔ managed-array marshalling.
/// </summary>
internal static class TorchUtil
{
    /// <summary>
    /// Resolves a device string (<c>"cuda"</c>, <c>"cpu"</c>, or null/<c>"auto"</c>) to a torch
    /// device. Auto selects CUDA when available, otherwise CPU.
    /// </summary>
    public static Device ResolveDevice(string? device)
    {
        switch (device?.Trim().ToLowerInvariant())
        {
            case null or "" or "auto":
                return cuda.is_available() ? CUDA : CPU;

            case "cuda":
                if (!cuda.is_available())
                {
                    throw new InvalidOperationException(
                        "CUDA was requested but torch.cuda.is_available() is false. " +
                        "Check that an NVIDIA GPU and driver are present.");
                }

                return CUDA;

            case "cpu":
                return CPU;

            default:
                throw new ArgumentException($"Unknown device '{device}'. Use \"cuda\", \"cpu\", or \"auto\".");
        }
    }

    /// <summary>FP16 when requested, or by default on CUDA; FP32 otherwise.</summary>
    public static ScalarType ResolveDtype(bool? fp16, Device device) =>
        (fp16 ?? device.type == DeviceType.CUDA) ? ScalarType.Float16 : ScalarType.Float32;

    /// <summary>
    /// Creates a device/dtype tensor from a flat float array and shape. The result is detached
    /// from any ambient dispose scope — callers own it (model weights, filterbanks) and free it
    /// via their <c>Dispose</c>, even if a user constructed them inside a scope.
    /// </summary>
    public static Tensor ToDeviceTensor(float[] data, long[] shape, ScalarType dtype, Device device)
    {
        using var scope = NewDisposeScope();
        Tensor t = tensor(data).reshape(shape).to(dtype).to(device);
        return t.DetachFromDisposeScope();
    }

    /// <summary>Copies a tensor to a flat float32 array (any device/dtype, logical row-major order).</summary>
    public static float[] ToFloatArray(Tensor t)
    {
        using var scope = NewDisposeScope();
        return t.to(ScalarType.Float32).cpu().contiguous().data<float>().ToArray();
    }

    /// <summary>Copies row <paramref name="row"/> of a 2-D tensor to a float32 array.</summary>
    public static float[] RowToFloatArray(Tensor t, long row)
    {
        using var scope = NewDisposeScope();
        return t.select(0, row).to(ScalarType.Float32).cpu().contiguous().data<float>().ToArray();
    }
}
