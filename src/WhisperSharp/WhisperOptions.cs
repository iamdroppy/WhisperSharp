namespace WhisperSharp;

/// <summary>Options controlling where and how the model runs.</summary>
public sealed record WhisperOptions
{
    /// <summary>
    /// Compute device: <c>"cuda"</c>, <c>"cpu"</c>, or null/<c>"auto"</c> (CUDA when available).
    /// </summary>
    public string? Device { get; init; }

    /// <summary>
    /// Run the model in half precision. Null (default) enables FP16 on CUDA and FP32 on CPU.
    /// </summary>
    public bool? Fp16 { get; init; }
}
