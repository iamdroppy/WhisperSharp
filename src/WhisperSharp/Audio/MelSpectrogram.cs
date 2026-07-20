using WhisperSharp.Numerics;
using TorchSharp;
using static TorchSharp.torch;

namespace WhisperSharp.Audio;

/// <summary>
/// Computes the log-mel spectrogram exactly as Whisper's <c>log_mel_spectrogram</c>: a centered
/// STFT (reflect padding, periodic Hann window, n_fft = 400, hop = 160), magnitude-squared,
/// projected through the mel filterbank, then <c>log10</c>, clamped to an 8-decade dynamic range
/// and affinely rescaled into roughly [-1, 1]. The STFT is evaluated on the torch device via
/// <c>torch.fft.rfft</c> over Hann-windowed frames, chunked so long inputs stay memory-bounded.
/// </summary>
public sealed class MelSpectrogram : IDisposable
{
    /// <summary>Frames per STFT chunk (bounds device memory for long inputs).</summary>
    private const int ChunkFrames = 16384;

    private readonly int _nMels;
    private readonly Device _device;
    private readonly Tensor _filters; // [nMels, nFreqs] float32
    private readonly Tensor _window;  // [nFft] float32

    public MelSpectrogram(int nMels, Device device)
    {
        _nMels = nMels;
        _device = device;

        int nFreqs = (AudioConstants.NFft / 2) + 1;
        _filters = TorchUtil.ToDeviceTensor(
            MelFilterBank.Create(nMels), [nMels, nFreqs], ScalarType.Float32, device);
        _window = TorchUtil.ToDeviceTensor(
            HannWindow(AudioConstants.NFft), [AudioConstants.NFft], ScalarType.Float32, device);
    }

    public int MelCount => _nMels;

    /// <summary>
    /// Produces a <c>[n_mels, frames]</c> float32 tensor on the target device.
    /// <paramref name="padSamples"/> appends that many zeros before the STFT (Whisper pads by 30 s
    /// so the final partial window is well-formed).
    /// </summary>
    public Tensor Compute(ReadOnlySpan<float> audio, int padSamples = 0)
    {
        int nFft = AudioConstants.NFft;
        int hop = AudioConstants.HopLength;
        int pad = nFft / 2;

        long contentLength = (long)audio.Length + padSamples;

        // Whisper drops STFT's final frame (stft[..., :-1]); with centre padding this works out
        // to floor(contentLength / hop) frames.
        long frames = contentLength / hop;
        if (frames < 1)
        {
            return zeros([_nMels, 0], dtype: ScalarType.Float32, device: _device);
        }

        if (contentLength <= pad)
        {
            throw new ArgumentException(
                $"Audio content ({contentLength} samples incl. padding) must exceed {pad} samples for reflect padding.");
        }

        using var scope = NewDisposeScope();

        // [content] = raw samples + trailing zeros, then reflect-pad nFft/2 on both sides.
        Tensor signal = tensor(audio.ToArray()).to(_device).reshape(1, 1, audio.Length);
        if (padSamples > 0)
        {
            signal = nn.functional.pad(signal, [0L, padSamples], PaddingModes.Constant, 0);
        }

        signal = nn.functional.pad(signal, [pad, pad], PaddingModes.Reflect);
        signal = signal.reshape(-1); // [contentLength + 2*pad]

        Tensor power = zeros([(nFft / 2) + 1, frames], dtype: ScalarType.Float32, device: _device);

        for (long chunkStart = 0; chunkStart < frames; chunkStart += ChunkFrames)
        {
            long n = Math.Min(ChunkFrames, frames - chunkStart);
            using var chunkScope = NewDisposeScope();

            long sampleStart = chunkStart * hop;
            long sampleLength = ((n - 1) * hop) + nFft;
            Tensor windowed = signal.narrow(0, sampleStart, sampleLength)
                .unfold(0, nFft, hop) * _window;                    // [n, nFft]
            Tensor spectrum = fft.rfft(windowed);                   // [n, nFreqs] complex
            Tensor chunkPower = spectrum.abs().square().transpose(0, 1); // [nFreqs, n]
            power.narrow(1, chunkStart, n).copy_(chunkPower);
        }

        Tensor mel = _filters.matmul(power);                        // [nMels, frames]
        Tensor logSpec = mel.clamp_min(1e-10).log10();
        float maxVal = logSpec.max().item<float>();
        Tensor result = (logSpec.clamp_min(maxVal - 8.0f) + 4.0f) / 4.0f;

        return result.MoveToOuterDisposeScope();
    }

    /// <summary>Periodic Hann window of length <paramref name="n"/> (matches torch.hann_window).</summary>
    private static float[] HannWindow(int n)
    {
        var w = new float[n];
        for (int i = 0; i < n; i++)
        {
            w[i] = (float)(0.5 - (0.5 * Math.Cos(2.0 * Math.PI * i / n)));
        }

        return w;
    }

    public void Dispose()
    {
        _filters.Dispose();
        _window.Dispose();
    }
}
