namespace WhisperSharp.Audio;

/// <summary>
/// Fixed audio frontend parameters, identical to OpenAI Whisper's <c>audio.py</c>.
/// </summary>
public static class AudioConstants
{
    /// <summary>Whisper operates on 16 kHz mono audio.</summary>
    public const int SampleRate = 16000;

    /// <summary>STFT window / FFT size.</summary>
    public const int NFft = 400;

    /// <summary>STFT hop size (10 ms at 16 kHz).</summary>
    public const int HopLength = 160;

    /// <summary>Each model window covers 30 s of audio.</summary>
    public const int ChunkLength = 30;

    /// <summary>Number of audio samples in one 30 s window (480000).</summary>
    public const int NSamples = ChunkLength * SampleRate;

    /// <summary>Number of mel frames produced from one window (3000).</summary>
    public const int NFrames = NSamples / HopLength;

    /// <summary>Each encoder output position corresponds to two mel frames (20 ms).</summary>
    public const int FramesPerEncoderToken = 2;

    /// <summary>Seconds represented by a single mel frame (0.01 s).</summary>
    public const float SecondsPerFrame = (float)HopLength / SampleRate;

    /// <summary>Seconds per audio token / timestamp tick (0.02 s).</summary>
    public const float TimePrecision = (float)(HopLength * FramesPerEncoderToken) / SampleRate;
}
