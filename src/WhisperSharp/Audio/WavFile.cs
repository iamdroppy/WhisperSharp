using System.Buffers.Binary;

namespace WhisperSharp.Audio;

/// <summary>
/// A minimal RIFF/WAVE reader sufficient for Whisper input. Decodes PCM (8/16/24/32-bit) and
/// IEEE float WAV files, downmixes to mono, and resamples to 16 kHz. This intentionally avoids a
/// heavyweight audio dependency; for exotic formats, decode to 16 kHz mono WAV beforehand.
/// </summary>
public static class WavFile
{
    /// <summary>Reads <paramref name="path"/> and returns mono 16 kHz float samples in [-1, 1].</summary>
    public static float[] ReadAsMono16k(string path)
    {
        byte[] bytes = File.ReadAllBytes(path);
        var (samples, channels, sampleRate) = Decode(bytes);
        float[] mono = Downmix(samples, channels);
        return sampleRate == AudioConstants.SampleRate
            ? mono
            : Resample(mono, sampleRate, AudioConstants.SampleRate);
    }

    /// <summary>Decodes interleaved samples plus channel count and sample rate from WAV bytes.</summary>
    public static (float[] Samples, int Channels, int SampleRate) Decode(ReadOnlySpan<byte> bytes)
    {
        if (bytes.Length < 12 ||
            bytes[0] != 'R' || bytes[1] != 'I' || bytes[2] != 'F' || bytes[3] != 'F' ||
            bytes[8] != 'W' || bytes[9] != 'A' || bytes[10] != 'V' || bytes[11] != 'E')
        {
            throw new InvalidDataException("Not a RIFF/WAVE file.");
        }

        int pos = 12;
        ushort audioFormat = 0;
        ushort channels = 0;
        int sampleRate = 0;
        ushort bitsPerSample = 0;
        ReadOnlySpan<byte> dataChunk = default;
        bool haveFmt = false;
        bool haveData = false;

        while (pos + 8 <= bytes.Length)
        {
            uint chunkId = BinaryPrimitives.ReadUInt32BigEndian(bytes.Slice(pos, 4));
            uint chunkSize = BinaryPrimitives.ReadUInt32LittleEndian(bytes.Slice(pos + 4, 4));
            int body = pos + 8;
            if (body + (long)chunkSize > bytes.Length)
            {
                chunkSize = (uint)(bytes.Length - body); // tolerate truncated final chunk
            }

            switch (chunkId)
            {
                case 0x666D7420: // "fmt "
                    audioFormat = BinaryPrimitives.ReadUInt16LittleEndian(bytes.Slice(body, 2));
                    channels = BinaryPrimitives.ReadUInt16LittleEndian(bytes.Slice(body + 2, 2));
                    sampleRate = (int)BinaryPrimitives.ReadUInt32LittleEndian(bytes.Slice(body + 4, 4));
                    bitsPerSample = BinaryPrimitives.ReadUInt16LittleEndian(bytes.Slice(body + 14, 2));
                    if (audioFormat == 0xFFFE && chunkSize >= 26)
                    {
                        // WAVE_FORMAT_EXTENSIBLE: real format is in the sub-format GUID's first word.
                        audioFormat = BinaryPrimitives.ReadUInt16LittleEndian(bytes.Slice(body + 24, 2));
                    }

                    haveFmt = true;
                    break;
                case 0x64617461: // "data"
                    dataChunk = bytes.Slice(body, (int)chunkSize);
                    haveData = true;
                    break;
            }

            pos = body + (int)chunkSize + ((int)chunkSize & 1); // chunks are word-aligned
            if (haveFmt && haveData)
            {
                break;
            }
        }

        if (!haveFmt || !haveData)
        {
            throw new InvalidDataException("WAV file is missing a 'fmt ' or 'data' chunk.");
        }

        float[] samples = DecodeSamples(dataChunk, audioFormat, bitsPerSample);
        return (samples, channels, sampleRate);
    }

    private static float[] DecodeSamples(ReadOnlySpan<byte> data, ushort format, ushort bits)
    {
        const ushort pcm = 1;
        const ushort ieeeFloat = 3;

        switch (format)
        {
            case pcm when bits == 16:
            {
                int count = data.Length / 2;
                var result = new float[count];
                for (int i = 0; i < count; i++)
                {
                    short s = BinaryPrimitives.ReadInt16LittleEndian(data.Slice(i * 2, 2));
                    result[i] = s / 32768f;
                }

                return result;
            }

            case pcm when bits == 8:
            {
                // 8-bit PCM is unsigned, centred at 128.
                var result = new float[data.Length];
                for (int i = 0; i < data.Length; i++)
                {
                    result[i] = (data[i] - 128) / 128f;
                }

                return result;
            }

            case pcm when bits == 24:
            {
                int count = data.Length / 3;
                var result = new float[count];
                for (int i = 0; i < count; i++)
                {
                    int b0 = data[i * 3];
                    int b1 = data[(i * 3) + 1];
                    int b2 = data[(i * 3) + 2];
                    int s = b0 | (b1 << 8) | (b2 << 16);
                    if ((s & 0x800000) != 0)
                    {
                        s |= unchecked((int)0xFF000000); // sign-extend
                    }

                    result[i] = s / 8388608f;
                }

                return result;
            }

            case pcm when bits == 32:
            {
                int count = data.Length / 4;
                var result = new float[count];
                for (int i = 0; i < count; i++)
                {
                    int s = BinaryPrimitives.ReadInt32LittleEndian(data.Slice(i * 4, 4));
                    result[i] = (float)(s / 2147483648.0);
                }

                return result;
            }

            case ieeeFloat when bits == 32:
            {
                int count = data.Length / 4;
                var result = new float[count];
                for (int i = 0; i < count; i++)
                {
                    result[i] = BinaryPrimitives.ReadSingleLittleEndian(data.Slice(i * 4, 4));
                }

                return result;
            }

            case ieeeFloat when bits == 64:
            {
                int count = data.Length / 8;
                var result = new float[count];
                for (int i = 0; i < count; i++)
                {
                    result[i] = (float)BinaryPrimitives.ReadDoubleLittleEndian(data.Slice(i * 8, 8));
                }

                return result;
            }

            default:
                throw new NotSupportedException($"Unsupported WAV format {format} with {bits} bits/sample.");
        }
    }

    private static float[] Downmix(float[] interleaved, int channels)
    {
        if (channels <= 1)
        {
            return interleaved;
        }

        int frames = interleaved.Length / channels;
        var mono = new float[frames];
        for (int i = 0; i < frames; i++)
        {
            float sum = 0;
            int baseIdx = i * channels;
            for (int c = 0; c < channels; c++)
            {
                sum += interleaved[baseIdx + c];
            }

            mono[i] = sum / channels;
        }

        return mono;
    }

    /// <summary>Half the number of sinc zero-crossings retained on each side of the kernel.</summary>
    private const int ResampleZeroCrossings = 24;

    /// <summary>
    /// Band-limited windowed-sinc (Lanczos-style, Hann-windowed) resampler with an anti-aliasing
    /// low-pass. For downsampling the kernel cutoff is lowered to the target Nyquist so high
    /// frequencies are attenuated rather than aliased back into band — approximating the quality of
    /// librosa/ffmpeg resampling that the reference Whisper pipeline relies on. Weights are
    /// normalised so DC (and edge regions) are preserved exactly.
    /// </summary>
    public static float[] Resample(float[] input, int sourceRate, int targetRate)
    {
        if (sourceRate == targetRate || input.Length == 0)
        {
            return input;
        }

        double ratio = (double)targetRate / sourceRate;
        int outLength = (int)Math.Round(input.Length * ratio);
        var output = new float[outLength];

        double step = (double)sourceRate / targetRate;       // input samples per output sample
        double cutoff = Math.Min(1.0, ratio);                 // fraction of source Nyquist to keep
        double radius = ResampleZeroCrossings / cutoff;       // kernel half-width in input samples

        for (int i = 0; i < outLength; i++)
        {
            double center = i * step;
            int jMin = Math.Max(0, (int)Math.Ceiling(center - radius));
            int jMax = Math.Min(input.Length - 1, (int)Math.Floor(center + radius));

            double acc = 0;
            double norm = 0;
            for (int j = jMin; j <= jMax; j++)
            {
                double x = center - j;
                double window = 0.5 + (0.5 * Math.Cos(Math.PI * x / radius)); // Hann, zero at |x|=radius
                double weight = Sinc(cutoff * x) * window;
                acc += input[j] * weight;
                norm += weight;
            }

            output[i] = (float)(norm > 1e-9 ? acc / norm : acc);
        }

        return output;
    }

    /// <summary>Normalised sinc: sin(πx)/(πx), with sinc(0) = 1.</summary>
    private static double Sinc(double x)
    {
        if (x == 0.0)
        {
            return 1.0;
        }

        double px = Math.PI * x;
        return Math.Sin(px) / px;
    }
}
