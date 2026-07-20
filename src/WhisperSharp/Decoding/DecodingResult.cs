using System.IO.Compression;
using System.Text;

namespace WhisperSharp.Decoding;

/// <summary>The result of decoding one 30-second window.</summary>
public sealed record DecodingResult
{
    /// <summary>The sampled token ids (excluding the initial prompt and the final EOT).</summary>
    public required IReadOnlyList<int> Tokens { get; init; }

    /// <summary>The decoded text (special tokens stripped).</summary>
    public required string Text { get; init; }

    /// <summary>The language used (detected or supplied).</summary>
    public required string Language { get; init; }

    /// <summary>Mean log-probability of the sampled tokens.</summary>
    public float AvgLogProb { get; init; }

    /// <summary>Probability the window contains no speech.</summary>
    public float NoSpeechProb { get; init; }

    /// <summary>The gzip compression ratio of the text (high values flag repetitive output).</summary>
    public float CompressionRatio { get; init; }

    /// <summary>Computes the text's gzip compression ratio, a repetition/quality heuristic.</summary>
    public static float ComputeCompressionRatio(string text)
    {
        if (string.IsNullOrEmpty(text))
        {
            return 0f;
        }

        byte[] raw = Encoding.UTF8.GetBytes(text);
        using var ms = new MemoryStream();
        using (var gzip = new GZipStream(ms, CompressionLevel.Optimal, leaveOpen: true))
        {
            gzip.Write(raw, 0, raw.Length);
        }

        long compressed = ms.Length;
        return compressed == 0 ? 0f : (float)raw.Length / compressed;
    }
}
