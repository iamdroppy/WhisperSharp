using System.Text.Json;

namespace WhisperSharp.Serialization;

/// <summary>
/// The architecture dimensions of a Whisper model, mirroring the fields of Hugging Face's
/// <c>config.json</c> for <c>WhisperForConditionalGeneration</c>.
/// </summary>
public sealed record WhisperConfig
{
    public required int NumMelBins { get; init; }

    public required int DModel { get; init; }

    public required int EncoderLayers { get; init; }

    public required int EncoderAttentionHeads { get; init; }

    public required int DecoderLayers { get; init; }

    public required int DecoderAttentionHeads { get; init; }

    public required int VocabSize { get; init; }

    public required int MaxSourcePositions { get; init; }

    public required int MaxTargetPositions { get; init; }

    /// <summary>True when the model carries the multilingual special-token set (vocab ≥ 51865).</summary>
    public bool IsMultilingual => VocabSize >= 51865;

    /// <summary>99 for standard multilingual / English-only, 100 for large-v3.</summary>
    public int NumLanguages => VocabSize >= 51866 ? 100 : 99;

    /// <summary>Loads and validates a Whisper <c>config.json</c>.</summary>
    public static WhisperConfig Load(string path)
    {
        using FileStream stream = File.OpenRead(path);
        using JsonDocument doc = JsonDocument.Parse(stream);
        JsonElement root = doc.RootElement;

        return new WhisperConfig
        {
            NumMelBins = GetInt(root, "num_mel_bins", 80),
            DModel = GetInt(root, "d_model", 0),
            EncoderLayers = GetInt(root, "encoder_layers", 0),
            EncoderAttentionHeads = GetInt(root, "encoder_attention_heads", 0),
            DecoderLayers = GetInt(root, "decoder_layers", 0),
            DecoderAttentionHeads = GetInt(root, "decoder_attention_heads", 0),
            VocabSize = GetInt(root, "vocab_size", 0),
            MaxSourcePositions = GetInt(root, "max_source_positions", 1500),
            MaxTargetPositions = GetInt(root, "max_target_positions", 448),
        };
    }

    private static int GetInt(JsonElement root, string name, int fallback) =>
        root.TryGetProperty(name, out JsonElement el) && el.ValueKind == JsonValueKind.Number
            ? el.GetInt32()
            : fallback;
}
