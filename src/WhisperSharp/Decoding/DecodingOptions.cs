namespace WhisperSharp.Decoding;

/// <summary>Options controlling a single 30-second decode.</summary>
public sealed record DecodingOptions
{
    /// <summary>Language code (e.g. <c>"en"</c>), or null to auto-detect from the audio.</summary>
    public string? Language { get; init; }

    /// <summary>Translate to English instead of transcribing in the source language.</summary>
    public bool Translate { get; init; }

    /// <summary>Predict timestamp tokens and emit timed segments.</summary>
    public bool Timestamps { get; init; } = true;

    /// <summary>Maximum number of tokens to sample (defaults to n_text_ctx / 2).</summary>
    public int? SampleLength { get; init; }

    /// <summary>Suppress a blank/whitespace first token.</summary>
    public bool SuppressBlank { get; init; } = true;

    /// <summary>Suppress the default non-speech / punctuation token set.</summary>
    public bool SuppressNonSpeech { get; init; } = true;

    /// <summary>The latest initial timestamp allowed, in seconds (Whisper default 1.0).</summary>
    public float MaxInitialTimestamp { get; init; } = 1.0f;
}
