namespace WhisperSharp.Transcription;

/// <summary>One timed transcript segment (the unit Whisper emits between timestamp tokens).</summary>
public sealed record Segment
{
    public required int Id { get; init; }

    /// <summary>Segment start time in seconds.</summary>
    public required float Start { get; init; }

    /// <summary>Segment end time in seconds.</summary>
    public required float End { get; init; }

    /// <summary>The decoded text (special tokens stripped).</summary>
    public required string Text { get; init; }

    /// <summary>The text token ids of the segment (timestamps excluded).</summary>
    public required IReadOnlyList<int> Tokens { get; init; }

    public float AvgLogProb { get; init; }

    public float NoSpeechProb { get; init; }

    public float CompressionRatio { get; init; }
}
