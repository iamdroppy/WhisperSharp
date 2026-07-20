using System.Text;

namespace WhisperSharp.Transcription;

/// <summary>The full result of transcribing an audio stream.</summary>
public sealed record TranscriptionResult
{
    /// <summary>The concatenated transcript text.</summary>
    public required string Text { get; init; }

    /// <summary>The language used (detected or supplied).</summary>
    public required string Language { get; init; }

    /// <summary>The timed segments in order.</summary>
    public required IReadOnlyList<Segment> Segments { get; init; }

    /// <summary>Renders the transcript in SRT subtitle format.</summary>
    public string ToSrt()
    {
        var sb = new StringBuilder();
        for (int i = 0; i < Segments.Count; i++)
        {
            Segment seg = Segments[i];
            sb.Append(i + 1).Append('\n');
            sb.Append(FormatSrtTime(seg.Start)).Append(" --> ").Append(FormatSrtTime(seg.End)).Append('\n');
            sb.Append(seg.Text.Trim()).Append('\n').Append('\n');
        }

        return sb.ToString();
    }

    private static string FormatSrtTime(float seconds)
    {
        if (seconds < 0)
        {
            seconds = 0;
        }

        var ts = TimeSpan.FromSeconds(seconds);
        int millis = (int)Math.Round((seconds - Math.Floor(seconds)) * 1000);
        if (millis == 1000)
        {
            millis = 999;
        }

        return $"{(int)ts.TotalHours:D2}:{ts.Minutes:D2}:{ts.Seconds:D2},{millis:D3}";
    }
}
