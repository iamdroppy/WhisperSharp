using WhisperSharp.Audio;
using WhisperSharp.Decoding;
using WhisperSharp.Models;
using WhisperSharp.Tokenization;
using static TorchSharp.torch;

namespace WhisperSharp.Transcription;

/// <summary>
/// Drives full-length transcription: computes the log-mel spectrogram, slides a 30-second window
/// across it, runs the encoder and greedy decoder per window, and stitches the timestamped output
/// into segments — mirroring OpenAI Whisper's <c>transcribe()</c> seek loop (greedy / temperature 0).
/// All tensor work runs on the model's torch device under <c>no_grad</c>.
/// </summary>
public sealed class Transcriber : IDisposable
{
    /// <summary>Encoder downsampling: mel frames per encoder output position.</summary>
    private const int InputStride = AudioConstants.NFrames / 1500;

    private readonly WhisperModel _model;
    private readonly WhisperTokenizer _tokenizer;
    private readonly GreedyDecoder _decoder;
    private readonly MelSpectrogram _mel;

    public Transcriber(WhisperModel model, WhisperTokenizer tokenizer)
    {
        _model = model;
        _tokenizer = tokenizer;
        _decoder = new GreedyDecoder(model, tokenizer);
        _mel = new MelSpectrogram(model.Config.NumMelBins, model.Device);
    }

    /// <summary>A window is treated as silence when no-speech is likely and confidence is low.</summary>
    public float NoSpeechThreshold { get; init; } = 0.6f;

    /// <summary>Average-log-prob below which a window is considered failed (and silence not overridden).</summary>
    public float LogProbThreshold { get; init; } = -1.0f;

    /// <summary>Transcribes 16 kHz mono samples.</summary>
    public TranscriptionResult Transcribe(float[] audio, DecodingOptions? options = null)
    {
        options ??= new DecodingOptions();

        using var noGrad = no_grad();
        using var scope = NewDisposeScope();

        Tensor mel = _mel.Compute(audio, padSamples: AudioConstants.NSamples); // [nMels, frames] fp32
        int contentFrames = (int)mel.shape[1] - AudioConstants.NFrames;
        if (contentFrames < 0)
        {
            contentFrames = 0;
        }

        // Detect the language once on the first window, then reuse it for every window.
        string language = options.Language ?? DetectLanguageOnce(mel);
        DecodingOptions windowOptions = options with { Language = language };

        var segments = new List<Segment>();
        var allTextTokens = new List<int>();
        int seek = 0;
        int segmentId = 0;
        float timePrecision = AudioConstants.TimePrecision;

        while (seek < contentFrames)
        {
            using var windowScope = NewDisposeScope();

            float timeOffset = seek * AudioConstants.SecondsPerFrame;
            int segmentSize = Math.Min(AudioConstants.NFrames, contentFrames - seek);

            Tensor melSegment = SliceWindow(mel, seek, segmentSize);
            Tensor features = _model.EncodeAudio(melSegment);
            DecodingResult result = _decoder.Decode(features, windowOptions);

            if (ShouldSkip(result))
            {
                seek += segmentSize;
                continue;
            }

            seek = EmitSegments(result, segments, allTextTokens, ref segmentId, timeOffset, seek, segmentSize, timePrecision);
        }

        // Decode the full concatenated token stream so word-initial leading spaces are preserved
        // across segment boundaries (matching the reference transcribe()).
        string text = _tokenizer.Decode(allTextTokens).Trim();
        return new TranscriptionResult
        {
            Text = text,
            Language = language,
            Segments = segments,
        };
    }

    private string DetectLanguageOnce(Tensor mel)
    {
        if (!_model.Config.IsMultilingual)
        {
            return "en";
        }

        using var windowScope = NewDisposeScope();

        // The mel always spans >= NFrames here (Compute was called with 30 s of zero padding), so
        // this slices content plus real log-mel silence — matching the reference pad_or_trim
        // window used for language detection.
        Tensor melSegment = SliceWindow(mel, 0, AudioConstants.NFrames);
        Tensor features = _model.EncodeAudio(melSegment);
        return _decoder.DetectLanguage(features).Language;
    }

    private bool ShouldSkip(DecodingResult result)
    {
        bool skip = result.NoSpeechProb > NoSpeechThreshold;
        if (result.AvgLogProb > LogProbThreshold)
        {
            skip = false;
        }

        return skip;
    }

    /// <summary>
    /// Splits one window's tokens into timestamped segments and returns the advanced seek position,
    /// following Whisper's rules for paired timestamps and lone trailing timestamps.
    /// </summary>
    private int EmitSegments(
        DecodingResult result,
        List<Segment> segments,
        List<int> allTextTokens,
        ref int segmentId,
        float timeOffset,
        int seek,
        int segmentSize,
        float timePrecision)
    {
        IReadOnlyList<int> tokens = result.Tokens;
        int tb = _tokenizer.TimestampBegin;
        int n = tokens.Count;

        bool IsTs(int i) => tokens[i] >= tb;

        bool singleTimestampEnding = n >= 2 && !IsTs(n - 2) && IsTs(n - 1);

        // Boundaries where two timestamp tokens sit next to each other.
        var consecutive = new List<int>();
        for (int i = 0; i + 1 < n; i++)
        {
            if (IsTs(i) && IsTs(i + 1))
            {
                consecutive.Add(i + 1);
            }
        }

        if (consecutive.Count > 0)
        {
            var slices = new List<int>(consecutive);
            if (singleTimestampEnding)
            {
                slices.Add(n);
            }

            int lastSlice = 0;
            foreach (int currentSlice in slices)
            {
                int startTs = tokens[lastSlice] - tb;
                int endTs = tokens[currentSlice - 1] - tb;
                AddSegment(segments, allTextTokens, ref segmentId, result,
                    timeOffset + (startTs * timePrecision),
                    timeOffset + (endTs * timePrecision),
                    tokens, lastSlice, currentSlice);
                lastSlice = currentSlice;
            }

            if (singleTimestampEnding)
            {
                return seek + segmentSize;
            }

            int lastTimestampPos = tokens[lastSlice - 1] - tb;
            return seek + (lastTimestampPos * InputStride);
        }

        // No paired timestamps: emit the whole window as one segment.
        float duration = segmentSize * AudioConstants.SecondsPerFrame;
        int lastTs = -1;
        for (int i = 0; i < n; i++)
        {
            if (IsTs(i))
            {
                lastTs = tokens[i];
            }
        }

        if (lastTs >= 0 && lastTs != tb)
        {
            duration = (lastTs - tb) * timePrecision;
        }

        AddSegment(segments, allTextTokens, ref segmentId, result, timeOffset, timeOffset + duration, tokens, 0, n);
        return seek + segmentSize;
    }

    private void AddSegment(
        List<Segment> segments,
        List<int> allTextTokens,
        ref int segmentId,
        DecodingResult result,
        float start,
        float end,
        IReadOnlyList<int> tokens,
        int from,
        int to)
    {
        var textTokens = new List<int>();
        for (int i = from; i < to; i++)
        {
            if (tokens[i] < _tokenizer.Eot)
            {
                textTokens.Add(tokens[i]);
            }
        }

        // Contribute to the global token stream even if this slice trims to empty, so the
        // concatenated transcript matches the reference exactly.
        allTextTokens.AddRange(textTokens);

        string text = _tokenizer.Decode(textTokens).Trim();
        if (text.Length == 0)
        {
            return;
        }

        segments.Add(new Segment
        {
            Id = segmentId++,
            Start = start,
            End = end,
            Text = text,
            Tokens = textTokens,
            AvgLogProb = result.AvgLogProb,
            NoSpeechProb = result.NoSpeechProb,
            CompressionRatio = result.CompressionRatio,
        });
    }

    /// <summary>
    /// Slices a fixed 30-second (<see cref="AudioConstants.NFrames"/>) window starting at
    /// <paramref name="seek"/>, zero-padding on the right if needed, in the model dtype.
    /// </summary>
    private Tensor SliceWindow(Tensor mel, int seek, int segmentSize)
    {
        long nMels = mel.shape[0];
        long copy = Math.Min(segmentSize, mel.shape[1] - seek);

        Tensor window = zeros([nMels, AudioConstants.NFrames], dtype: ScalarType.Float32, device: _model.Device);
        window.narrow(1, 0, copy).copy_(mel.narrow(1, seek, copy));
        return window.to(_model.Dtype);
    }

    public void Dispose() => _mel.Dispose();
}
