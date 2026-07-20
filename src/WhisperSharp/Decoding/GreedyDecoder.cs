using System.Runtime.InteropServices;
using WhisperSharp.Models;
using WhisperSharp.Numerics;
using WhisperSharp.Tokenization;
using static TorchSharp.torch;

namespace WhisperSharp.Decoding;

/// <summary>
/// Greedy (temperature 0 / argmax) decoding of a single 30-second window, including language
/// detection, the suppression/timestamp logit filters, an incremental KV cache, and the no-speech /
/// average-log-probability statistics used for quality gating. The transformer forward passes run
/// on the torch device; the single logit row per step is pulled back to the CPU for the filter
/// grammar and argmax.
/// </summary>
public sealed class GreedyDecoder
{
    private readonly WhisperModel _model;
    private readonly WhisperTokenizer _tok;

    public GreedyDecoder(WhisperModel model, WhisperTokenizer tokenizer)
    {
        _model = model;
        _tok = tokenizer;
    }

    /// <summary>Detects the spoken language from encoder features using a single decoder step.</summary>
    public (string Language, IReadOnlyDictionary<string, float> Probabilities) DetectLanguage(Tensor audioFeatures)
    {
        Span<int> sot = [_tok.Sot];
        float[] row;
        using (NewDisposeScope())
        {
            Tensor logits = _model.Decoder.Forward(sot, audioFeatures, cache: null);
            row = TorchUtil.RowToFloatArray(logits, 0);
        }

        for (int i = 0; i < row.Length; i++)
        {
            if (!_tok.IsLanguageToken(i))
            {
                row[i] = float.NegativeInfinity;
            }
        }

        FloatOps.SoftmaxInPlace(row);

        var probs = new Dictionary<string, float>();
        int best = _tok.FirstLanguageToken;
        float bestProb = -1f;
        for (int t = _tok.FirstLanguageToken; t < _tok.FirstLanguageToken + _tok.NumLanguages; t++)
        {
            string? code = _tok.LanguageFromToken(t);
            if (code is null)
            {
                continue;
            }

            probs[code] = row[t];
            if (row[t] > bestProb)
            {
                bestProb = row[t];
                best = t;
            }
        }

        return (_tok.LanguageFromToken(best) ?? "en", probs);
    }

    /// <summary>Greedily decodes one window of encoder features.</summary>
    public DecodingResult Decode(Tensor audioFeatures, DecodingOptions options)
    {
        string language = options.Language
            ?? (_model.Config.IsMultilingual ? DetectLanguage(audioFeatures).Language : "en");

        List<int> initial = _tok.SotSequence(language, options.Translate, options.Timestamps);
        int sampleBegin = initial.Count;
        int vocab = (int)_model.Decoder.VocabSize;
        var filters = new LogitFilters(_tok, options, sampleBegin, vocab);

        using var decodeScope = NewDisposeScope();
        using KvCache cache = _model.CreateCache();
        var tokens = new List<int>(initial);

        float[] sotRow;
        float[] logits;
        using (NewDisposeScope())
        {
            Tensor initialLogits = _model.Decoder.Forward(CollectionsMarshal.AsSpan(initial), audioFeatures, cache);

            // No-speech probability comes from the distribution at the start-of-transcript position.
            sotRow = TorchUtil.RowToFloatArray(initialLogits, 0);
            logits = TorchUtil.RowToFloatArray(initialLogits, initialLogits.shape[0] - 1);
        }

        FloatOps.SoftmaxInPlace(sotRow);
        float noSpeechProb = sotRow[_tok.NoSpeech];

        int defaultSampleLength = (int)_model.Decoder.MaxPositions / 2;
        int requested = options.SampleLength ?? defaultSampleLength;
        int maxLength = Math.Min(requested, (int)_model.Decoder.MaxPositions - sampleBegin - 1);

        double sumLogProb = 0;
        int sampledCount = 0;

        while (true)
        {
            filters.Apply(logits, tokens);
            int next = FloatOps.ArgMax(logits);

            // The chosen token's log-probability is accumulated every step, including the EOT step
            // (matching the reference, which divides the sum by sampledCount + 1).
            float[] logProbs = FloatOps.LogSoftmax(logits);
            sumLogProb += logProbs[next];

            if (next == _tok.Eot)
            {
                break;
            }

            sampledCount++;
            tokens.Add(next);

            if (tokens.Count - sampleBegin >= maxLength)
            {
                break;
            }

            Span<int> step = [next];
            using (NewDisposeScope())
            {
                Tensor stepLogits = _model.Decoder.Forward(step, audioFeatures, cache);
                logits = TorchUtil.RowToFloatArray(stepLogits, 0);
            }
        }

        var sampled = new List<int>(tokens.Count - sampleBegin);
        for (int i = sampleBegin; i < tokens.Count; i++)
        {
            sampled.Add(tokens[i]);
        }

        string text = _tok.Decode(sampled);

        // Reference denominator: number of sampled (non-EOT) tokens plus one for the EOT step.
        float avgLogProb = (float)(sumLogProb / (sampledCount + 1));

        return new DecodingResult
        {
            Tokens = sampled,
            Text = text,
            Language = language,
            AvgLogProb = avgLogProb,
            NoSpeechProb = noSpeechProb,
            CompressionRatio = DecodingResult.ComputeCompressionRatio(text),
        };
    }
}
