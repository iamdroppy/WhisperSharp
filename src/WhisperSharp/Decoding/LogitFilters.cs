using WhisperSharp.Audio;
using WhisperSharp.Numerics;
using WhisperSharp.Tokenization;

namespace WhisperSharp.Decoding;

/// <summary>
/// The logit constraints Whisper applies before each sampling step: suppressing a blank first
/// token, suppressing the fixed non-speech / control token set, and enforcing the timestamp
/// grammar (timestamps appear in non-decreasing pairs, an initial-timestamp bound, and a
/// "prefer timestamp when its mass dominates" rule).
/// </summary>
public sealed class LogitFilters
{
    private const float NegInf = float.NegativeInfinity;

    private readonly WhisperTokenizer _tok;
    private readonly int _sampleBegin;
    private readonly int _vocab;
    private readonly bool _timestamps;
    private readonly bool _suppressBlank;
    private readonly int[] _blankTokens;
    private readonly bool[] _suppressMask;
    private readonly int _maxInitialTimestampIndex;

    public LogitFilters(WhisperTokenizer tok, DecodingOptions options, int sampleBegin, int vocab)
    {
        _tok = tok;
        _sampleBegin = sampleBegin;
        _vocab = vocab;
        _timestamps = options.Timestamps;
        _suppressBlank = options.SuppressBlank;

        var blank = new List<int>(tok.Encode(" ")) { tok.Eot };
        _blankTokens = blank.ToArray();

        _suppressMask = new bool[vocab];
        if (options.SuppressNonSpeech)
        {
            foreach (int t in tok.NonSpeechTokens)
            {
                Mark(t);
            }
        }

        // Always-suppressed control tokens (never valid mid-transcript).
        Mark(tok.Transcribe);
        Mark(tok.Translate);
        Mark(tok.Sot);
        Mark(tok.StartOfPrev);
        Mark(tok.StartOfLm);
        Mark(tok.NoSpeech);

        _maxInitialTimestampIndex = options.MaxInitialTimestamp >= 0
            ? (int)MathF.Round(options.MaxInitialTimestamp / AudioConstants.TimePrecision)
            : -1;
    }

    /// <summary>Applies all filters in place to <paramref name="logits"/> for the current sequence.</summary>
    public void Apply(Span<float> logits, IReadOnlyList<int> tokens)
    {
        SuppressBlank(logits, tokens.Count);
        SuppressTokens(logits);
        if (_timestamps)
        {
            ApplyTimestampRules(logits, tokens);
        }
    }

    private void Mark(int token)
    {
        if ((uint)token < (uint)_vocab)
        {
            _suppressMask[token] = true;
        }
    }

    private void SuppressBlank(Span<float> logits, int sequenceLength)
    {
        if (_suppressBlank && sequenceLength == _sampleBegin)
        {
            foreach (int t in _blankTokens)
            {
                if ((uint)t < (uint)_vocab)
                {
                    logits[t] = NegInf;
                }
            }
        }
    }

    private void SuppressTokens(Span<float> logits)
    {
        for (int i = 0; i < _vocab; i++)
        {
            if (_suppressMask[i])
            {
                logits[i] = NegInf;
            }
        }
    }

    private void ApplyTimestampRules(Span<float> logits, IReadOnlyList<int> tokens)
    {
        int tb = _tok.TimestampBegin;
        int eot = _tok.Eot;
        logits[_tok.NoTimestamps] = NegInf;

        int n = tokens.Count;
        int sampled = n - _sampleBegin;
        int lastTok = sampled >= 1 ? tokens[n - 1] : -1;
        int penTok = sampled >= 2 ? tokens[n - 2] : -1;
        bool lastWasTimestamp = sampled >= 1 && lastTok >= tb;
        bool penultimateWasTimestamp = sampled < 2 || penTok >= tb;

        if (lastWasTimestamp)
        {
            if (penultimateWasTimestamp)
            {
                // Two timestamps in a row: the next token must be text.
                for (int i = tb; i < _vocab; i++)
                {
                    logits[i] = NegInf;
                }
            }
            else
            {
                // A lone trailing timestamp: the next token must be a timestamp or EOT.
                for (int i = 0; i < eot; i++)
                {
                    logits[i] = NegInf;
                }
            }
        }

        // Timestamps must not decrease.
        int lastTimestamp = -1;
        for (int i = _sampleBegin; i < n; i++)
        {
            if (tokens[i] >= tb)
            {
                lastTimestamp = tokens[i];
            }
        }

        if (lastTimestamp >= 0)
        {
            int forbidUpTo = lastWasTimestamp && !penultimateWasTimestamp ? lastTimestamp : lastTimestamp + 1;
            for (int i = tb; i < forbidUpTo && i < _vocab; i++)
            {
                logits[i] = NegInf;
            }
        }

        if (n == _sampleBegin)
        {
            // The very first sampled token must be a timestamp.
            for (int i = 0; i < tb; i++)
            {
                logits[i] = NegInf;
            }

            if (_maxInitialTimestampIndex >= 0)
            {
                int lastAllowed = tb + _maxInitialTimestampIndex;
                for (int i = lastAllowed + 1; i < _vocab; i++)
                {
                    logits[i] = NegInf;
                }
            }
        }

        // If the total probability mass on timestamps exceeds the best text token, force a timestamp.
        float[] logprobs = FloatOps.LogSoftmax(logits);
        double timestampLogProb = LogSumExp(logprobs, tb, _vocab);
        float maxTextLogProb = float.NegativeInfinity;
        for (int i = 0; i < tb; i++)
        {
            if (logprobs[i] > maxTextLogProb)
            {
                maxTextLogProb = logprobs[i];
            }
        }

        if (timestampLogProb > maxTextLogProb)
        {
            for (int i = 0; i < tb; i++)
            {
                logits[i] = NegInf;
            }
        }
    }

    private static double LogSumExp(float[] values, int start, int end)
    {
        float max = float.NegativeInfinity;
        for (int i = start; i < end; i++)
        {
            if (values[i] > max)
            {
                max = values[i];
            }
        }

        if (float.IsNegativeInfinity(max))
        {
            return double.NegativeInfinity;
        }

        double sum = 0;
        for (int i = start; i < end; i++)
        {
            sum += Math.Exp(values[i] - max);
        }

        return max + Math.Log(sum);
    }
}
