namespace WhisperSharp.Numerics;

/// <summary>
/// Small CPU helpers for single vocabulary-sized logit rows. The heavy math runs on libtorch
/// (see the model classes); these operate on the one row per decode step that is pulled back to
/// the CPU for the logit-filter grammar and argmax sampling.
/// </summary>
public static class FloatOps
{
    /// <summary>In place numerically-stable softmax over a span.</summary>
    public static void SoftmaxInPlace(Span<float> row)
    {
        float max = Max(row);
        double sum = 0;
        for (int i = 0; i < row.Length; i++)
        {
            float e = MathF.Exp(row[i] - max);
            row[i] = e;
            sum += e;
        }

        float inv = (float)(1.0 / sum);
        for (int i = 0; i < row.Length; i++)
        {
            row[i] *= inv;
        }
    }

    /// <summary>Log-softmax over a span, returning a fresh array (input untouched).</summary>
    public static float[] LogSoftmax(ReadOnlySpan<float> row)
    {
        float max = Max(row);
        double sum = 0;
        for (int i = 0; i < row.Length; i++)
        {
            sum += Math.Exp(row[i] - max);
        }

        float logSum = max + (float)Math.Log(sum);
        var result = new float[row.Length];
        for (int i = 0; i < row.Length; i++)
        {
            result[i] = row[i] - logSum;
        }

        return result;
    }

    /// <summary>The index of the maximum element (argmax) of a span.</summary>
    public static int ArgMax(ReadOnlySpan<float> row)
    {
        int best = 0;
        float bestVal = row[0];
        for (int i = 1; i < row.Length; i++)
        {
            if (row[i] > bestVal)
            {
                bestVal = row[i];
                best = i;
            }
        }

        return best;
    }

    private static float Max(ReadOnlySpan<float> row)
    {
        float max = float.NegativeInfinity;
        for (int i = 0; i < row.Length; i++)
        {
            if (row[i] > max)
            {
                max = row[i];
            }
        }

        return max;
    }
}
