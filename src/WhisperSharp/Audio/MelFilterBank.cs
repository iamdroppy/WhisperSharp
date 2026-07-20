namespace WhisperSharp.Audio;

/// <summary>
/// Builds a mel filterbank matrix matching <c>librosa.filters.mel(sr, n_fft, n_mels, htk=False,
/// norm='slaney')</c> — the exact construction Whisper bakes into <c>mel_filters.npz</c>. The
/// result is a flat row-major <c>[n_mels, n_fft/2 + 1]</c> array applied to STFT power spectra.
/// </summary>
public static class MelFilterBank
{
    /// <summary>Creates the filterbank for the given mel-band count (Whisper uses 80 or 128).</summary>
    public static float[] Create(int nMels, int nFft = AudioConstants.NFft, int sampleRate = AudioConstants.SampleRate)
    {
        int nFreqs = (nFft / 2) + 1;
        double fMin = 0.0;
        double fMax = sampleRate / 2.0;

        // FFT bin centre frequencies.
        var fftFreqs = new double[nFreqs];
        for (int k = 0; k < nFreqs; k++)
        {
            fftFreqs[k] = (double)k * sampleRate / nFft;
        }

        // n_mels + 2 mel points, evenly spaced on the Slaney mel scale, mapped back to Hz.
        double melMin = HzToMel(fMin);
        double melMax = HzToMel(fMax);
        var melPoints = new double[nMels + 2];
        for (int i = 0; i < melPoints.Length; i++)
        {
            double mel = melMin + ((melMax - melMin) * i / (nMels + 1));
            melPoints[i] = MelToHz(mel);
        }

        var weights = new float[nMels * nFreqs];
        for (int m = 0; m < nMels; m++)
        {
            double lower = melPoints[m];
            double center = melPoints[m + 1];
            double upper = melPoints[m + 2];
            double leftWidth = center - lower;
            double rightWidth = upper - center;

            // Slaney area normalisation: scale so each triangle has unit area.
            double enorm = 2.0 / (upper - lower);

            for (int k = 0; k < nFreqs; k++)
            {
                double freq = fftFreqs[k];
                double rampLeft = leftWidth > 0 ? (freq - lower) / leftWidth : 0.0;
                double rampRight = rightWidth > 0 ? (upper - freq) / rightWidth : 0.0;
                double w = Math.Max(0.0, Math.Min(rampLeft, rampRight));
                weights[(m * nFreqs) + k] = (float)(w * enorm);
            }
        }

        return weights;
    }

    /// <summary>Hz → mel using the Slaney (HTK=false) scale used by librosa.</summary>
    private static double HzToMel(double freq)
    {
        const double fMin = 0.0;
        const double fSp = 200.0 / 3.0;
        double mel = (freq - fMin) / fSp;

        const double minLogHz = 1000.0;
        double minLogMel = (minLogHz - fMin) / fSp;
        double logStep = Math.Log(6.4) / 27.0;
        if (freq >= minLogHz)
        {
            mel = minLogMel + (Math.Log(freq / minLogHz) / logStep);
        }

        return mel;
    }

    /// <summary>Mel → Hz, the inverse of <see cref="HzToMel"/>.</summary>
    private static double MelToHz(double mel)
    {
        const double fMin = 0.0;
        const double fSp = 200.0 / 3.0;
        double freq = fMin + (fSp * mel);

        const double minLogHz = 1000.0;
        double minLogMel = (minLogHz - fMin) / fSp;
        double logStep = Math.Log(6.4) / 27.0;
        if (mel >= minLogMel)
        {
            freq = minLogHz * Math.Exp(logStep * (mel - minLogMel));
        }

        return freq;
    }
}
