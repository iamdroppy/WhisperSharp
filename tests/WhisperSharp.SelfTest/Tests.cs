using System.Buffers.Binary;
using System.Text;
using WhisperSharp.Audio;
using WhisperSharp.Models;
using WhisperSharp.Numerics;
using WhisperSharp.Serialization;
using WhisperSharp.Tokenization;
using static TorchSharp.torch;

namespace WhisperSharp.SelfTest;

/// <summary>The individual self-test cases, grouped by component. All torch tests run on CPU/FP32.</summary>
public static class Tests
{
    public static void TorchOps(Harness h)
    {
        h.Section("Torch ops");

        // CPU softmax helpers used on logit rows.
        var logits = new float[] { 1f, 2f, 3f, -1f, 0f };
        var probs = (float[])logits.Clone();
        FloatOps.SoftmaxInPlace(probs);
        h.Approx("softmax sums to 1", probs.Sum(), 1.0, 1e-6);
        h.Check("softmax preserves argmax", FloatOps.ArgMax(probs) == 2);

        float[] logProbs = FloatOps.LogSoftmax(logits);
        h.Approx("logsoftmax exp sums to 1", logProbs.Sum(v => Math.Exp(v)), 1.0, 1e-6);

        using var scope = NewDisposeScope();

        // LayerNorm with gamma=1, beta=0 yields ~zero mean, ~unit variance.
        var ln = new LayerNormLayer(ones(6), zeros(6));
        Tensor x = tensor(new float[] { 1f, 2f, 3f, 4f, 5f, 6f }).reshape(1, 6);
        float[] normed = TorchUtil.ToFloatArray(ln.Forward(x));
        double mean = normed.Average();
        double var = normed.Select(v => (v - mean) * (v - mean)).Average();
        h.Approx("layernorm mean ~0", mean, 0.0, 1e-5);
        h.Approx("layernorm var ~1", var, 1.0, 1e-3);

        // Exact (erf) GELU reference values.
        float[] gelu = TorchUtil.ToFloatArray(nn.functional.gelu(tensor(new float[] { 0f, 1f, -1f })));
        h.Approx("gelu(0)=0", gelu[0], 0.0, 1e-6);
        h.Approx("gelu(1)≈0.8413", gelu[1], 0.8413447, 1e-3);
        h.Approx("gelu(-1)≈-0.1587", gelu[2], -0.1586553, 1e-3);

        // Linear: y = x Wᵀ + b against a naive reference.
        var rng = new Random(7);
        float[] xa = RandomArray(rng, 5 * 4);
        float[] wa = RandomArray(rng, 3 * 4);
        var bias = new float[] { 0.5f, -0.5f, 1f };
        var linear = new LinearLayer(tensor(wa).reshape(3, 4), tensor(bias));
        float[] y = TorchUtil.ToFloatArray(linear.Forward(tensor(xa).reshape(5, 4)));

        var expected = new float[5 * 3];
        for (int i = 0; i < 5; i++)
        {
            for (int j = 0; j < 3; j++)
            {
                double sum = bias[j];
                for (int t = 0; t < 4; t++)
                {
                    sum += xa[(i * 4) + t] * wa[(j * 4) + t];
                }

                expected[(i * 3) + j] = (float)sum;
            }
        }

        h.Check("Linear matches naive", MaxDiff(y, expected) < 1e-4, MaxDiff(y, expected).ToString("G3"));
    }

    public static void Stft(Harness h)
    {
        h.Section("STFT (torch.fft.rfft, n=400)");
        const int n = 400;
        var rng = new Random(11);
        var input = new float[n];
        for (int i = 0; i < n; i++)
        {
            input[i] = (float)(rng.NextDouble() - 0.5);
        }

        using var scope = NewDisposeScope();
        Tensor spectrum = fft.rfft(tensor(input));
        float[] re = TorchUtil.ToFloatArray(spectrum.real);
        float[] im = TorchUtil.ToFloatArray(spectrum.imag);

        // Compare a handful of bins against the direct O(n^2) DFT.
        double maxErr = 0;
        foreach (int k in new[] { 0, 1, 7, 50, 199, 200 })
        {
            double sr = 0;
            double si = 0;
            for (int j = 0; j < n; j++)
            {
                double ang = -2.0 * Math.PI * j * k / n;
                sr += input[j] * Math.Cos(ang);
                si += input[j] * Math.Sin(ang);
            }

            maxErr = Math.Max(maxErr, Math.Abs(sr - re[k]));
            maxErr = Math.Max(maxErr, Math.Abs(si - im[k]));
        }

        h.Check("rfft matches direct DFT", maxErr < 1e-3, maxErr.ToString("G3"));
    }

    public static void Audio(Harness h)
    {
        h.Section("Audio frontend");
        int sr = AudioConstants.SampleRate;
        var audio = new float[sr]; // 1 second
        for (int i = 0; i < audio.Length; i++)
        {
            audio[i] = 0.5f * MathF.Sin(2f * MathF.PI * 440f * i / sr);
        }

        using var scope = NewDisposeScope();
        using var mel = new MelSpectrogram(80, CPU);
        Tensor m = mel.Compute(audio);
        h.Check("mel rows == 80", m.shape[0] == 80);
        h.Check("mel cols ~ frames", m.shape[1] == audio.Length / AudioConstants.HopLength, m.shape[1].ToString());

        float[] values = TorchUtil.ToFloatArray(m);
        h.Check("mel all finite", values.All(float.IsFinite));
        float min = values.Min();
        float max = values.Max();
        h.Check("mel dynamic range <= 2.0", (max - min) <= 2.0f + 1e-3f, (max - min).ToString("G4"));

        // Mel filterbank shape and non-negativity.
        float[] filters = MelFilterBank.Create(80);
        h.Check("filterbank shape [80,201]", filters.Length == 80 * 201);
        h.Check("filterbank non-negative", filters.All(v => v >= 0f));
        h.Check("filterbank has energy", filters.Any(v => v > 0f));

        // Anti-aliased resampler: DC is preserved, length is correct, and an in-band tone keeps
        // its amplitude after 48k -> 16k downsampling.
        var dc = Enumerable.Repeat(0.7f, 48000).ToArray();
        float[] dcOut = WavFile.Resample(dc, 48000, 16000);
        h.Check("resample length 48k->16k", Math.Abs(dcOut.Length - 16000) <= 1, dcOut.Length.ToString());
        float[] dcMid = dcOut.Skip(100).Take(dcOut.Length - 200).ToArray();
        h.Check("resample preserves DC", dcMid.All(v => Math.Abs(v - 0.7f) < 1e-3f));

        var tone = new float[48000];
        for (int i = 0; i < tone.Length; i++)
        {
            tone[i] = 0.5f * MathF.Sin(2f * MathF.PI * 500f * i / 48000f);
        }

        float[] toneOut = WavFile.Resample(tone, 48000, 16000);
        float[] toneMid = toneOut.Skip(200).Take(toneOut.Length - 400).ToArray();
        float peak = toneMid.Select(MathF.Abs).Max();
        h.Check("resample preserves in-band amplitude", peak is > 0.45f and < 0.55f, peak.ToString("G4"));
    }

    public static void Tokenizer(Harness h)
    {
        h.Section("Tokenizer");
        BytePairEncoder bpe = ByteOnlyBpe();

        // Byte-level round trip for arbitrary unicode.
        string text = "Héllo, 世界! 🎉 café";
        var ids = bpe.Encode(text);
        string roundTrip = bpe.Decode(ids);
        h.Check("BPE byte round trip", roundTrip == text, roundTrip);

        // Merge-all-occurrences: with (ab,a) ranked below (a,b), "abab" must merge to [ab, ab],
        // not [aba, b]. This is the GPT-2 bpe() behaviour the reference Whisper relies on.
        var mergeEncoder = new Dictionary<string, int> { ["a"] = 0, ["b"] = 1, ["ab"] = 2, ["aba"] = 3 };
        var mergeBpe = new BytePairEncoder(mergeEncoder, [("ab", "a"), ("a", "b")]);
        var mergeIds = mergeBpe.Encode("abab");
        h.Check("BPE merges all occurrences", mergeIds.SequenceEqual([2, 2]), string.Join(",", mergeIds));

        // Multilingual special-token layout (vocab 51865, 99 languages).
        var tok = new WhisperTokenizer(bpe, 51865, 99);
        h.Check("eot==50257", tok.Eot == 50257);
        h.Check("sot==50258", tok.Sot == 50258);
        h.Check("first lang==50259", tok.FirstLanguageToken == 50259);
        h.Check("translate==50358", tok.Translate == 50358);
        h.Check("transcribe==50359", tok.Transcribe == 50359);
        h.Check("no_timestamps==50363", tok.NoTimestamps == 50363);
        h.Check("timestamp_begin==50364", tok.TimestampBegin == 50364);
        h.Check("lang en==50259", tok.LanguageToken("en") == 50259);
        h.Check("lang de==50261", tok.LanguageToken("de") == 50261);
        h.Check("yue invalid in 99-lang", tok.LanguageToken("yue") == -1);
        h.Approx("ts 50364 -> 0.0s", tok.TimestampToSeconds(50364), 0.0, 1e-6);
        h.Approx("ts 51864 -> 30.0s", tok.TimestampToSeconds(51864), 30.0, 1e-4);
        h.Check("non-speech tokens non-empty", tok.NonSpeechTokens.Count > 0, tok.NonSpeechTokens.Count.ToString());

        // large-v3 layout (vocab 51866, 100 languages).
        var v3 = new WhisperTokenizer(bpe, 51866, 100);
        h.Check("v3 sot==50258", v3.Sot == 50258);
        h.Check("v3 timestamp_begin==50365", v3.TimestampBegin == 50365);
        h.Check("v3 yue valid", v3.LanguageToken("yue") == v3.FirstLanguageToken + 99);

        // SOT sequence construction.
        var seq = tok.SotSequence("en", translate: false, withTimestamps: true);
        h.Check("sot sequence", seq.Count == 3 && seq[0] == tok.Sot && seq[1] == 50259 && seq[2] == tok.Transcribe);
        var seqNoTs = tok.SotSequence("en", translate: false, withTimestamps: false);
        h.Check("sot sequence no timestamps", seqNoTs.Count == 4 && seqNoTs[3] == tok.NoTimestamps);
    }

    public static void SafeTensors(Harness h)
    {
        h.Section("safetensors");
        string path = Path.Combine(Path.GetTempPath(), $"whispersharp_test_{Guid.NewGuid():N}.safetensors");
        try
        {
            WriteSafeTensors(path);
            using var file = SafeTensorFile.Open(path);
            h.Check("contains f32", file.Contains("a_f32"));

            float[] a = file.ReadFloat("a_f32");
            h.Check("f32 shape", file.Shape("a_f32") is [2, 2]);
            h.Check("f32 values", Approx(a, [1f, 2f, 3f, 4f], 1e-6f));

            float[] b = file.ReadFloat("b_f16");
            h.Check("f16 values", Approx(b, [1.5f, -2f, 0.25f], 1e-3f));

            float[] c = file.ReadFloat("c_bf16");
            h.Check("bf16 values", Approx(c, [1f, -2f], 1e-2f));
        }
        finally
        {
            if (File.Exists(path))
            {
                File.Delete(path);
            }
        }
    }

    public static void Conv(Harness h)
    {
        h.Section("Conv1d");
        var rng = new Random(3);
        int inCh = 2;
        int outCh = 3;
        int k = 3;
        int time = 5;
        float[] weight = RandomArray(rng, outCh * inCh * k);
        float[] bias = RandomArray(rng, outCh);
        float[] input = RandomArray(rng, inCh * time);

        using var scope = NewDisposeScope();
        var conv = new Conv1dLayer(
            tensor(weight).reshape(outCh, inCh, k), tensor(bias), stride: 1, padding: 1);
        float[] output = TorchUtil.ToFloatArray(conv.Forward(tensor(input).reshape(inCh, time)));

        float[] naive = NaiveConv1d(input, weight, bias, outCh, inCh, k, time, stride: 1, pad: 1);
        h.Check("Conv1d matches naive", MaxDiff(output, naive) < 1e-4, MaxDiff(output, naive).ToString("G3"));
    }

    public static void ModelPipeline(Harness h)
    {
        h.Section("Model pipeline (synthetic weights)");
        using var scope = NewDisposeScope();
        using WhisperModel model = SyntheticModel.Build();

        var rng = new Random(99);
        Tensor mel = tensor(RandomArray(rng, SyntheticModel.Config.NumMelBins * 16))
            .reshape(SyntheticModel.Config.NumMelBins, 16);
        Tensor features = model.EncodeAudio(mel);
        h.Check("encoder output rows", features.shape[0] == SyntheticModel.Config.MaxSourcePositions,
            features.shape[0].ToString());
        h.Check("encoder output dim", features.shape[1] == SyntheticModel.Config.DModel);
        h.Check("encoder output finite", TorchUtil.ToFloatArray(features).All(float.IsFinite));

        int[] tokens = [3, 7, 1, 9];
        Tensor fullLogits = model.Decoder.Forward(tokens, features, cache: null);
        h.Check("decoder logits shape",
            fullLogits.shape[0] == 4 && fullLogits.shape[1] == SyntheticModel.Config.VocabSize);
        float[] full = TorchUtil.ToFloatArray(fullLogits);
        h.Check("decoder logits finite", full.All(float.IsFinite));

        // Incremental decoding with a KV cache must reproduce the full-sequence logits.
        int vocab = SyntheticModel.Config.VocabSize;
        using KvCache cache = model.CreateCache();
        double maxErr = 0;
        for (int i = 0; i < tokens.Length; i++)
        {
            int[] step = [tokens[i]];
            float[] row = TorchUtil.RowToFloatArray(model.Decoder.Forward(step, features, cache), 0);
            for (int c = 0; c < vocab; c++)
            {
                maxErr = Math.Max(maxErr, Math.Abs(row[c] - full[(i * vocab) + c]));
            }
        }

        h.Check("KV-cache incremental == full", maxErr < 1e-3, maxErr.ToString("G3"));
    }

    // ---- helpers ----

    private static BytePairEncoder ByteOnlyBpe()
    {
        var encoder = new Dictionary<string, int>();
        for (int b = 0; b < 256; b++)
        {
            encoder[ByteEncoder.Encode((byte)b).ToString()] = b;
        }

        return new BytePairEncoder(encoder, []);
    }

    private static float[] RandomArray(Random rng, int n)
    {
        var a = new float[n];
        for (int i = 0; i < n; i++)
        {
            a[i] = ((float)rng.NextDouble() - 0.5f) * 2f;
        }

        return a;
    }

    private static float[] NaiveConv1d(
        float[] input, float[] weight, float[] bias, int outCh, int inCh, int k, int time, int stride, int pad)
    {
        int timeOut = ((time + (2 * pad) - k) / stride) + 1;
        var output = new float[outCh * timeOut];
        for (int oc = 0; oc < outCh; oc++)
        {
            for (int t = 0; t < timeOut; t++)
            {
                double sum = bias[oc];
                for (int ic = 0; ic < inCh; ic++)
                {
                    for (int kk = 0; kk < k; kk++)
                    {
                        int tt = (t * stride) - pad + kk;
                        if (tt < 0 || tt >= time)
                        {
                            continue;
                        }

                        sum += weight[(((oc * inCh) + ic) * k) + kk] * input[(ic * time) + tt];
                    }
                }

                output[(oc * timeOut) + t] = (float)sum;
            }
        }

        return output;
    }

    private static double MaxDiff(float[] a, float[] b)
    {
        double max = 0;
        for (int i = 0; i < a.Length; i++)
        {
            max = Math.Max(max, Math.Abs(a[i] - b[i]));
        }

        return max;
    }

    private static bool Approx(float[] a, float[] b, float tol)
    {
        if (a.Length != b.Length)
        {
            return false;
        }

        for (int i = 0; i < a.Length; i++)
        {
            if (Math.Abs(a[i] - b[i]) > tol)
            {
                return false;
            }
        }

        return true;
    }

    private static void WriteSafeTensors(string path)
    {
        // Three tensors: F32 [2,2], F16 [3], BF16 [2].
        var f32 = new float[] { 1f, 2f, 3f, 4f };
        var f16Vals = new float[] { 1.5f, -2f, 0.25f };
        var bf16Vals = new float[] { 1f, -2f };

        var data = new List<byte>();
        int f32Begin = data.Count;
        foreach (float v in f32)
        {
            Span<byte> tmp = stackalloc byte[4];
            BinaryPrimitives.WriteSingleLittleEndian(tmp, v);
            data.AddRange(tmp.ToArray());
        }

        int f32End = data.Count;

        int f16Begin = data.Count;
        foreach (float v in f16Vals)
        {
            ushort bits = BitConverter.HalfToUInt16Bits((Half)v);
            Span<byte> tmp = stackalloc byte[2];
            BinaryPrimitives.WriteUInt16LittleEndian(tmp, bits);
            data.AddRange(tmp.ToArray());
        }

        int f16End = data.Count;

        int bf16Begin = data.Count;
        foreach (float v in bf16Vals)
        {
            ushort bits = (ushort)(BitConverter.SingleToUInt32Bits(v) >> 16);
            Span<byte> tmp = stackalloc byte[2];
            BinaryPrimitives.WriteUInt16LittleEndian(tmp, bits);
            data.AddRange(tmp.ToArray());
        }

        int bf16End = data.Count;

        string header =
            $"{{\"a_f32\":{{\"dtype\":\"F32\",\"shape\":[2,2],\"data_offsets\":[{f32Begin},{f32End}]}}," +
            $"\"b_f16\":{{\"dtype\":\"F16\",\"shape\":[3],\"data_offsets\":[{f16Begin},{f16End}]}}," +
            $"\"c_bf16\":{{\"dtype\":\"BF16\",\"shape\":[2],\"data_offsets\":[{bf16Begin},{bf16End}]}}}}";

        byte[] headerBytes = Encoding.UTF8.GetBytes(header);
        using var fs = File.Create(path);
        Span<byte> len = stackalloc byte[8];
        BinaryPrimitives.WriteUInt64LittleEndian(len, (ulong)headerBytes.Length);
        fs.Write(len);
        fs.Write(headerBytes);
        fs.Write(data.ToArray());
    }
}
