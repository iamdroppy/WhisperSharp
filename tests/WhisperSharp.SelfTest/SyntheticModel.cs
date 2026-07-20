using WhisperSharp.Models;
using WhisperSharp.Serialization;
using static TorchSharp.torch;

namespace WhisperSharp.SelfTest;

/// <summary>
/// Builds a tiny randomly-initialised Whisper model (CPU, float32) so the full
/// encoder/decoder/KV-cache pipeline can be exercised end to end without downloading real weights.
/// </summary>
public static class SyntheticModel
{
    public static readonly WhisperConfig Config = new()
    {
        NumMelBins = 8,
        DModel = 16,
        EncoderLayers = 2,
        EncoderAttentionHeads = 4,
        DecoderLayers = 2,
        DecoderAttentionHeads = 4,
        VocabSize = 50,
        MaxSourcePositions = 8,
        MaxTargetPositions = 12,
    };

    public static WhisperModel Build(int seed = 1234)
    {
        var rng = new Random(seed);
        int d = Config.DModel;
        int mlp = 4 * d;

        var conv1 = new Conv1dLayer(
            RandomTensor(rng, d, Config.NumMelBins, 3), RandomTensor(rng, d), stride: 1, padding: 1);
        var conv2 = new Conv1dLayer(
            RandomTensor(rng, d, d, 3), RandomTensor(rng, d), stride: 2, padding: 1);

        Tensor encPos = RandomTensor(rng, Config.MaxSourcePositions, d);
        var encBlocks = new ResidualAttentionBlock[Config.EncoderLayers];
        for (int i = 0; i < encBlocks.Length; i++)
        {
            encBlocks[i] = new ResidualAttentionBlock(
                Attention(rng, d, Config.EncoderAttentionHeads),
                LayerNorm(rng, d),
                null, null,
                Linear(rng, mlp, d), Linear(rng, d, mlp),
                LayerNorm(rng, d));
        }

        var encoder = new AudioEncoder(conv1, conv2, encPos, encBlocks, LayerNorm(rng, d));

        Tensor tokenEmb = RandomTensor(rng, Config.VocabSize, d);
        Tensor decPos = RandomTensor(rng, Config.MaxTargetPositions, d);
        var decBlocks = new ResidualAttentionBlock[Config.DecoderLayers];
        for (int i = 0; i < decBlocks.Length; i++)
        {
            decBlocks[i] = new ResidualAttentionBlock(
                Attention(rng, d, Config.DecoderAttentionHeads),
                LayerNorm(rng, d),
                Attention(rng, d, Config.DecoderAttentionHeads),
                LayerNorm(rng, d),
                Linear(rng, mlp, d), Linear(rng, d, mlp),
                LayerNorm(rng, d));
        }

        var decoder = new TextDecoder(tokenEmb, decPos, decBlocks, LayerNorm(rng, d), tokenEmb);
        return new WhisperModel(Config, encoder, decoder, CPU, ScalarType.Float32);
    }

    private static MultiHeadAttention Attention(Random rng, int d, int heads) =>
        new(Linear(rng, d, d), Linear(rng, d, d), Linear(rng, d, d), Linear(rng, d, d), heads);

    private static LinearLayer Linear(Random rng, int outF, int inF) =>
        new(RandomTensor(rng, outF, inF), RandomTensor(rng, outF));

    private static LayerNormLayer LayerNorm(Random rng, int d)
    {
        var gamma = new float[d];
        var beta = new float[d];
        for (int i = 0; i < d; i++)
        {
            gamma[i] = 1f + ((float)rng.NextDouble() - 0.5f) * 0.1f;
            beta[i] = ((float)rng.NextDouble() - 0.5f) * 0.1f;
        }

        return new LayerNormLayer(tensor(gamma), tensor(beta));
    }

    private static Tensor RandomTensor(Random rng, params int[] shape)
    {
        long count = 1;
        foreach (int s in shape)
        {
            count *= s;
        }

        var data = new float[count];
        for (int i = 0; i < data.Length; i++)
        {
            data[i] = ((float)rng.NextDouble() - 0.5f) * 0.2f;
        }

        var longShape = new long[shape.Length];
        for (int i = 0; i < shape.Length; i++)
        {
            longShape[i] = shape[i];
        }

        return tensor(data).reshape(longShape);
    }
}
