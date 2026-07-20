using WhisperSharp.Audio;
using WhisperSharp.Decoding;
using WhisperSharp.Models;
using WhisperSharp.Tokenization;
using WhisperSharp.Transcription;
using TorchSharp;
using static TorchSharp.torch;

namespace WhisperSharp;

/// <summary>
/// The high-level entry point. Loads a Hugging Face Whisper checkpoint (config + safetensors +
/// tokenizer) from a directory onto a torch device (CUDA when available) and transcribes audio.
/// </summary>
/// <example>
/// <code>
/// using var whisper = Whisper.LoadFromDirectory("models/whisper-base");
/// var result = whisper.Transcribe("speech.wav");
/// Console.WriteLine(result.Text);
/// </code>
/// </example>
public sealed class Whisper : IDisposable
{
    private readonly Transcriber _transcriber;

    private Whisper(WhisperModel model, WhisperTokenizer tokenizer)
    {
        Model = model;
        Tokenizer = tokenizer;
        _transcriber = new Transcriber(model, tokenizer);
    }

    public WhisperModel Model { get; }

    public WhisperTokenizer Tokenizer { get; }

    /// <summary>The compute device in use: <c>"cuda"</c> or <c>"cpu"</c>.</summary>
    public string Device => Model.Device.type == DeviceType.CUDA ? "cuda" : "cpu";

    /// <summary>True when the model runs in half precision.</summary>
    public bool Fp16 => Model.Dtype == ScalarType.Float16;

    /// <summary>
    /// Loads a model directory containing <c>config.json</c>, a <c>*.safetensors</c> weights file,
    /// <c>vocab.json</c> and <c>merges.txt</c>. <paramref name="options"/> selects the device and
    /// precision (default: CUDA + FP16 when a GPU is available, otherwise CPU + FP32).
    /// </summary>
    public static Whisper LoadFromDirectory(string directory, WhisperOptions? options = null)
    {
        if (!Directory.Exists(directory))
        {
            throw new DirectoryNotFoundException($"Model directory '{directory}' does not exist.");
        }

        WhisperModel model = WhisperModelLoader.LoadFromDirectory(directory, options);
        WhisperTokenizer tokenizer = WhisperTokenizer.FromDirectory(
            directory, model.Config.VocabSize, model.Config.NumLanguages);
        return new Whisper(model, tokenizer);
    }

    /// <summary>Constructs from already-loaded components (useful for testing or custom loaders).</summary>
    public static Whisper FromComponents(WhisperModel model, WhisperTokenizer tokenizer) =>
        new(model, tokenizer);

    /// <summary>Transcribes a WAV file (any sample rate/channel count; converted to 16 kHz mono).</summary>
    public TranscriptionResult Transcribe(string audioPath, DecodingOptions? options = null)
    {
        float[] audio = WavFile.ReadAsMono16k(audioPath);
        return _transcriber.Transcribe(audio, options);
    }

    /// <summary>Transcribes 16 kHz mono float samples in [-1, 1].</summary>
    public TranscriptionResult Transcribe(float[] audio, DecodingOptions? options = null) =>
        _transcriber.Transcribe(audio, options);

    public void Dispose()
    {
        _transcriber.Dispose();
        Model.Dispose();
    }
}
