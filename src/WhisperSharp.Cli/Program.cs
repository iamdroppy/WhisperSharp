using System.Diagnostics;
using WhisperSharp;
using WhisperSharp.Decoding;

var whisper = Whisper.LoadFromDirectory("whisper-turbo", new WhisperOptions { Device = "cuda", Fp16 = true });

Stopwatch watcher = Stopwatch.StartNew();
var result = whisper.Transcribe("adoedd.wav", new DecodingOptions
{
    Language = null,        // auto-detect
    Translate = false,
    Timestamps = true,
});
watcher.Stop();

Console.WriteLine($"Took {watcher.Elapsed}");

Console.WriteLine($"Detected language: {result.Language}");
foreach (var seg in result.Segments)
    Console.WriteLine($"[{seg.Start:F2}-{seg.End:F2}] {seg.Text}");

File.WriteAllText("interview.srt", result.ToSrt());