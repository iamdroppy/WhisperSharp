using WhisperSharp.SelfTest;
using static TorchSharp.torch;

Console.WriteLine("WhisperSharp self-test (TorchSharp backend)");
Console.WriteLine("===========================================");
Console.WriteLine($"CUDA available: {cuda.is_available()} (tests run on CPU/FP32 for determinism)");

var harness = new Harness();

Tests.TorchOps(harness);
Tests.Stft(harness);
Tests.Audio(harness);
Tests.Tokenizer(harness);
Tests.SafeTensors(harness);
Tests.Conv(harness);
Tests.ModelPipeline(harness);

harness.Summary();
return harness.Failed == 0 ? 0 : 1;
