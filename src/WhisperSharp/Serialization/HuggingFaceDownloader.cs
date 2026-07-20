namespace WhisperSharp.Serialization;

/// <summary>
/// Downloads the files WhisperSharp needs (config, weights, tokenizer) for a Whisper checkpoint
/// from the Hugging Face Hub. Requires network access; for fully offline use, fetch the files with
/// <c>huggingface-cli</c> and point the loader at the directory instead.
/// </summary>
public static class HuggingFaceDownloader
{
    private static readonly string[] RequiredFiles =
        ["config.json", "model.safetensors", "vocab.json", "merges.txt"];

    /// <summary>
    /// Downloads a model repository (e.g. <c>"openai/whisper-base"</c>) into
    /// <paramref name="targetDirectory"/>, skipping files that already exist. Returns the directory.
    /// </summary>
    public static async Task<string> DownloadAsync(
        string repository,
        string targetDirectory,
        string revision = "main",
        IProgress<string>? progress = null,
        CancellationToken cancellationToken = default)
    {
        Directory.CreateDirectory(targetDirectory);
        using var http = new HttpClient { Timeout = TimeSpan.FromMinutes(30) };
        http.DefaultRequestHeaders.UserAgent.ParseAdd("WhisperSharp/1.0");

        foreach (string file in RequiredFiles)
        {
            string destination = Path.Combine(targetDirectory, file);
            if (File.Exists(destination))
            {
                progress?.Report($"exists: {file}");
                continue;
            }

            string url = $"https://huggingface.co/{repository}/resolve/{revision}/{file}";
            progress?.Report($"downloading: {file}");

            using HttpResponseMessage response =
                await http.GetAsync(url, HttpCompletionOption.ResponseHeadersRead, cancellationToken)
                    .ConfigureAwait(false);
            response.EnsureSuccessStatusCode();

            string tempPath = destination + ".part";
            await using (FileStream fs = File.Create(tempPath))
            await using (Stream stream = await response.Content.ReadAsStreamAsync(cancellationToken).ConfigureAwait(false))
            {
                await stream.CopyToAsync(fs, cancellationToken).ConfigureAwait(false);
            }

            File.Move(tempPath, destination, overwrite: true);
        }

        progress?.Report("done");
        return targetDirectory;
    }
}
