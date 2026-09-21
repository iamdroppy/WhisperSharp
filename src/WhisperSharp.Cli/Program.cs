using System.Diagnostics;
using Spectre.Console;
using WhisperSharp;
using WhisperSharp.Decoding;

AnsiConsole.Write(new FigletText("WhisperSharp").Color(Color.Cyan1));
AnsiConsole.MarkupLine("[grey]Fast local speech-to-text transcription[/]");

var whisper = await AnsiConsole.Status()
    .Spinner(Spinner.Known.Dots)
    .SpinnerStyle(Style.Parse("cyan"))
    .StartAsync("[cyan]Loading model...[/]", async _ =>
        await Task.Run(() => Whisper.LoadFromDirectory("whisper-turbo", new WhisperOptions { Device = "cuda", Fp16 = true })));

while (true)
{
    var filePath = AnsiConsole.Prompt(
        new TextPrompt<string>("[cyan]Enter the path to the audio file (or type 'exit' to quit):[/]")
            .Validate(path =>
            {
                if (path.Trim().ToLower() == "exit")
                    return ValidationResult.Success();
                return File.Exists(path)
                    ? ValidationResult.Success()
                    : ValidationResult.Error("[red]File does not exist.[/]");
            }));
    var savePath = AnsiConsole.Prompt(
        new TextPrompt<string>("[cyan]Enter the path to save the srt transcript (or type 'exit' to quit):[/]")
            .Validate(path =>
            {
                if (path.Trim().ToLower() == "exit")
                    return ValidationResult.Success();
                return !string.IsNullOrWhiteSpace(path)
                    ? ValidationResult.Success()
                    : ValidationResult.Error("[red]Invalid path.[/]");
            }));

    if (!filePath.EndsWith(".wav"))
    {
        Process? proc = Process.Start(new ProcessStartInfo("ffmpeg", $"-i {filePath} {Path.ChangeExtension(filePath, ".wav")}"));
       
        if (proc != null)
        {
            proc.WaitForExit();
        }
        else
        {
            AnsiConsole.MarkupLine("[red]Failed to start ffmpeg process.[/]");
            continue;
        }
        filePath = Path.ChangeExtension(filePath, ".wav");
    }

    var watcher = Stopwatch.StartNew();
    var result = await AnsiConsole.Status()
        .Spinner(Spinner.Known.Dots)
        .SpinnerStyle(Style.Parse("cyan"))
        .StartAsync($"[cyan]Transcribing {filePath}...[/]", _ => Task.Run(() => whisper.Transcribe(filePath,
            new DecodingOptions
            {
                Language = null, // auto-detect
                Translate = false,
                Timestamps = true,
            })));
    watcher.Stop();

    AnsiConsole.Write(
        new Panel(
                $"[bold green]Completed[/] in [cyan]{watcher.Elapsed}[/]\nDetected language: [yellow]{Markup.Escape(result.Language)}[/]")
            .Border(BoxBorder.Rounded)
            .BorderColor(Color.Green));

    var transcript = new Table()
        .Border(TableBorder.Rounded)
        .BorderColor(Color.Grey)
        .AddColumn(new TableColumn("[bold]Time[/]").Centered())
        .AddColumn(new TableColumn("[bold]Transcript[/]"));

    foreach (var seg in result.Segments)
        transcript.AddRow($"[grey]{seg.Start:F2}–{seg.End:F2}[/]", Markup.Escape(seg.Text));

    AnsiConsole.Write(transcript);

    File.WriteAllText(savePath, result.ToSrt());
}