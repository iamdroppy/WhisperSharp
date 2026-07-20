using System.Globalization;
using System.Text;
using System.Text.Json;

namespace WhisperSharp.Tokenization;

/// <summary>
/// The Whisper tokenizer: a base byte-level BPE plus the structured special-token layout
/// (start-of-transcript, language tokens, task tokens, timestamps). Special-token ids are derived
/// "from the top" of the vocabulary, which is exact for English-only, multilingual (99 languages)
/// and large-v3 (100 languages) models alike.
/// </summary>
public sealed class WhisperTokenizer
{
    private readonly BytePairEncoder _bpe;

    public WhisperTokenizer(BytePairEncoder bpe, int vocabSize, int numLanguages)
    {
        _bpe = bpe;
        VocabSize = vocabSize;
        NumLanguages = numLanguages;

        TimestampBegin = vocabSize - 1501;
        NoTimestamps = TimestampBegin - 1;
        NoSpeech = TimestampBegin - 2;
        StartOfPrev = TimestampBegin - 3;
        StartOfLm = TimestampBegin - 4;
        Transcribe = TimestampBegin - 5;
        Translate = TimestampBegin - 6;
        FirstLanguageToken = Translate - numLanguages;
        Sot = FirstLanguageToken - 1;
        Eot = Sot - 1;

        NonSpeechTokens = ComputeNonSpeechTokens();
    }

    public int VocabSize { get; }

    public int NumLanguages { get; }

    public int Eot { get; }

    public int Sot { get; }

    public int FirstLanguageToken { get; }

    public int Translate { get; }

    public int Transcribe { get; }

    public int StartOfLm { get; }

    public int StartOfPrev { get; }

    public int NoSpeech { get; }

    public int NoTimestamps { get; }

    public int TimestampBegin { get; }

    /// <summary>The non-speech / punctuation tokens Whisper suppresses by default.</summary>
    public IReadOnlyList<int> NonSpeechTokens { get; }

    /// <summary>The token id for a language code (e.g. <c>"en"</c>), or -1 if unsupported.</summary>
    public int LanguageToken(string code)
    {
        int index = LanguageCodes.IndexOf(code);
        if (index < 0 || index >= NumLanguages)
        {
            return -1;
        }

        return FirstLanguageToken + index;
    }

    public bool IsLanguageToken(int token) =>
        token >= FirstLanguageToken && token < FirstLanguageToken + NumLanguages;

    public string? LanguageFromToken(int token) =>
        IsLanguageToken(token) ? LanguageCodes.Codes[token - FirstLanguageToken] : null;

    public bool IsTimestamp(int token) => token >= TimestampBegin;

    public bool IsSpecial(int token) => token >= Eot;

    public float TimestampToSeconds(int token) => (token - TimestampBegin) * Audio.AudioConstants.TimePrecision;

    public int SecondsToTimestamp(float seconds) =>
        TimestampBegin + (int)MathF.Round(seconds / Audio.AudioConstants.TimePrecision);

    /// <summary>
    /// The initial decoder context: <c>[sot, &lt;language&gt;, &lt;task&gt;]</c>, optionally followed
    /// by <c>&lt;notimestamps&gt;</c>.
    /// </summary>
    public List<int> SotSequence(string language, bool translate, bool withTimestamps)
    {
        int langToken = LanguageToken(language);
        if (langToken < 0)
        {
            throw new ArgumentException($"Unsupported language code '{language}'.", nameof(language));
        }

        var seq = new List<int> { Sot, langToken, translate ? Translate : Transcribe };
        if (!withTimestamps)
        {
            seq.Add(NoTimestamps);
        }

        return seq;
    }

    /// <summary>Encodes UTF-8 text into base BPE token ids (no special tokens).</summary>
    public List<int> Encode(string text) => _bpe.Encode(text);

    /// <summary>
    /// Decodes a token sequence to text. Special tokens (ids ≥ <see cref="Eot"/>) are dropped when
    /// <paramref name="skipSpecial"/> is true; otherwise they render as <c>&lt;|...|&gt;</c>.
    /// </summary>
    public string Decode(IEnumerable<int> tokens, bool skipSpecial = true)
    {
        var sb = new StringBuilder();
        var pending = new List<int>();

        void Flush()
        {
            if (pending.Count > 0)
            {
                sb.Append(_bpe.Decode(pending));
                pending.Clear();
            }
        }

        foreach (int token in tokens)
        {
            if (token < Eot)
            {
                pending.Add(token);
            }
            else if (!skipSpecial)
            {
                Flush();
                sb.Append(SpecialTokenText(token));
            }
        }

        Flush();
        return sb.ToString();
    }

    /// <summary>The textual form of a special token (for debugging / verbose output).</summary>
    public string SpecialTokenText(int token)
    {
        if (token == Eot)
        {
            return "<|endoftext|>";
        }

        if (token == Sot)
        {
            return "<|startoftranscript|>";
        }

        if (token == Translate)
        {
            return "<|translate|>";
        }

        if (token == Transcribe)
        {
            return "<|transcribe|>";
        }

        if (token == StartOfLm)
        {
            return "<|startoflm|>";
        }

        if (token == StartOfPrev)
        {
            return "<|startofprev|>";
        }

        if (token == NoSpeech)
        {
            return "<|nospeech|>";
        }

        if (token == NoTimestamps)
        {
            return "<|notimestamps|>";
        }

        if (IsLanguageToken(token))
        {
            return $"<|{LanguageFromToken(token)}|>";
        }

        if (IsTimestamp(token))
        {
            return $"<|{TimestampToSeconds(token).ToString("0.00", CultureInfo.InvariantCulture)}|>";
        }

        return $"<|{token}|>";
    }

    /// <summary>
    /// Loads a tokenizer from a model directory containing <c>vocab.json</c> and <c>merges.txt</c>.
    /// </summary>
    public static WhisperTokenizer FromDirectory(string directory, int vocabSize, int? numLanguages = null)
    {
        string vocabPath = Path.Combine(directory, "vocab.json");
        string mergesPath = Path.Combine(directory, "merges.txt");
        if (!File.Exists(vocabPath) || !File.Exists(mergesPath))
        {
            throw new FileNotFoundException(
                $"Expected vocab.json and merges.txt in '{directory}'.");
        }

        Dictionary<string, int> encoder = LoadVocab(vocabPath);
        List<(string, string)> merges = LoadMerges(mergesPath);
        var bpe = new BytePairEncoder(encoder, merges);
        int langs = numLanguages ?? (vocabSize >= 51866 ? 100 : 99);
        return new WhisperTokenizer(bpe, vocabSize, langs);
    }

    public static Dictionary<string, int> LoadVocab(string path)
    {
        using FileStream stream = File.OpenRead(path);
        using JsonDocument doc = JsonDocument.Parse(stream);
        var map = new Dictionary<string, int>();
        foreach (JsonProperty prop in doc.RootElement.EnumerateObject())
        {
            map[prop.Name] = prop.Value.GetInt32();
        }

        return map;
    }

    public static List<(string, string)> LoadMerges(string path)
    {
        var merges = new List<(string, string)>();
        foreach (string raw in File.ReadLines(path))
        {
            string line = raw;
            if (line.Length == 0 || line.StartsWith("#version", StringComparison.Ordinal))
            {
                continue;
            }

            int space = line.IndexOf(' ');
            if (space <= 0 || space >= line.Length - 1)
            {
                continue;
            }

            merges.Add((line[..space], line[(space + 1)..]));
        }

        return merges;
    }

    /// <summary>
    /// Replicates Whisper's dynamic <c>non_speech_tokens</c>: punctuation and musical symbols whose
    /// encoding is a single token (so suppressing them removes formatting artefacts, not speech).
    /// </summary>
    private IReadOnlyList<int> ComputeNonSpeechTokens()
    {
        var result = new SortedSet<int>();

        void AddFirst(string s)
        {
            List<int> enc = _bpe.Encode(s);
            if (enc.Count > 0)
            {
                result.Add(enc[0]);
            }
        }

        AddFirst(" -");
        AddFirst(" '");

        var symbols = new List<string>();
        foreach (char c in "\"#()*+/:;<=>@[\\]^_`{|}~「」『』")
        {
            symbols.Add(c.ToString());
        }

        symbols.AddRange("<< >> <<< >>> -- --- -( -[ (' (\" (( )) ((( ))) [[ ]] {{ }} ♪♪ ♪♪♪"
            .Split(' ', StringSplitOptions.RemoveEmptyEntries));

        var miscellaneous = new HashSet<string>();
        foreach (char c in "♩♪♫♬♭♮♯")
        {
            miscellaneous.Add(c.ToString());
        }

        foreach (string symbol in symbols.Concat(miscellaneous))
        {
            bool misc = miscellaneous.Contains(symbol);
            foreach (string variant in new[] { symbol, " " + symbol })
            {
                List<int> enc = _bpe.Encode(variant);
                if (enc.Count == 0)
                {
                    continue;
                }

                if (enc.Count == 1 || misc)
                {
                    result.Add(enc[0]);
                }
            }
        }

        return result.ToArray();
    }
}
