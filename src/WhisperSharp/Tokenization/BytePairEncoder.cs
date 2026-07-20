using System.Collections.Concurrent;
using System.Text;
using System.Text.RegularExpressions;

namespace WhisperSharp.Tokenization;

/// <summary>
/// GPT-2 style byte-level BPE encoder/decoder. Whisper's tokenizer is exactly this scheme over a
/// vocabulary (<c>vocab.json</c>) and ordered merge list (<c>merges.txt</c>). Text is split by the
/// GPT-2 pre-tokenization regex, each piece encoded to bytes then to the printable byte alphabet,
/// then merged greedily by merge rank.
/// </summary>
public sealed partial class BytePairEncoder
{
    private readonly Dictionary<string, int> _encoder;
    private readonly Dictionary<int, string> _decoder;
    private readonly Dictionary<(string, string), int> _bpeRanks;
    private readonly ConcurrentDictionary<string, int[]> _cache = new();
    private readonly Regex _pattern = TokenizationPattern();

    public BytePairEncoder(
        Dictionary<string, int> encoder,
        IReadOnlyList<(string First, string Second)> merges)
    {
        _encoder = encoder;
        _decoder = new Dictionary<int, string>(encoder.Count);
        foreach (var (token, id) in encoder)
        {
            _decoder[id] = token;
        }

        _bpeRanks = new Dictionary<(string, string), int>(merges.Count);
        for (int i = 0; i < merges.Count; i++)
        {
            _bpeRanks[(merges[i].First, merges[i].Second)] = i;
        }
    }

    /// <summary>Number of base (non-special) tokens.</summary>
    public int Count => _encoder.Count;

    /// <summary>Looks up the id of an already byte-encoded vocabulary token, if present.</summary>
    public bool TryGetId(string token, out int id) => _encoder.TryGetValue(token, out id);

    /// <summary>Encodes UTF-8 text into base BPE token ids.</summary>
    public List<int> Encode(string text)
    {
        var ids = new List<int>();
        foreach (Match match in _pattern.Matches(text))
        {
            string piece = match.Value;
            byte[] bytes = Encoding.UTF8.GetBytes(piece);
            if (bytes.Length == 0)
            {
                continue;
            }

            var sb = new StringBuilder(bytes.Length);
            foreach (byte b in bytes)
            {
                sb.Append(ByteEncoder.Encode(b));
            }

            int[] tokenIds = BpeEncodeWord(sb.ToString());
            ids.AddRange(tokenIds);
        }

        return ids;
    }

    /// <summary>Decodes base BPE token ids back into UTF-8 text.</summary>
    public string Decode(IEnumerable<int> ids)
    {
        var bytes = new List<byte>();
        foreach (int id in ids)
        {
            if (!_decoder.TryGetValue(id, out string? token))
            {
                continue;
            }

            foreach (char c in token)
            {
                if (ByteEncoder.TryDecode(c, out byte b))
                {
                    bytes.Add(b);
                }
            }
        }

        return Encoding.UTF8.GetString(bytes.ToArray());
    }

    private int[] BpeEncodeWord(string word)
    {
        if (_cache.TryGetValue(word, out int[]? cached))
        {
            return cached;
        }

        // Start with one symbol per unicode "byte char".
        var symbols = new List<string>(word.Length);
        foreach (char c in word)
        {
            symbols.Add(c.ToString());
        }

        while (symbols.Count > 1)
        {
            // Find the single lowest-rank adjacent bigram across the whole word.
            int bestRank = int.MaxValue;
            string? first = null;
            string? second = null;
            for (int i = 0; i < symbols.Count - 1; i++)
            {
                if (_bpeRanks.TryGetValue((symbols[i], symbols[i + 1]), out int rank) && rank < bestRank)
                {
                    bestRank = rank;
                    first = symbols[i];
                    second = symbols[i + 1];
                }
            }

            if (first is null)
            {
                break;
            }

            // Merge EVERY non-overlapping occurrence of that exact bigram in one left-to-right
            // pass before recomputing pairs — this is the reference GPT-2 bpe() behaviour.
            var merged = new List<string>(symbols.Count);
            int j = 0;
            while (j < symbols.Count)
            {
                if (j < symbols.Count - 1 && symbols[j] == first && symbols[j + 1] == second)
                {
                    merged.Add(first + second);
                    j += 2;
                }
                else
                {
                    merged.Add(symbols[j]);
                    j += 1;
                }
            }

            symbols = merged;
        }

        var result = new int[symbols.Count];
        int count = 0;
        foreach (string symbol in symbols)
        {
            if (_encoder.TryGetValue(symbol, out int id))
            {
                result[count++] = id;
            }
        }

        if (count != result.Length)
        {
            Array.Resize(ref result, count);
        }

        _cache[word] = result;
        return result;
    }

    // GPT-2 pre-tokenization regex (contractions, letters, numbers, symbols, whitespace runs).
    [GeneratedRegex(
        @"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+",
        RegexOptions.Compiled)]
    private static partial Regex TokenizationPattern();
}
