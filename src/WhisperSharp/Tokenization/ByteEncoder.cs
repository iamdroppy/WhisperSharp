namespace WhisperSharp.Tokenization;

/// <summary>
/// The GPT-2 reversible byte ↔ unicode mapping. Byte-level BPE works over printable unicode
/// "characters", so every one of the 256 byte values is mapped to a distinct, printable code
/// point (and back). This is identical to GPT-2 / tiktoken's <c>bytes_to_unicode</c>.
/// </summary>
public static class ByteEncoder
{
    private static readonly char[] ByteToChar = BuildByteToChar();
    private static readonly Dictionary<char, byte> CharToByte = BuildCharToByte();

    /// <summary>The printable code point a raw byte maps to.</summary>
    public static char Encode(byte b) => ByteToChar[b];

    /// <summary>Tries to recover the raw byte for an encoded code point.</summary>
    public static bool TryDecode(char c, out byte b) => CharToByte.TryGetValue(c, out b);

    private static char[] BuildByteToChar()
    {
        var bs = new List<int>();
        for (int b = '!'; b <= '~'; b++)
        {
            bs.Add(b);
        }

        for (int b = '¡'; b <= '¬'; b++)
        {
            bs.Add(b);
        }

        for (int b = '®'; b <= 'ÿ'; b++)
        {
            bs.Add(b);
        }

        var inSet = new bool[256];
        foreach (int b in bs)
        {
            inSet[b] = true;
        }

        var cs = new List<int>(bs);
        int n = 0;
        for (int b = 0; b < 256; b++)
        {
            if (!inSet[b])
            {
                bs.Add(b);
                cs.Add(256 + n);
                n++;
            }
        }

        var map = new char[256];
        for (int i = 0; i < bs.Count; i++)
        {
            map[bs[i]] = (char)cs[i];
        }

        return map;
    }

    private static Dictionary<char, byte> BuildCharToByte()
    {
        var map = new Dictionary<char, byte>(256);
        for (int b = 0; b < 256; b++)
        {
            map[ByteToChar[b]] = (byte)b;
        }

        return map;
    }
}
