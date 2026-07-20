using System.Buffers.Binary;
using System.Text.Json;

namespace WhisperSharp.Serialization;

/// <summary>
/// A reader for the <c>safetensors</c> format (the format Hugging Face publishes Whisper weights
/// in). Layout: 8-byte little-endian header length, a JSON header mapping tensor name → {dtype,
/// shape, data_offsets}, then the raw tensor bytes. Tensors are read on demand so large checkpoints
/// never need to be fully resident.
/// </summary>
public sealed class SafeTensorFile : IDisposable
{
    /// <summary>Metadata for one stored tensor; offsets are relative to the data segment start.</summary>
    public sealed record TensorInfo(string Dtype, int[] Shape, long Begin, long End)
    {
        public long ByteLength => End - Begin;

        public long ElementCount
        {
            get
            {
                long count = 1;
                foreach (int d in Shape)
                {
                    count *= d;
                }

                return count;
            }
        }
    }

    private readonly FileStream _stream;
    private readonly long _dataStart;
    private readonly Dictionary<string, TensorInfo> _tensors;
    private readonly object _readLock = new();

    private SafeTensorFile(FileStream stream, long dataStart, Dictionary<string, TensorInfo> tensors)
    {
        _stream = stream;
        _dataStart = dataStart;
        _tensors = tensors;
    }

    public IReadOnlyDictionary<string, TensorInfo> Tensors => _tensors;

    public bool Contains(string name) => _tensors.ContainsKey(name);

    /// <summary>Opens a safetensors file and parses its header (no tensor data is read yet).</summary>
    public static SafeTensorFile Open(string path)
    {
        var stream = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read);
        try
        {
            Span<byte> lenBytes = stackalloc byte[8];
            ReadExactly(stream, lenBytes);
            ulong headerLen = BinaryPrimitives.ReadUInt64LittleEndian(lenBytes);
            if (headerLen > int.MaxValue)
            {
                throw new InvalidDataException("safetensors header is implausibly large.");
            }

            var headerBytes = new byte[(int)headerLen];
            ReadExactly(stream, headerBytes);

            var tensors = ParseHeader(headerBytes);
            long dataStart = 8 + (long)headerLen;
            return new SafeTensorFile(stream, dataStart, tensors);
        }
        catch
        {
            stream.Dispose();
            throw;
        }
    }

    public int[] Shape(string name) => GetInfo(name).Shape;

    public string Dtype(string name) => GetInfo(name).Dtype;

    /// <summary>Reads a tensor's raw bytes and converts them to a flat float32 array.</summary>
    public float[] ReadFloat(string name)
    {
        TensorInfo info = GetInfo(name);
        long byteLen = info.ByteLength;
        var raw = new byte[byteLen];

        lock (_readLock)
        {
            _stream.Seek(_dataStart + info.Begin, SeekOrigin.Begin);
            ReadExactly(_stream, raw);
        }

        return Convert(raw, info.Dtype);
    }

    private TensorInfo GetInfo(string name) =>
        _tensors.TryGetValue(name, out TensorInfo? info)
            ? info
            : throw new KeyNotFoundException($"Tensor '{name}' not found in safetensors file.");

    private static float[] Convert(byte[] raw, string dtype)
    {
        switch (dtype)
        {
            case "F32":
            {
                int n = raw.Length / 4;
                var result = new float[n];
                for (int i = 0; i < n; i++)
                {
                    result[i] = BinaryPrimitives.ReadSingleLittleEndian(raw.AsSpan(i * 4, 4));
                }

                return result;
            }

            case "F16":
            {
                int n = raw.Length / 2;
                var result = new float[n];
                for (int i = 0; i < n; i++)
                {
                    ushort bits = BinaryPrimitives.ReadUInt16LittleEndian(raw.AsSpan(i * 2, 2));
                    result[i] = (float)BitConverter.UInt16BitsToHalf(bits);
                }

                return result;
            }

            case "BF16":
            {
                int n = raw.Length / 2;
                var result = new float[n];
                for (int i = 0; i < n; i++)
                {
                    ushort bits = BinaryPrimitives.ReadUInt16LittleEndian(raw.AsSpan(i * 2, 2));
                    result[i] = BitConverter.UInt32BitsToSingle((uint)bits << 16);
                }

                return result;
            }

            case "F64":
            {
                int n = raw.Length / 8;
                var result = new float[n];
                for (int i = 0; i < n; i++)
                {
                    result[i] = (float)BinaryPrimitives.ReadDoubleLittleEndian(raw.AsSpan(i * 8, 8));
                }

                return result;
            }

            default:
                throw new NotSupportedException($"safetensors dtype '{dtype}' is not supported.");
        }
    }

    private static Dictionary<string, TensorInfo> ParseHeader(byte[] headerBytes)
    {
        var tensors = new Dictionary<string, TensorInfo>();
        using JsonDocument doc = JsonDocument.Parse(headerBytes);
        foreach (JsonProperty prop in doc.RootElement.EnumerateObject())
        {
            if (prop.Name == "__metadata__")
            {
                continue;
            }

            JsonElement value = prop.Value;
            string dtype = value.GetProperty("dtype").GetString()
                ?? throw new InvalidDataException($"Tensor '{prop.Name}' has no dtype.");

            JsonElement shapeEl = value.GetProperty("shape");
            var shape = new int[shapeEl.GetArrayLength()];
            int si = 0;
            foreach (JsonElement dim in shapeEl.EnumerateArray())
            {
                shape[si++] = dim.GetInt32();
            }

            JsonElement offsets = value.GetProperty("data_offsets");
            long begin = offsets[0].GetInt64();
            long end = offsets[1].GetInt64();
            tensors[prop.Name] = new TensorInfo(dtype, shape, begin, end);
        }

        return tensors;
    }

    private static void ReadExactly(Stream stream, Span<byte> buffer)
    {
        int read = 0;
        while (read < buffer.Length)
        {
            int n = stream.Read(buffer[read..]);
            if (n == 0)
            {
                throw new EndOfStreamException("Unexpected end of safetensors file.");
            }

            read += n;
        }
    }

    public void Dispose() => _stream.Dispose();
}
