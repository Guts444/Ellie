using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using Tokenizers.HuggingFace.Tokenizer;

namespace Ellie.Memory;

/// <summary>CPU-only multilingual E5. No network, downloads, Python or service process.</summary>
public sealed class LocalMemoryEmbedder : IMemoryEmbedder, IDisposable
{
    public const string Revision = "614241f622f53c4eeff9890bdc4f31cfecc418b3";
    public string ModelId => "intfloat/multilingual-e5-small/" + Revision + "/q8-mean-l2-v1";
    public static string DefaultDirectory =>
        Environment.GetEnvironmentVariable("ELLIE_EMBEDDING_DIRECTORY")
        ?? Path.Combine(AppContext.BaseDirectory, "Models", "multilingual-e5-small");
    private static readonly Lazy<LocalMemoryEmbedder> shared = new(() => new(DefaultDirectory));

    private sealed class Deferred : IMemoryEmbedder
    {
        public string ModelId => "intfloat/multilingual-e5-small/" + Revision + "/q8-mean-l2-v1";

        public async Task<float[]> EmbedAsync(string text, bool query, CancellationToken ct)
        {
            try
            {
                ct.ThrowIfCancellationRequested();
                // Run lazy hash verification and ONNX session construction off the calling
                // thread so the recall CancellationToken can cancel cold starts.
                var instance = await Task.Run(() => shared.Value, ct).WaitAsync(ct);
                return await instance.EmbedAsync(text, query, ct);
            }
            catch (Exception ex) when (ex is not OperationCanceledException)
            {
                throw new InvalidOperationException("The local memory model could not run.", ex);
            }
        }
    }

    public static IMemoryEmbedder? Default =>
        File.Exists(Path.Combine(DefaultDirectory, "model.onnx")) ? new Deferred() : null;
    private readonly InferenceSession session;
    private readonly Tokenizer tokenizer;
    private readonly SemaphoreSlim gate = new(1, 1);

    public LocalMemoryEmbedder(string directory)
    {
        void Verify(string name, string hash)
        {
            using var file = File.OpenRead(Path.Combine(directory, name));
            if (
                !Convert
                    .ToHexString(System.Security.Cryptography.SHA256.HashData(file))
                    .Equals(hash, StringComparison.OrdinalIgnoreCase)
            )
                throw new InvalidOperationException(
                    "The local memory model file does not match its pinned checksum."
                );
        }
        Verify("model.onnx", "dd476dd0c2514e9b9be83aeb3853fac0763e0bdf4a71645407587d77c48a2d88");
        Verify(
            "tokenizer.json",
            "0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39"
        );
        using var options = new SessionOptions
        {
            IntraOpNumThreads = 2,
            InterOpNumThreads = 1,
            ExecutionMode = ExecutionMode.ORT_SEQUENTIAL,
            GraphOptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL,
        };
        session = new(Path.Combine(directory, "model.onnx"), options);
        tokenizer = Tokenizer.FromFile(Path.Combine(directory, "tokenizer.json"));
    }

    public async Task<float[]> EmbedAsync(string text, bool query, CancellationToken ct)
    {
        await gate.WaitAsync(ct);
        try
        {
            return await Task.Run(
                () =>
                {
                    ct.ThrowIfCancellationRequested();
                    var encoded = tokenizer
                        .Encode((query ? "query: " : "passage: ") + text, true)
                        .First();
                    var all = encoded.Ids.Select(v => (long)v).ToArray();
                    var values = new float[384];
                    var windows = 0;
                    // Cover every token even when a non-Latin chunk exceeds the encoder's 512-token window.
                    for (var start = 1; start < all.Length - 1; start += 448)
                    {
                        ct.ThrowIfCancellationRequested();
                        var ids = new[] { 0L }
                            .Concat(all.Skip(start).Take(Math.Min(510, all.Length - 1 - start)))
                            .Append(2L)
                            .ToArray();
                        var dimensions = new[] { 1, ids.Length };
                        var inputs = new List<NamedOnnxValue>
                        {
                            NamedOnnxValue.CreateFromTensor(
                                "input_ids",
                                new DenseTensor<long>(ids, dimensions)
                            ),
                            NamedOnnxValue.CreateFromTensor(
                                "attention_mask",
                                new DenseTensor<long>(
                                    Enumerable.Repeat(1L, ids.Length).ToArray(),
                                    dimensions
                                )
                            ),
                        };
                        if (session.InputMetadata.ContainsKey("token_type_ids"))
                            inputs.Add(
                                NamedOnnxValue.CreateFromTensor(
                                    "token_type_ids",
                                    new DenseTensor<long>(new long[ids.Length], dimensions)
                                )
                            );
                        using var output = session.Run(inputs);
                        var tensor = output.First().AsTensor<float>();
                        if (tensor.Rank != 3 || tensor.Dimensions[2] != 384)
                            throw new InvalidOperationException(
                                "The local memory model returned an unexpected tensor shape."
                            );
                        for (var i = 0; i < ids.Length; i++)
                        for (var j = 0; j < 384; j++)
                            values[j] += tensor[0, i, j] / ids.Length;
                        windows++;
                        if (start + 510 >= all.Length - 1)
                            break;
                    }
                    if (windows == 0)
                        throw new InvalidOperationException(
                            "No tokens were produced for this memory."
                        );
                    var norm = Math.Sqrt(values.Sum(v => (double)v * v));
                    if (!double.IsFinite(norm) || norm <= 0)
                        throw new InvalidOperationException(
                            "The local memory model returned an invalid vector."
                        );
                    for (var j = 0; j < values.Length; j++)
                        values[j] /= (float)norm;
                    ct.ThrowIfCancellationRequested();
                    return values;
                },
                ct
            );
        }
        finally
        {
            gate.Release();
        }
    }

    public void Dispose()
    {
        tokenizer.Dispose();
        session.Dispose();
        gate.Dispose();
    }
}
