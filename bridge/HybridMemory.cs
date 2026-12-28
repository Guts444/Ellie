using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;

namespace Ellie.Memory;

public interface IMemoryEmbedder
{
    string ModelId { get; }
    Task<float[]> EmbedAsync(string text, bool query, CancellationToken ct);
}

public sealed record MemoryHit(
    MemoryDocument Document,
    double Score,
    double? Similarity,
    string Match
);

public sealed record RecallSelection(
    IReadOnlyList<MemoryHit> Hits,
    IReadOnlyList<StoredMessage> Originals,
    IReadOnlyList<Fact> CurrentFacts,
    MemoryPeriod Period,
    string Mode,
    DateTimeOffset Now,
    IReadOnlyList<long>? FactSources = null
)
{
    public IReadOnlyList<long> SourceIds =>
        Originals
            .Select(m => m.Id)
            .Concat(Hits.SelectMany(h => h.Document.Sources))
            .Concat(FactSources ?? [])
            .Distinct()
            .ToArray();

    public object Evidence(StoredMessage m)
    {
        var chunk = Hits.FirstOrDefault(h =>
            h.Document.Kind == "message" && h.Document.Id == m.Id
        )?.Document.Text;
        if (chunk != null && chunk.StartsWith(m.Role + ": ", StringComparison.Ordinal))
            chunk = chunk[(m.Role.Length + 2)..];
        return TemporalMemory.Describe(
            m,
            Now,
            m.Content.Length > 1600 ? chunk ?? m.Content[..1600] : null
        );
    }

    public string Render(int budget)
    {
        var text = new StringBuilder();
        void Add(string label, object value)
        {
            var line = label + "\n" + JsonSerializer.Serialize(value) + "\n";
            if (text.Length + line.Length <= budget)
                text.Append(line);
        }
        Add(
            "Recall selection (app metadata):",
            new
            {
                Mode,
                Period.Interpretation,
                Now = Now.ToString("O"),
            }
        );
        // Current corrections are reserved ahead of historical excerpts.
        foreach (var f in CurrentFacts.Take(12))
            Add(
                "Current evidence-backed fact; overrides older excerpts:",
                new
                {
                    f.Id,
                    f.Key,
                    f.Text,
                    f.State,
                    SaidAt = TemporalMemory.Stamp(f.At),
                    ValidityUntil = f.Until > 0 ? TemporalMemory.Stamp(f.Until) : null,
                }
            );
        foreach (var h in Hits.Where(h => h.Document.Kind != "message").Take(4))
            Add(
                h.Document.Kind == "episode"
                    ? "Conversation episode; derived summary, inspect originals:"
                    : "Retrieved fact; state and date matter:",
                new
                {
                    h.Document.Id,
                    h.Document.Text,
                    h.Document.State,
                    SourceIds = h.Document.Sources,
                    SaidAt = TemporalMemory.Stamp(h.Document.At),
                    h.Match,
                }
            );
        foreach (var m in Originals)
            Add("Original conversation evidence (speaker attribution required):", Evidence(m));
        return text.ToString();
    }
}

public sealed partial class HybridMemory
{
    private static readonly HashSet<string> stopWords = new(
        "i me my we us our you your the a an and or of to in on for with is was are were be been it this that those these what which when where how why do did does can could would should have has had remember recall tell please about just eu me meu minha nós nos nosso nossa você voces vocês seu sua o a os as um uma e ou de da do dos das para por com em no na que qual quais quando onde como porque foi era sou somos é são se lembrar lembra recorda diga pode sobre isso isto aquela aquele".Split(
            ' '
        ),
        StringComparer.OrdinalIgnoreCase
    );

    public static string[] Terms(string query) =>
        Regex
            .Matches(query, @"[^\W_]+")
            .Select(m => m.Value)
            .Where(w => w.Length > 1 && !stopWords.Contains(w))
            .Distinct(StringComparer.OrdinalIgnoreCase)
            .Take(24)
            .ToArray();

    private readonly ConversationStore store;
    private readonly IMemoryEmbedder? embedder;
    private readonly SemaphoreSlim gate = new(1, 1);
    private readonly TimeProvider clock;
    public string Status { get; private set; } = "Keyword recall";

    public HybridMemory(
        ConversationStore store,
        IMemoryEmbedder? embedder = null,
        TimeProvider? clock = null
    )
    {
        this.store = store;
        this.embedder = embedder;
        this.clock = clock ?? TimeProvider.System;
    }

    private async Task<int> IndexCoreAsync(
        IReadOnlyList<MemoryDocument> docs,
        Dictionary<string, StoredVector> cached,
        long generation,
        int maximum,
        CancellationToken ct
    )
    {
        if (embedder == null)
            return 0;
        var pending = docs.Where(d =>
                !cached.TryGetValue(d.Identity, out var v) || v.Fingerprint != d.Fingerprint
            )
            .ToArray();
        var rows = new List<(MemoryDocument Document, float[] Values)>();
        foreach (var d in pending.Take(maximum))
        {
            ct.ThrowIfCancellationRequested();
            rows.Add((d, await embedder.EmbedAsync(d.Text, false, ct)));
        }
        if (rows.Count > 0)
        {
            if (!store.SaveRecallVectors(embedder.ModelId, generation, rows))
                throw new OperationCanceledException("Memory changed during indexing.", ct);
            foreach (var (d, v) in rows)
                cached[d.Identity] = new(d.Identity, d.Fingerprint, v);
        }
        return pending.Length - rows.Count;
    }

    public async Task<int> IndexPendingAsync(int maxChunks = 64, CancellationToken ct = default)
    {
        if (embedder == null)
            return 0;
        await gate.WaitAsync(ct);
        try
        {
            var generation = store.Generation;
            var documents = store.RecallDocuments();
            var cached = store.RecallVectors(embedder.ModelId).ToDictionary(v => v.Identity);
            return await IndexCoreAsync(documents, cached, generation, Math.Clamp(maxChunks, 1, 64), ct);
        }
        catch (Exception ex)
            when (ex
                    is IOException
                        or InvalidOperationException
                        or TypeInitializationException
                        or DllNotFoundException
            )
        {
            Status = "Semantic model unavailable; keyword recall is active";
            return 0;
        }
        finally
        {
            gate.Release();
        }
    }

    public async Task<RecallSelection> RetrieveAsync(
        string query,
        int limit = 12,
        long? from = null,
        long? until = null,
        CancellationToken ct = default,
        long? excludeId = null
    )
    {
        await gate.WaitAsync(ct);
        try
        {
            var now = clock.GetLocalNow();
            // A plan happening "today" may have been discussed months ago. Infer message-date
            // restrictions only when the query actually refers to a conversation/message time.
            var messageTimeQuery = Regex.IsMatch(
                query,
                @"(?i)\b(talk(?:ed)?|discuss(?:ed)?|said|told|conversation|chat|mentioned|spoke|messages?|recap|conversamos|conversa|falamos|falei|disse|mensagens|comentamos|resumo)\b"
            );
            var inferred = messageTimeQuery
                ? MemoryPeriod.Resolve(query, now)
                : new MemoryPeriod(
                    null,
                    null,
                    "No inferred message-date restriction; temporal words may describe an event rather than when it was discussed."
                );
            var period = new MemoryPeriod(
                from ?? inferred.From,
                until ?? inferred.Until,
                (from != null || until != null)
                    ? "Explicit message-date bounds."
                    : inferred.Interpretation
            );
            if (period.From != null && period.Until != null && period.From >= period.Until)
                throw new ArgumentException("The start date must precede the end date.");
            store.Maintain();
            var generation = store.Generation;
            var docs = store
                .RecallDocuments()
                .Where(d => excludeId == null || !d.Sources.Contains(excludeId.Value))
                .ToArray();
            var ranked =
                new Dictionary<
                    string,
                    (MemoryDocument Doc, double Score, double? Similarity, string Match)
                >();
            void Add(MemoryDocument d, double score, double? similarity, string match)
            {
                if (!period.Contains(d.At))
                    return;
                if (ranked.TryGetValue(d.Identity, out var old))
                    ranked[d.Identity] = (
                        d,
                        old.Score + score,
                        similarity ?? old.Similarity,
                        old.Match.Contains(match) ? old.Match : old.Match + " + " + match
                    );
                else
                    ranked[d.Identity] = (d, score, similarity, match);
            }
            var terms = Terms(query);
            // Keep E5's similarity gaps. Equal reciprocal ranks over-reward a single
            // accidental token in two otherwise unrelated messages. Reserve a bounded
            // token-boundary bonus for code/part identifiers (mixed letter+digit or
            // underscore-joined tokens, never plain numbers/years) and bound ordinary lexical support.
            var identifiers = Regex
                .Matches(query, @"[\p{L}\p{N}][\p{L}\p{N}_.-]*[\p{L}\p{N}]")
                .Select(m => m.Value)
                .Where(t =>
                    t.Length >= 3
                    && ((t.Any(char.IsLetter) && t.Any(char.IsDigit)) || t.Contains('_'))
                )
                .Distinct(StringComparer.OrdinalIgnoreCase)
                .Take(8)
                .Select(t => new Regex(
                    @"(?<![\p{L}\p{N}_-])" + Regex.Escape(t) + @"(?![\p{L}\p{N}_-])",
                    RegexOptions.IgnoreCase | RegexOptions.CultureInvariant
                ))
                .ToArray();
            double LexicalBonus(MemoryDocument doc, int rank)
            {
                var body = doc.Text + " " + doc.Key;
                if (identifiers.Any(rx => rx.IsMatch(body)))
                    return .15 / (1 + .01 * rank);
                var bodyTokens = Regex
                    .Matches(body, @"[^\W_]+")
                    .Select(m => m.Value)
                    .ToHashSet(StringComparer.OrdinalIgnoreCase);
                var coverage =
                    terms.Count(bodyTokens.Contains) / (double)Math.Max(terms.Length, 1);
                return (.003 + .015 * coverage) / (1 + .05 * rank);
            }
            var lexical = (
                terms.Length > 0 || string.IsNullOrWhiteSpace(query)
                    ? store.SearchHistory(string.Join(' ', terms), 30, period.From, period.Until)
                    : []
            )
                .Select((m, i) => (m.Id, Rank: i))
                .ToDictionary(x => x.Id, x => x.Rank);
            foreach (var d in docs.Where(d => d.Kind == "message" && lexical.ContainsKey(d.Id)))
                Add(d, LexicalBonus(d, lexical[d.Id]), null, "keyword");
            var words = terms;
            var derived = docs.Where(d => d.Kind != "message")
                .Select(d =>
                    (
                        Doc: d,
                        Score: words.Count(w =>
                            d.Text.Contains(w, StringComparison.OrdinalIgnoreCase)
                            || d.Key.Contains(w, StringComparison.OrdinalIgnoreCase)
                        )
                    )
                )
                .Where(x => x.Score > 0)
                .OrderByDescending(x => x.Score)
                .Take(30)
                .ToArray();
            for (var i = 0; i < derived.Length; i++)
                Add(derived[i].Doc, LexicalBonus(derived[i].Doc, i), null, "keyword");
            Status = "Keyword recall";
            if (embedder != null && query.Trim().Length > 0)
            {
                try
                {
                    var cached = store
                        .RecallVectors(embedder.ModelId)
                        .ToDictionary(v => v.Identity);
                    // New/current and lexical candidates are indexed first. Idle batches backfill older history.
                    var ordered = docs.OrderByDescending(d =>
                            lexical.ContainsKey(d.Id) && d.Kind == "message"
                        )
                        .ThenByDescending(d => d.Kind != "message")
                        .ThenByDescending(d => d.At)
                        .ToArray();
                    var remaining = await IndexCoreAsync(ordered, cached, generation, 64, ct);
                    var q = await embedder.EmbedAsync(query, true, ct);
                    var semantic = docs.Where(d =>
                            period.Contains(d.At)
                            && cached.TryGetValue(d.Identity, out var v)
                            && v.Fingerprint == d.Fingerprint
                        )
                        .Select(d => (Doc: d, Similarity: Cosine(q, cached[d.Identity].Values)))
                        .Where(x => x.Similarity >= .72)
                        .OrderByDescending(x => x.Similarity)
                        .Take(30)
                        .ToArray();
                    for (var i = 0; i < semantic.Length; i++)
                        Add(
                            semantic[i].Doc,
                            semantic[i].Similarity - .72,
                            semantic[i].Similarity,
                            "semantic"
                        );
                    Status =
                        "Local semantic + keyword recall"
                        + (remaining > 0 ? $" · {remaining} chunks awaiting indexing" : "");
                }
                catch (Exception ex)
                    when (ex
                            is IOException
                                or InvalidOperationException
                                or TypeInitializationException
                                or DllNotFoundException
                    )
                {
                    Status = "Semantic model unavailable; keyword recall is active";
                }
            }
            ct.ThrowIfCancellationRequested();
            if (generation != store.Generation)
                throw new OperationCanceledException("Memory changed during recall.", ct);
            // Prefer user-authored originals over assistant echoes when scores are close.
            static double RoleWeight(MemoryDocument d) =>
                d.Kind == "message" && d.Text.StartsWith("assistant: ", StringComparison.Ordinal)
                    ? 0.92
                    : 1.0;
            var hits = ranked
                .Values.OrderByDescending(x => x.Score * RoleWeight(x.Doc))
                .DistinctBy(x => (x.Doc.Kind, x.Doc.Id))
                .Take(Math.Clamp(limit, 1, 24))
                .Select(x => new MemoryHit(x.Doc, x.Score * RoleWeight(x.Doc), x.Similarity, x.Match))
                .ToArray();
            var selected = hits.SelectMany(h =>
                    h.Document.Sources.Take(8).Concat(h.Document.Sources.TakeLast(4))
                )
                .Distinct()
                .ToArray();
            var corrections = store.RecallCurrentCorrections(selected);
            var correctionSources = corrections
                .SelectMany(f => store.Sources(f.Id))
                .Select(s => s.MessageId)
                .Distinct()
                .ToArray();
            var originals = store
                .RecallOriginals(selected.Concat(correctionSources), 24)
                .Where(m => m.Id != excludeId && period.Contains(m.At))
                .ToArray();
            var current = store.Facts().ToDictionary(f => f.Id);
            var baseline = current
                .Values.Where(f => f.Kind is "profile" or "preference")
                .OrderByDescending(f => f.Importance)
                .ThenByDescending(f => f.Id)
                .Take(6);
            var facts = corrections
                .Concat(
                    hits.Where(h => h.Document.Kind == "fact" && current.ContainsKey(h.Document.Id))
                        .Select(h => current[h.Document.Id])
                )
                .Concat(baseline)
                .DistinctBy(f => f.Id)
                .ToArray();
            return new(
                hits,
                originals,
                facts,
                period,
                Status,
                now,
                facts
                    .SelectMany(f => store.Sources(f.Id))
                    .Select(s => s.MessageId)
                    .Distinct()
                    .ToArray()
            );
        }
        finally
        {
            gate.Release();
        }
    }

    public static double Cosine(float[] a, float[] b)
    {
        if (a.Length != b.Length || a.Length == 0)
            return -1;
        double dot = 0,
            aa = 0,
            bb = 0;
        for (var i = 0; i < a.Length; i++)
        {
            dot += a[i] * b[i];
            aa += a[i] * a[i];
            bb += b[i] * b[i];
        }
        return aa > 0 && bb > 0 ? dot / Math.Sqrt(aa * bb) : -1;
    }
}
