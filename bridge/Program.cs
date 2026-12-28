using System.Text;
using System.Text.Json;
using Ellie.Memory;

Console.InputEncoding = Console.OutputEncoding = new UTF8Encoding(false);
if (args.Length != 1 || !Path.IsPathFullyQualified(args[0]))
    return 2;
var store = new ConversationStore(Path.Combine(args[0], "ellie.sqlite3"));
var recall = new HybridMemory(store, LocalMemoryEmbedder.Default);
var options = new JsonSerializerOptions(JsonSerializerDefaults.Web);

async Task<object> Search(Request request, bool manual)
{
    store.Maintain();
    long generation = store.Generation,
        revision = store.Revision;
    var now = DateTimeOffset.Now;
    var previous = manual
        ? null
        : store.PreviousUserInteraction(long.MaxValue, now.ToUnixTimeMilliseconds());
    var brief =
        !manual && request.Brief
            ? MemoryBrief.Build(
                store,
                now,
                store.SessionSources(request.Session),
                3600,
                userOnlyEpisodes: request.Opening
            )
            : MemoryBrief.Empty;
    var text = new StringBuilder();
    var sources = brief.SourceIds.ToHashSet();
    if (previous != null)
    {
        if (request.Opening)
        {
            // Keep opening system-prompt text cache-stable (no per-second elapsed counter).
            text.AppendLine($"Last eligible user contact: {TemporalMemory.Stamp(previous.At)}.");
        }
        else
        {
            text.AppendLine(
                $"Last eligible user contact: {TemporalMemory.Stamp(previous.At)}. "
                    + $"Elapsed seconds: {(now.ToUnixTimeMilliseconds() - previous.At) / 1000}. Topic unknown."
            );
        }
        sources.Add(previous.Id);
    }
    if (brief.Text.Length > 0)
        text.AppendLine(brief.Text);
    var mode = "";
    var recalledCount = brief.FactIds.Count + (brief.SourceIds.Count > 0 ? 1 : 0);
    if (manual || (!request.Opening && !MemoryBrief.IsSmallTalk(request.Query)))
    {
        using var deadline = new CancellationTokenSource(TimeSpan.FromSeconds(5));
        RecallSelection selected;
        try
        {
            selected = await recall.RetrieveAsync(
                request.Query,
                manual ? 12 : 6,
                ct: deadline.Token
            );
        }
        catch (OperationCanceledException) when (deadline.IsCancellationRequested)
        {
            selected = await new HybridMemory(store).RetrieveAsync(
                request.Query,
                manual ? 12 : 6
            );
        }
        mode = selected.Mode;
        selected = selected with
        {
            CurrentFacts = selected
                .CurrentFacts.Where(f => !brief.FactIds.Contains(f.Id))
                .ToArray(),
            Hits = selected
                .Hits.Where(h =>
                    h.Document.Kind != "fact" || !brief.FactIds.Contains(h.Document.Id)
                )
                .ToArray(),
        };
        if (selected.Hits.Count > 0 || selected.CurrentFacts.Count > 0)
        {
            text.Append(selected.Render(manual ? 10000 : 5500));
            sources.UnionWith(selected.SourceIds);
            recalledCount += selected.Hits.Count + selected.CurrentFacts.Count;
        }
    }
    if (revision != store.Revision || generation != store.Generation)
        throw new OperationCanceledException("Changed during recall");
    return new
    {
        text = text.ToString(),
        sources,
        generation,
        revision,
        mode,
        brief = brief.Text.Length > 0,
        recalled = recalledCount,
    };
}

async Task<object> Handle(Request r)
{
    switch (r.Op)
    {
        case "meta":
            return new { generation = store.Generation, revision = store.Revision };
        case "capture":
            return store.Capture(
                r.Session,
                r.User,
                r.Assistant,
                r.Notes ?? [],
                r.Sources ?? [],
                r.Generation,
                r.Curate,
                r.Route
            );
        case "activity":
            store.Activity(r.Token, r.Active);
            break;
        case "retry":
            store.Retry();
            break;
        case "clear-queue":
            return store.ClearQueue();
        case "claim":
            return store.Claim(r.Route, r.ShareExistingFacts);
        case "status":
            return store.QueueStatus();
        case "release":
            store.Release(r.Token, r.Failed);
            break;
        case "apply":
            return store.Apply(
                r.Token,
                r.Facts ?? throw new ArgumentException(),
                r.Episode ?? throw new ArgumentException(),
                r.Route
            );
        case "prefetch":
            return await Search(r, false);
        case "search":
            return await Search(r, true);
        case "index":
            return new { pending = await recall.IndexPendingAsync(r.Max > 0 ? r.Max : 64) };
        case "history":
            return store.SearchHistory(r.Query, 30);
        case "forget-turn":
            store.ForgetUncuratedTurn(r.Id);
            break;
        case "facts":
            store.Maintain();
            return store
                .Facts(true)
                .Select(f => new { fact = f, evidence = store.Sources(f.Id) })
                .ToArray();
        case "forget":
            if (!store.Facts(true).Any(f => f.Id == r.Id))
                throw new ArgumentException();
            store.ForgetFact(r.Id);
            break;
        case "restore":
            store.RestoreRevision(r.Id);
            break;
        case "forget-all":
            store.ForgetAll();
            break;
        default:
            throw new ArgumentException();
    }
    return new { ok = true };
}

while (Console.ReadLine() is { } line)
{
    try
    {
        var request = JsonSerializer.Deserialize<Request>(line, options)
            ?? throw new ArgumentException();
        Console.WriteLine(JsonSerializer.Serialize(await Handle(request), options));
    }
    catch (Exception ex)
    {
        // Never print a message, database path or malformed payload on error.
        Console.WriteLine(JsonSerializer.Serialize(new { error = ex.GetType().Name }));
    }
}
return 0;

record Request(
    string Op,
    string Session = "",
    string User = "",
    string Assistant = "",
    string Query = "",
    bool Brief = false,
    bool Opening = false,
    Note[]? Notes = null,
    long[]? Sources = null,
    long? Generation = null,
    long Id = 0,
    bool Curate = false,
    string Route = "",
    bool ShareExistingFacts = false,
    int Max = 0,
    string Token = "",
    bool Active = false,
    bool Failed = false,
    Proposal[]? Facts = null,
    Evidence[]? Episode = null
);
