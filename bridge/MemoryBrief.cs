using System.Globalization;
using System.Text;
using System.Text.RegularExpressions;

namespace Ellie.Memory;

/// <summary>
/// Always-on continuity layer. Relevance recall searches with the user's words, so a bare
/// greeting used to receive only old copies of the same greeting. The brief is selected without
/// the user's words: a kind-balanced slice of current personal facts plus the newest shared
/// moments from other conversations. It is derived, read-only and source-linked like recall.
/// </summary>
public sealed record MemoryBrief(
    string Text,
    IReadOnlyList<long> FactIds,
    IReadOnlyList<long> SourceIds
)
{
    public static readonly MemoryBrief Empty = new("", [], []);
    public const string Marker = "Core memory brief";
    public const int MaxCharacters = 6000;

    private const int MaxEpisodes = 8,
        EpisodesPerDay = 3,
        FactChars = 280,
        EpisodeChars = 320;

    // Round-robin across fact kinds so no single kind crowds out the brief.
    private static readonly string[] kinds = ["relationship", "profile", "preference", "event"];

    public static MemoryBrief Build(
        ConversationStore store,
        DateTimeOffset now,
        IReadOnlySet<long> currentSession,
        int budget = MaxCharacters,
        bool userOnlyEpisodes = false
    )
    {
        budget = Math.Min(budget, MaxCharacters);
        if (budget < 600)
            return Empty;
        var header =
            $"{Marker} (always included; curated from earlier conversations; evidence-backed but incomplete and possibly out of date. The current conversation and newer explicit corrections take precedence. Use it for natural continuity; never recite it, and never turn a greeting into a status report):\n";
        var whoTitle = "About the user and your relationship:\n";
        var latelyTitle =
            "Recent shared moments from other conversations (newest first; historical, not current plans or ongoing activity):\n";
        var room = budget - header.Length - whoTitle.Length - latelyTitle.Length;
        var factRoom = room * 3 / 5;

        var queues = store
            .Facts()
            .Where(f => kinds.Contains(f.Kind))
            .GroupBy(f => f.Kind)
            .ToDictionary(
                g => g.Key,
                g => new Queue<Fact>(
                    g.OrderByDescending(f => f.Importance)
                        .ThenByDescending(f => f.At)
                        .ThenByDescending(f => f.Id)
                )
            );
        var facts = new List<Fact>();
        var who = new StringBuilder();
        // Round-robin across kinds so one prolific kind cannot fill the brief; a line that does
        // not fit is skipped so a shorter one later can still use the room.
        while (queues.Values.Any(q => q.Count > 0))
            foreach (var kind in kinds)
            {
                if (!queues.TryGetValue(kind, out var q) || q.Count == 0)
                    continue;
                var f = q.Dequeue();
                var line =
                    $"- [{f.Kind}] {Clip(f.Text, FactChars)} (said {Day(f.At, now)}{(f.Until > 0 ? ", valid until " + Day(f.Until, now) : "")})\n";
                if (who.Length + line.Length <= factRoom)
                {
                    who.Append(line);
                    facts.Add(f);
                }
            }

        var lately = new StringBuilder();
        var episodeSources = new List<long>();
        var perDay = new Dictionary<string, int>();
        var used = 0;
        var latelyRoom = room - who.Length;
        foreach (
            var e in store
                .RecallDocuments()
                .Where(d =>
                    d.Kind == "episode" && d.Part == 0 && !d.Sources.Any(currentSession.Contains)
                )
                .OrderByDescending(d => d.At)
                .ThenByDescending(d => d.Id)
        )
        {
            if (used >= MaxEpisodes)
                break;
            var day = Day(e.At, now);
            if (perDay.GetValueOrDefault(day) >= EpisodesPerDay)
                continue;
            // Build episode text from stored source IDs and original message roles rather than
            // splitting a flattened summary by line prefixes.
            var excerpts = store.EpisodeExcerpts(e.Id).Take(7).ToArray();
            if (excerpts.Length == 0)
                continue;
            if (userOnlyEpisodes)
            {
                // Keep assistant-authored text out of opening system-prompt briefs.
                excerpts = excerpts
                    .Where(x => x.Role.Equals("user", StringComparison.Ordinal))
                    .ToArray();
                if (excerpts.Length == 0)
                    continue;
            }
            var raw = string.Join(
                " ",
                excerpts.Select(x => $"{x.Role}: {Regex.Replace(x.Quote.Trim(), @"\s+", " ")}")
            );
            var text = Clip(raw, EpisodeChars);
            var line = $"- {day} ({Ago(e.At, now)}): {text}\n";
            if (lately.Length + line.Length > latelyRoom)
                continue;
            lately.Append(line);
            episodeSources.AddRange(excerpts.Select(x => x.MessageId));
            perDay[day] = perDay.GetValueOrDefault(day) + 1;
            used++;
        }
        if (facts.Count == 0 && used == 0)
            return Empty;
        var result = new StringBuilder(header);
        if (facts.Count > 0)
            result.Append(whoTitle).Append(who);
        if (used > 0)
            result.Append(latelyTitle).Append(lately);
        var sources = facts
            .SelectMany(f => store.Sources(f.Id))
            .Select(s => s.MessageId)
            .Concat(episodeSources)
            .Distinct()
            .ToArray();
        return new(result.ToString(), facts.Select(f => f.Id).ToArray(), sources);
    }

    // Greetings and bare acknowledgements carry no topic to search for.
    // Searching with them only returns earlier copies of the same greeting.
    private static readonly HashSet<string> smallTalkWords = new(
        (
            "hello hi hiya howdy hey sup wassup whats up hows yo gm gn good morning afternoon evening night "
            + "okay ok thanks thx thank bye goodbye lol lmao xd "
            + "oi ola olá olar opa salve eae eai bom boa dia tarde noite tudo bem beleza blz td tá ta está esta vai "
            + "obrigado obrigada valeu vlw tchau"
        ).Split(' ', StringSplitOptions.RemoveEmptyEntries),
        StringComparer.OrdinalIgnoreCase
    );
    private static readonly Regex smallTalkPattern = new(
        @"^(h+e+y+a*|h+i+|hel+o+|y+o+|o+i+e?|(h*a+h+)+a*h?|(he+)+|k{2,}|ha+|(rs)+|(xo)+)$",
        RegexOptions.IgnoreCase | RegexOptions.CultureInvariant
    );

    public static bool IsSmallTalk(string input)
    {
        if (string.IsNullOrWhiteSpace(input) || input.Length > 80)
            return false;
        if (Regex.IsMatch(input, @"\d"))
            return false;
        return HybridMemory
            .Terms(input)
            .All(w => smallTalkWords.Contains(w) || smallTalkPattern.IsMatch(w));
    }

    private static string Clip(string text, int max)
    {
        text = Regex.Replace(text.Trim(), @"\s+", " ");
        return text.Length <= max ? text : text[..(max - 1)].TrimEnd() + "…";
    }

    private static DateTimeOffset Local(long at, DateTimeOffset now) =>
        DateTimeOffset.FromUnixTimeMilliseconds(at).ToOffset(now.Offset);

    private static string Day(long at, DateTimeOffset now) =>
        Local(at, now).ToString("yyyy-MM-dd", CultureInfo.InvariantCulture);

    private static string Ago(long at, DateTimeOffset now)
    {
        var days = (now.Date - Local(at, now).Date).Days;
        return days switch
        {
            <= 0 => "today",
            1 => "yesterday",
            _ => $"{days} days ago",
        };
    }
}
