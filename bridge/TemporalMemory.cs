using System.Globalization;
using System.Text.RegularExpressions;

namespace Ellie.Memory;

public sealed record MemoryPeriod(long? From, long? Until, string Interpretation)
{
    public bool Contains(long at) => (From == null || at >= From) && (Until == null || at < Until);

    public static MemoryPeriod Resolve(string query, DateTimeOffset now)
    {
        var q = query.ToLowerInvariant();
        var day = new DateTimeOffset(now.Date, now.Offset);
        MemoryPeriod Days(DateTimeOffset first, DateTimeOffset last, string interpretation) =>
            new(first.ToUnixTimeMilliseconds(), last.ToUnixTimeMilliseconds(), interpretation);
        var dates = Regex
            .Matches(q, @"\b\d{4}-\d{2}-\d{2}\b")
            .Select(m =>
                DateTime.TryParseExact(
                    m.Value,
                    "yyyy-MM-dd",
                    CultureInfo.InvariantCulture,
                    DateTimeStyles.None,
                    out var d
                )
                    ? (DateTime?)d
                    : null
            )
            .Where(d => d.HasValue)
            .Select(d => new DateTimeOffset(d!.Value, now.Offset))
            .Take(2)
            .ToArray();
        if (dates.Length == 2)
            return Days(
                dates[0],
                dates[1].AddDays(1),
                "Explicit inclusive calendar date range; filters message dates, not inferred event dates."
            );
        if (
            dates.Length == 1
            && Regex.IsMatch(q, @"\b(on|em|no dia|from|since|desde|after|antes|before)\b")
        )
        {
            if (Regex.IsMatch(q, @"\b(since|from|desde|after)\b"))
                return new(
                    dates[0].ToUnixTimeMilliseconds(),
                    now.ToUnixTimeMilliseconds() + 1,
                    "Since the specified message date."
                );
            if (Regex.IsMatch(q, @"\b(before|antes)\b"))
                return new(
                    null,
                    dates[0].ToUnixTimeMilliseconds(),
                    "Before the specified message date."
                );
            return Days(dates[0], dates[0].AddDays(1), "On the specified message date.");
        }
        if (Regex.IsMatch(q, @"\b(last 24 hours|[uú]ltimas 24 horas)\b"))
            return Days(now.AddHours(-24), now.AddMilliseconds(1), "Rolling last 24 hours.");
        if (Regex.IsMatch(q, @"\b(since yesterday|desde ontem)\b"))
            return Days(
                day.AddDays(-1),
                now.AddMilliseconds(1),
                "Since yesterday's local midnight."
            );
        if (Regex.IsMatch(q, @"\b(yesterday|ontem)\b"))
            return Days(day.AddDays(-1), day, "Previous local calendar day.");
        if (Regex.IsMatch(q, @"\b(today|hoje)\b"))
            return Days(day, day.AddDays(1), "Current local calendar day.");
        if (
            Regex.IsMatch(
                q,
                @"\b(since last week|desde a semana passada|last seven days|[uú]ltimos 7 dias)\b"
            )
        )
            return Days(now.AddDays(-7), now.AddMilliseconds(1), "Rolling seven days.");
        if (Regex.IsMatch(q, @"\b(last week|semana passada)\b"))
        {
            var monday = day.AddDays(-(((int)day.DayOfWeek + 6) % 7));
            return Days(
                monday.AddDays(-7),
                monday,
                "Previous Monday-to-Monday local calendar week."
            );
        }
        if (Regex.IsMatch(q, @"\b(last month|m[eê]s passado)\b"))
        {
            var first = day.AddDays(1 - day.Day);
            return Days(first.AddMonths(-1), first, "Previous local calendar month.");
        }
        return new(
            null,
            null,
            "No message-date restriction. Event time and message time may differ."
        );
    }
}

public static class TemporalMemory
{
    public static string Stamp(long at) =>
        DateTimeOffset
            .FromUnixTimeMilliseconds(at)
            .ToLocalTime()
            .ToString("yyyy-MM-dd HH:mm:ss zzz", CultureInfo.InvariantCulture);

    public static object Describe(StoredMessage m, DateTimeOffset now, string? excerpt = null) =>
        new
        {
            m.Id,
            m.SessionId,
            m.Role,
            Content = excerpt ?? m.Content,
            Excerpted = excerpt != null && excerpt != m.Content,
            OriginalCharacters = m.Content.Length,
            SentAt = Stamp(m.At),
            ElapsedSeconds = (now.ToUnixTimeMilliseconds() - m.At) / 1000,
            ElapsedDays = (now.ToUnixTimeMilliseconds() - m.At) / 86400000.0,
            RelativeDateReferences = References(excerpt ?? m.Content, m.At),
            m.Status,
        };

    public static IReadOnlyDictionary<string, string> References(string text, long at)
    {
        var sent = DateTimeOffset.FromUnixTimeMilliseconds(at).ToLocalTime();
        var result = new Dictionary<string, string>();
        foreach (
            var (word, days) in new[]
            {
                ("yesterday", -1),
                ("ontem", -1),
                ("today", 0),
                ("hoje", 0),
                ("tomorrow", 1),
                ("amanhã", 1),
            }
        )
            if (Regex.IsMatch(text, $@"(?i)\b{word}\b"))
                result[word] = sent.AddDays(days)
                    .ToString("yyyy-MM-dd", CultureInfo.InvariantCulture);
        foreach (
            Match match in Regex.Matches(
                text,
                @"(?i)\b(?:(\d{1,4}) days ago|h[aá] (\d{1,4}) dias)\b"
            )
        )
        {
            var days = int.Parse(
                match.Groups[1].Success ? match.Groups[1].Value : match.Groups[2].Value,
                CultureInfo.InvariantCulture
            );
            result[match.Value] = sent.AddDays(-days)
                .ToString("yyyy-MM-dd", CultureInfo.InvariantCulture);
        }
        return result;
    }

    public const string Instructions =
        "Time grounding: current time is supplied by the app. Source timestamps are when something was SAID, not necessarily when it happened. Resolve yesterday/tomorrow relative to that source message's local date. ElapsedSeconds/ElapsedDays are computed by the app; do not guess elapsed time. Event dates mentioned in text override neither source dates nor current corrections. A remembered plan or suggestion is not a completed action. Interaction episodes describe what user/assistant said or did in conversation, not evidence of enduring traits, feelings, or real-world actions. If the event date or evidence is uncertain, say so.";
}

public sealed record UserInteraction(long Id, long At);

public sealed partial class ConversationStore
{
    public UserInteraction? PreviousUserInteraction(long beforeId, long atOrBefore)
    {
        using var db = Open();
        return Read(
                db,
                """
                SELECT m.id,m.at FROM messages m
                WHERE m.role='user' AND m.status='complete' AND m.memory_allowed=1
                    AND m.id<$0 AND m.at<=$1
                ORDER BY m.at DESC,m.id DESC LIMIT 1
                """,
                r => new UserInteraction(r.GetInt64(0), r.GetInt64(1)),
                beforeId,
                atOrBefore
            )
            .SingleOrDefault();
    }
}
