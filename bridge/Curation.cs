using System.Text.RegularExpressions;
using Microsoft.Data.Sqlite;

namespace Ellie.Memory;

public sealed record Proposal(
    string Key,
    string Kind,
    double Importance,
    double Confidence,
    int TtlDays,
    Evidence[] Sources
);

public sealed partial class ConversationStore
{
    // One lease across all sessions prevents two chats racing to revise the same key.
    private static void InitializeQueue(SqliteConnection db) =>
        Execute(
            db,
            """
            CREATE TABLE IF NOT EXISTS active_turns(owner TEXT PRIMARY KEY, expires INTEGER NOT NULL);
            CREATE TABLE IF NOT EXISTS queue(
                human INTEGER PRIMARY KEY REFERENCES messages(id) ON DELETE CASCADE,
                reply INTEGER REFERENCES messages(id) ON DELETE SET NULL,
                retry INTEGER DEFAULT 0, attempts INTEGER DEFAULT 0,
                lease TEXT, expires INTEGER, revision INTEGER,
                route TEXT NOT NULL DEFAULT '');
            """
        );

    public void Activity(string owner, bool active)
    {
        using var db = Open();
        using var tx = db.BeginTransaction();
        Execute(db, "DELETE FROM active_turns WHERE owner=$0 OR expires<=$1", owner, Now);
        if (active)
        {
            Execute(db, "INSERT INTO active_turns VALUES($0,$1)", owner, Now + 300000);
            // Another manager may already have a network request outstanding.
            Execute(db, "UPDATE queue SET revision=-1 WHERE lease IS NOT NULL");
        }
        tx.Commit();
    }

    public void Retry()
    {
        using var db = Open();
        Execute(db, "UPDATE queue SET attempts=0,retry=0 WHERE lease IS NULL");
    }

    public object ClearQueue()
    {
        using var db = Open();
        using var tx = db.BeginTransaction();
        var cleared = Scalar(db, "SELECT COUNT(*) FROM queue");
        Execute(db, "DELETE FROM queue");
        BumpRevision(db);
        tx.Commit();
        return new { ok = true, cleared };
    }

    public object QueueStatus()
    {
        using var db = Open();
        return new
        {
            pending = Scalar(db, "SELECT COUNT(*) FROM queue"),
            inFlight = Scalar(db, "SELECT COUNT(*) FROM queue WHERE expires>$0", Now),
            deferred = Scalar(db, "SELECT COUNT(*) FROM queue WHERE retry>$0 AND attempts<4", Now),
            paused = Scalar(db, "SELECT COUNT(*) FROM queue WHERE attempts>=4"),
            failures = Scalar(db, "SELECT COALESCE(SUM(attempts),0) FROM queue"),
        };
    }

    private static List<StoredMessage> LeasedMessages(SqliteConnection db, string token) =>
        Read(
            db,
            """
            SELECT m.* FROM queue q JOIN messages m ON m.id=q.human OR m.id=q.reply
            WHERE q.lease=$0 AND m.memory_allowed=1 AND m.status='complete' ORDER BY m.id
            """,
            Message,
            token
        );

    public object Claim(string route = "", bool shareExistingFacts = false)
    {
        Maintain();
        using var db = Open();
        using var tx = db.BeginTransaction();
        var now = Now;
        var targetRoute = route ?? "";
        if (
            Scalar(db, "SELECT COUNT(*) FROM active_turns WHERE expires>$0", now) > 0
            || Scalar(db, "SELECT COUNT(*) FROM queue WHERE expires>$0", now) > 0
        )
            return new { busy = true };
        var token = Guid.NewGuid().ToString("N");
        // Only claim queue items stamped for the current trust-boundary route.
        Execute(
            db,
            """
            UPDATE queue SET lease=$0,expires=$1,revision=(SELECT value FROM meta WHERE key='revision')
            WHERE human IN (
                SELECT human FROM queue JOIN messages m ON m.id=human
                WHERE attempts<4 AND retry<=$2 AND route=$3
                AND m.session=(SELECT s.session FROM queue q JOIN messages s ON s.id=q.human
                    WHERE q.attempts<4 AND q.retry<=$2 AND q.route=$3 ORDER BY q.human LIMIT 1)
                ORDER BY human LIMIT 8)
            """,
            token,
            now + 120000,
            now,
            targetRoute
        );
        var messages = LeasedMessages(db, token);
        if (messages.Count == 0)
        {
            var next = Scalar(
                db,
                "SELECT COALESCE(MIN(retry),0) FROM queue WHERE route=$0 AND attempts<4 AND retry>$1",
                targetRoute,
                now
            );
            return new { next };
        }
        // When using a remote curator, do not send pre-existing local-only facts unless opted in.
        var factsSql =
            targetRoute == "opencode-go" && !shareExistingFacts
                ? "SELECT * FROM facts WHERE state='active' AND route='opencode-go' ORDER BY at DESC,id DESC LIMIT 100"
                : "SELECT * FROM facts WHERE state='active' AND (route='' OR route=$0) ORDER BY at DESC,id DESC LIMIT 100";
        var facts =
            targetRoute == "opencode-go" && !shareExistingFacts
                ? Read(db, factsSql, Memory)
                : Read(db, factsSql, Memory, targetRoute);
        tx.Commit();
        return new
        {
            token,
            messages = messages.Select(m => new
            {
                m.Id,
                m.Role,
                excerpts = MemorySignal.Excerpts(m.Content, 2000),
                sentAt = TemporalMemory.Stamp(m.At),
                relativeDays = TemporalMemory.References(m.Content, m.At),
            }),
            current = facts.Select(f => new
            {
                f.Key,
                f.Kind,
                text = f.Text[..Math.Min(300, f.Text.Length)],
            }),
        };
    }

    public void Release(string token, bool failed)
    {
        using var db = Open();
        Execute(
            db,
            """
            UPDATE queue SET lease=NULL,expires=NULL,
            retry=CASE WHEN $0=1 THEN $1+min(3600000,30000*(1 << min(attempts,7))) ELSE 0 END,
            attempts=attempts+$0 WHERE lease=$2
            """,
            failed ? 1 : 0,
            Now,
            token
        );
    }

    public object Apply(string token, Proposal[] facts, Evidence[] episode, string route = "")
    {
        using var db = Open();
        using var tx = db.BeginTransaction();
        var now = Now;
        var revision = Scalar(db, "SELECT value FROM meta WHERE key='revision'");
        var messages = LeasedMessages(db, token);
        if (messages.Count == 0)
        {
            Execute(db, "UPDATE queue SET lease=NULL,expires=NULL WHERE lease=$0", token);
            tx.Commit();
            return new { stale = true, expired = false };
        }
        var expired =
            Scalar(db, "SELECT COUNT(*) FROM queue WHERE lease=$0 AND expires<=$1", token, now)
            != 0;
        var revisionChanged =
            Scalar(db, "SELECT COUNT(*) FROM queue WHERE lease=$0 AND revision!=$1", token, revision)
            != 0;
        if (expired)
        {
            // Lease expiry must count as a failed attempt with exponential backoff so a
            // consistently slow batch cannot spin in a 1-second infinite retry loop.
            Execute(
                db,
                """
                UPDATE queue SET lease=NULL,expires=NULL,
                retry=$0+min(3600000,30000*(1 << min(attempts,7))),
                attempts=attempts+1 WHERE lease=$1
                """,
                now,
                token
            );
            tx.Commit();
            return new { stale = true, expired = true };
        }
        if (revisionChanged)
        {
            Execute(db, "UPDATE queue SET lease=NULL,expires=NULL WHERE lease=$0", token);
            tx.Commit();
            return new { stale = true, expired = false };
        }

        var batchRoute = route ?? "";
        bool Matches(Evidence source, bool userOnly) =>
            source is { Quote.Length: >= 3 and <= 300 }
            && !MemorySignal.Noise(source.Quote)
            && messages.Any(m =>
                m.Id == source.MessageId
                && (!userOnly || m.Role == "user")
                && MemorySignal
                    .Excerpts(m.Content, 2000)
                    .Any(part => part.Contains(source.Quote, StringComparison.Ordinal))
                && ValidQuote(m.Content, source.Quote, checkNegation: userOnly)
            );

        int accepted = 0;
        var seen = new HashSet<string>();
        foreach (var fact in facts.Take(12))
        {
            if (
                fact is not { Sources.Length: >= 1 and <= 2 }
                || fact.Key == null
                || !Regex.IsMatch(fact.Key, @"\A[a-z0-9_-]{1,80}\z")
                || !fact.Sources.All(s => Matches(s, true))
                || !seen.Add(fact.Key)
            )
                continue;
            // Only literal claims survive. Never persist a model's paraphrase or reasoning.
            var text = string.Join(" / ", fact.Sources.Select(s => s.Quote));
            if (
                fact.Sources.Any(s =>
                    Scalar(
                        db,
                        "SELECT COUNT(*) FROM sources WHERE message=$0 AND quote=$1",
                        s.MessageId,
                        s.Quote
                    ) > 0
                )
            )
                continue;
            if (
                SaveFact(
                    db,
                    new(
                        fact.Key,
                        text,
                        fact.Kind,
                        fact.Importance,
                        fact.Confidence,
                        fact.TtlDays,
                        fact.Sources
                    ),
                    messages,
                    batchRoute
                )
            )
                accepted++;
        }
        bool moment =
            episode.Length is > 0 and <= 7
            && episode.All(s => Matches(s, false))
            && SavePersonalEpisode(
                db,
                new(messages[0].SessionId, revision, messages),
                "interaction",
                episode,
                manualNote: false
            );
        Execute(db, "DELETE FROM queue WHERE lease=$0", token);
        if (accepted > 0 || moment)
            BumpRevision(db);
        tx.Commit();
        return new
        {
            accepted,
            rejected = facts.Length - accepted,
            moment,
        };
    }
}
