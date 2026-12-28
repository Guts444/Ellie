using System.Globalization;
using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;
using Microsoft.Data.Sqlite;

namespace Ellie.Memory;

/// <summary>Single-user authoritative history. No TTL deletion, fact cap, project, or group store.</summary>
public sealed partial class ConversationStore
{
    public string DatabasePath { get; }
    private readonly string connectionString;
    private static long Now => DateTimeOffset.UtcNow.ToUnixTimeMilliseconds();

    public ConversationStore(string path)
    {
        DatabasePath = Path.GetFullPath(path);
        Directory.CreateDirectory(Path.GetDirectoryName(DatabasePath)!);
        connectionString = new SqliteConnectionStringBuilder
        {
            DataSource = DatabasePath,
            Pooling = false,
        }.ToString();
        using var db = Open();
        Execute(
            db,
            """
            PRAGMA journal_mode=WAL;
            CREATE TABLE IF NOT EXISTS sessions(id TEXT PRIMARY KEY,title TEXT NOT NULL,updated INTEGER NOT NULL);
            CREATE TABLE IF NOT EXISTS messages(id INTEGER PRIMARY KEY AUTOINCREMENT,session TEXT NOT NULL REFERENCES sessions(id),
                role TEXT NOT NULL,content TEXT NOT NULL,at INTEGER NOT NULL,status TEXT NOT NULL,memory_allowed INTEGER NOT NULL DEFAULT 1);
            CREATE INDEX IF NOT EXISTS messages_session ON messages(session,id);
            CREATE TABLE IF NOT EXISTS message_dependencies(message INTEGER NOT NULL REFERENCES messages(id) ON DELETE CASCADE,
                source INTEGER NOT NULL REFERENCES messages(id) ON DELETE CASCADE,PRIMARY KEY(message,source));
            CREATE TABLE IF NOT EXISTS facts(id INTEGER PRIMARY KEY AUTOINCREMENT,key TEXT NOT NULL,text TEXT NOT NULL,
                kind TEXT NOT NULL,state TEXT NOT NULL,importance REAL NOT NULL,at INTEGER NOT NULL,until_at INTEGER NOT NULL,
                through_id INTEGER NOT NULL,replaces INTEGER REFERENCES facts(id) ON DELETE SET NULL,reason TEXT NOT NULL DEFAULT '');
            CREATE UNIQUE INDEX IF NOT EXISTS facts_current_key ON facts(key) WHERE state='active';
            CREATE TABLE IF NOT EXISTS sources(fact INTEGER NOT NULL REFERENCES facts(id) ON DELETE CASCADE,
                message INTEGER NOT NULL REFERENCES messages(id) ON DELETE CASCADE,quote TEXT NOT NULL,PRIMARY KEY(fact,message));
            CREATE TABLE IF NOT EXISTS episodes(id INTEGER PRIMARY KEY AUTOINCREMENT,session TEXT NOT NULL REFERENCES sessions(id),
                first_id INTEGER NOT NULL,last_id INTEGER NOT NULL,summary TEXT NOT NULL,at INTEGER NOT NULL);
            CREATE TABLE IF NOT EXISTS audit(id INTEGER PRIMARY KEY AUTOINCREMENT,at INTEGER NOT NULL,action TEXT NOT NULL,
                fact INTEGER REFERENCES facts(id) ON DELETE CASCADE,before_json TEXT NOT NULL,after_json TEXT NOT NULL);

            CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY,value INTEGER NOT NULL);
            INSERT OR IGNORE INTO meta VALUES('generation',0);
            INSERT OR IGNORE INTO meta VALUES('revision',0);
            CREATE VIRTUAL TABLE IF NOT EXISTS message_fts USING fts5(content,content='messages',content_rowid='id',tokenize='unicode61 remove_diacritics 2');
            CREATE TRIGGER IF NOT EXISTS messages_ai AFTER INSERT ON messages BEGIN INSERT INTO message_fts(rowid,content) VALUES(new.id,new.content); END;
            CREATE TRIGGER IF NOT EXISTS messages_ad AFTER DELETE ON messages BEGIN INSERT INTO message_fts(message_fts,rowid,content) VALUES('delete',old.id,old.content); END;
            CREATE TRIGGER IF NOT EXISTS messages_au AFTER UPDATE OF content ON messages BEGIN
                INSERT INTO message_fts(message_fts,rowid,content) VALUES('delete',old.id,old.content);
                INSERT INTO message_fts(rowid,content) VALUES(new.id,new.content); END;
            """
        );

        InitializeRecall(db);
        InitializeQueue(db);
        Execute(
            db,
            """
            CREATE TABLE IF NOT EXISTS personal_episode_sources(episode INTEGER REFERENCES episodes(id) ON DELETE CASCADE,
                message INTEGER REFERENCES messages(id) ON DELETE CASCADE,quote TEXT NOT NULL);
            CREATE TRIGGER IF NOT EXISTS episode_forget BEFORE DELETE ON messages BEGIN
                DELETE FROM episodes WHERE id IN(SELECT episode FROM personal_episode_sources WHERE message=old.id);
            END;
            """
        );
    }

    private SqliteConnection Open()
    {
        var db = new SqliteConnection(connectionString);
        db.Open();
        Execute(db, "PRAGMA foreign_keys=ON; PRAGMA secure_delete=ON; PRAGMA busy_timeout=10000;");
        return db;
    }

    private static SqliteCommand Command(SqliteConnection db, string sql, params object?[] args)
    {
        var command = db.CreateCommand();
        command.CommandText = sql;
        for (var i = 0; i < args.Length; i++)
            command.Parameters.AddWithValue("$" + i, args[i] ?? DBNull.Value);
        return command;
    }

    private static void Execute(SqliteConnection db, string sql, params object?[] args)
    {
        using var command = Command(db, sql, args);
        command.ExecuteNonQuery();
    }

    private static long Scalar(SqliteConnection db, string sql, params object?[] args)
    {
        using var command = Command(db, sql, args);
        return Convert.ToInt64(command.ExecuteScalar() ?? 0, CultureInfo.InvariantCulture);
    }

    private static List<T> Read<T>(
        SqliteConnection db,
        string sql,
        Func<SqliteDataReader, T> map,
        params object?[] args
    )
    {
        using var command = Command(db, sql, args);
        using var reader = command.ExecuteReader();
        var rows = new List<T>();
        while (reader.Read())
            rows.Add(map(reader));
        return rows;
    }

    private static StoredMessage Message(SqliteDataReader r) =>
        new(
            r.GetInt64(0),
            r.GetString(1),
            r.GetString(2),
            r.GetString(3),
            r.GetInt64(4),
            r.GetString(5)
        );

    private static Fact Memory(SqliteDataReader r) =>
        new(
            r.GetInt64(0),
            r.GetString(1),
            r.GetString(2),
            r.GetString(3),
            r.GetString(4),
            r.GetDouble(5),
            r.GetInt64(6),
            r.GetInt64(7),
            r.GetInt64(8),
            r.IsDBNull(9) ? null : r.GetInt64(9),
            r.GetString(10)
        );

    public long Generation
    {
        get
        {
            using var db = Open();
            return Scalar(db, "SELECT value FROM meta WHERE key='generation'");
        }
    }
    public long Revision
    {
        get
        {
            using var db = Open();
            return Scalar(db, "SELECT value FROM meta WHERE key='revision'");
        }
    }

    private static void BumpRevision(SqliteConnection db) =>
        Execute(db, "UPDATE meta SET value=value+1 WHERE key='revision'");

    public IReadOnlyList<StoredMessage> SearchHistory(
        string query,
        int limit = 12,
        long? from = null,
        long? until = null
    )
    {
        using var db = Open();
        var terms = Regex
            .Matches(query, @"[^\W_]+", RegexOptions.CultureInvariant)
            .Select(m => m.Value)
            .Where(w => w.Length > 1)
            .Distinct()
            .Take(16)
            .ToArray();
        if (terms.Length == 0)
            return Read(
                db,
                "SELECT * FROM messages WHERE at>=$0 AND at<$1 AND memory_allowed=1 AND status='complete' ORDER BY id DESC LIMIT $2",
                Message,
                from ?? 0,
                until ?? long.MaxValue,
                Math.Clamp(limit, 1, 30)
            );
        var match = string.Join(" OR ", terms.Select(w => "\"" + w + "\""));
        return Read(
            db,
            "SELECT m.* FROM message_fts f JOIN messages m ON m.id=f.rowid WHERE message_fts MATCH $0 AND m.at>=$1 AND m.at<$2 AND m.status='complete' AND m.memory_allowed=1 ORDER BY bm25(message_fts),m.id DESC LIMIT $3",
            Message,
            match,
            from ?? 0,
            until ?? long.MaxValue,
            Math.Clamp(limit, 1, 30)
        );
    }

    public IReadOnlyList<Fact> Facts(bool includeHistory = false)
    {
        Maintain();
        using var db = Open();
        return Read(
            db,
            "SELECT * FROM facts "
                + (includeHistory ? "" : "WHERE state='active' ")
                + "ORDER BY at DESC,id DESC",
            Memory
        );
    }

    public IReadOnlyList<Evidence> Sources(long fact)
    {
        using var db = Open();
        return Read(
            db,
            "SELECT message,quote FROM sources WHERE fact=$0 ORDER BY message",
            r => new Evidence(r.GetInt64(0), r.GetString(1)),
            fact
        );
    }

    private static bool SaveFact(
        SqliteConnection db,
        FactCandidate candidate,
        IReadOnlyList<StoredMessage> evidence
    )
    {
        if (
            candidate.Importance < .7
            || candidate.Confidence < .85
            || candidate.Importance > 1
            || candidate.Confidence > 1
            || !double.IsFinite(candidate.Confidence)
            || !double.IsFinite(candidate.Importance)
        )
            return false;
        if (candidate.Kind is not ("profile" or "preference" or "relationship" or "event"))
            return false;
        var key = Regex.Replace(candidate.Key.Trim().ToLowerInvariant(), @"[^\p{L}\p{N}_-]", "_");
        if (
            key.Length is < 1 or > 100
            || string.IsNullOrWhiteSpace(candidate.Text)
            || candidate.Text.Length > 1000
            || candidate.Sources.Count is < 1 or > 12
            || MemorySignal.Noise(candidate.Text)
        )
            return false;
        var sources = new List<(StoredMessage Message, string Quote)>();
        foreach (var source in candidate.Sources)
        {
            var message = evidence.FirstOrDefault(m =>
                m.Id == source.MessageId && m.Role == "user"
            );
            if (
                message == null
                || source.Quote.Trim().Length < 3
                || !message.Content.Contains(source.Quote, StringComparison.Ordinal)
            )
                return false;
            // Do not promote a message explicitly excluded from memory. This is a guard;
            // attribution and entailment additionally remain the extractor's responsibility.
            if (ExcludesMemory(message.Content))
                return false;
            if (
                Regex.IsMatch(
                    candidate.Text,
                    @"(?i)\b(api[_ -]?key|password|senha|access[_ -]?token|private[_ -]?key|bearer\s+[a-z0-9._-]+)\b"
                )
            )
                return false;
            sources.Add((message, source.Quote));
        }
        var through = sources.Max(s => s.Message.Id);
        var at = sources.Max(s => s.Message.At);
        var ttl = Math.Clamp(candidate.TtlDays, 0, 3650);
        var until = ttl > 0 ? at + ttl * 86400000L : 0;
        // Prefer the active row: after a revision restore the newest row is superseded,
        // and superseding that row again would leave two active rows for the key.
        var previous = Read(
                db,
                "SELECT * FROM facts WHERE key=$0 ORDER BY (state='active') DESC, id DESC LIMIT 1",
                Memory,
                key
            )
            .FirstOrDefault();
        // Compare against the newest evidence ever seen for this key, not the restored row:
        // a backlog window older than the superseded revision must not override a restore.
        if (Scalar(db, "SELECT COALESCE(MAX(through_id),0) FROM facts WHERE key=$0", key) > through)
            return false;
        if (
            previous is { State: "active" }
            && previous.Text == candidate.Text
            && previous.Kind == candidate.Kind
            && (previous.Until == 0) == (until == 0)
        )
        {
            foreach (var source in sources)
                Execute(
                    db,
                    "INSERT OR IGNORE INTO sources VALUES($0,$1,$2)",
                    previous.Id,
                    source.Message.Id,
                    source.Quote
                );
            Execute(
                db,
                "UPDATE facts SET through_id=MAX(through_id,$0) WHERE id=$1",
                through,
                previous.Id
            );
            Audit(db, "evidence_merged", previous.Id, previous, previous);
            return true;
        }
        if (previous is { State: "active" })
            Execute(
                db,
                "UPDATE facts SET state='superseded',reason='correction' WHERE id=$0",
                previous.Id
            );
        Execute(
            db,
            "INSERT INTO facts(key,text,kind,state,importance,at,until_at,through_id,replaces,reason) VALUES($0,$1,$2,$3,$4,$5,$6,$7,$8,$9)",
            key,
            candidate.Text,
            candidate.Kind,
            until > 0 && until <= Now ? "archived" : "active",
            candidate.Importance,
            at,
            until,
            through,
            previous?.Id,
            until > 0 && until <= Now ? "expired" : ""
        );
        var id = Scalar(db, "SELECT last_insert_rowid()");
        foreach (var source in sources)
            Execute(
                db,
                "INSERT OR IGNORE INTO sources VALUES($0,$1,$2)",
                id,
                source.Message.Id,
                source.Quote
            );
        Audit(db, previous == null ? "created" : "corrected", id, previous, candidate);
        return true;
    }

    // A first-person "I don't remember X" is a statement about the speaker, not a request to the
    // assistant. Carve only that clear shape out (privacy first: everything else still excludes).
    private static readonly Regex FirstPersonForgettingStatement = new(
        @"\b(?:i|we|they|he|she)\s+(?:(?:really|honestly|just|still)\s+)?(?:do not|don't|dont)\s+remember\b",
        RegexOptions.IgnoreCase | RegexOptions.CultureInvariant
    );

    private static bool ExcludesMemory(string content)
    {
        var remaining = FirstPersonForgettingStatement.Replace(content, " ");
        return Regex.IsMatch(
            remaining,
            @"(?i)\b(do not|don't|dont)\s+(remember|save|store|retain|memorize|record|log)\b|n[aã]o\s+(lembre|guarde|salve|memorize|registre)|\boff the record\b"
        );
    }

    private static void Audit(
        SqliteConnection db,
        string action,
        long fact,
        object? before,
        object? after
    ) =>
        Execute(
            db,
            "INSERT INTO audit(at,action,fact,before_json,after_json) VALUES($0,$1,$2,$3,$4)",
            Now,
            action,
            fact,
            JsonSerializer.Serialize(before),
            JsonSerializer.Serialize(after)
        );

    public void RestoreRevision(long id)
    {
        using var db = Open();
        using var tx = db.BeginTransaction();
        var old = Read(db, "SELECT * FROM facts WHERE id=$0", Memory, id).Single();
        var current = Read(
                db,
                "SELECT * FROM facts WHERE key=$0 AND state='active'",
                Memory,
                old.Key
            )
            .FirstOrDefault();
        if (current != null)
            Execute(
                db,
                "UPDATE facts SET state='superseded',reason='owner restored another revision' WHERE id=$0",
                current.Id
            );
        Execute(
            db,
            "UPDATE facts SET state=$0,reason='owner restored revision' WHERE id=$1",
            old.Until > 0 && old.Until <= Now ? "archived" : "active",
            id
        );
        Audit(db, "restored_revision", id, current, old);

        BumpRevision(db);
        tx.Commit();
    }

    public void Maintain()
    {
        using var db = Open();
        using var tx = db.BeginTransaction();
        foreach (
            var fact in Read(
                db,
                "SELECT * FROM facts WHERE state='active' AND until_at>0 AND until_at<=$0",
                Memory,
                Now
            )
        )
        {
            Execute(db, "UPDATE facts SET state='archived',reason='expired' WHERE id=$0", fact.Id);
            Audit(
                db,
                "archived_expired",
                fact.Id,
                fact,
                fact with
                {
                    State = "archived",
                    Reason = "expired",
                }
            );
        }
        tx.Commit();
    }

    public void ForgetFact(long id)
    {
        using var db = Open();
        using var tx = db.BeginTransaction();
        // Forget all revisions of the selected logical fact and their source messages.
        // Remove shared derivatives too, so retained summaries cannot resurrect a forgotten claim.
        Execute(db, "CREATE TEMP TABLE forgotten_messages(id INTEGER PRIMARY KEY)");
        Execute(
            db,
            "INSERT INTO forgotten_messages SELECT DISTINCT message FROM sources WHERE fact IN (SELECT f.id FROM facts f WHERE f.key=(SELECT key FROM facts WHERE id=$0))",
            id
        );
        Execute(
            db,
            "INSERT OR IGNORE INTO forgotten_messages SELECT a.id FROM messages a WHERE a.role='assistant' AND EXISTS(SELECT 1 FROM messages u JOIN forgotten_messages x ON x.id=u.id WHERE a.session=u.session AND a.id>u.id AND NOT EXISTS(SELECT 1 FROM messages n WHERE n.session=u.session AND n.role='user' AND n.id>u.id AND n.id<a.id))"
        );
        Execute(
            db,
            "INSERT OR IGNORE INTO forgotten_messages WITH RECURSIVE affected(id) AS (SELECT id FROM forgotten_messages UNION SELECT d.message FROM message_dependencies d JOIN affected a ON d.source=a.id) SELECT id FROM affected"
        );
        Execute(
            db,
            "DELETE FROM episodes WHERE EXISTS(SELECT 1 FROM forgotten_messages x JOIN messages m ON m.id=x.id WHERE m.session=episodes.session AND x.id BETWEEN episodes.first_id AND episodes.last_id)"
        );
        Execute(
            db,
            "DELETE FROM facts WHERE key=(SELECT key FROM facts WHERE id=$0) OR id IN (SELECT fact FROM sources WHERE message IN (SELECT id FROM forgotten_messages))",
            id
        );
        Execute(db, "DELETE FROM messages WHERE id IN (SELECT id FROM forgotten_messages)");
        Execute(db, "UPDATE meta SET value=value+1 WHERE key='generation'");
        BumpRevision(db);
        tx.Commit();
        Execute(db, "PRAGMA wal_checkpoint(TRUNCATE)");
    }

    public void ForgetAll()
    {
        using var db = Open();
        using var tx = db.BeginTransaction();
        Execute(
            db,
            "DELETE FROM active_turns;DELETE FROM queue;DELETE FROM memory_vectors;DELETE FROM audit;DELETE FROM sources;DELETE FROM facts;DELETE FROM episodes;DELETE FROM messages;DELETE FROM sessions;UPDATE meta SET value=value+1 WHERE key='generation';UPDATE meta SET value=value+1 WHERE key='revision';"
        );
        tx.Commit();
        Execute(db, "PRAGMA wal_checkpoint(TRUNCATE)");
    }
}

public sealed record StoredMessage(
    long Id,
    string SessionId,
    string Role,
    string Content,
    long At,
    string Status
);

public sealed record Fact(
    long Id,
    string Key,
    string Text,
    string Kind,
    string State,
    double Importance,
    long At,
    long Until,
    long ThroughId,
    long? Replaces,
    string Reason
);

public sealed record Evidence(long MessageId, string Quote);

public sealed record FactCandidate(
    string Key,
    string Text,
    string Kind,
    double Importance,
    double Confidence,
    int TtlDays,
    IReadOnlyList<Evidence> Sources
);

public sealed record CurationWindow(
    string SessionId,
    long Revision,
    IReadOnlyList<StoredMessage> Messages
);

public static class MemorySignal
{
    public static IReadOnlyList<string> Excerpts(string text, int maximum)
    {
        var prose = Prose(text);
        if (prose.Length <= maximum)
            return [prose];
        var head = maximum / 3;
        // Separate literal slices: never fabricate a quote across the omitted middle.
        return [prose[..head], prose[^(maximum - head)..]];
    }

    public static bool Noise(string text) =>
        Regex.IsMatch(
            text,
            @"(?im)Traceback \(most recent call last\)|File ""[^""]+"", line \d+|^\s*at \S+\([^\n]*\)|error CS\d+|\b(api[_ -]?key|password|senha|access[_ -]?token|private[_ -]?key|bearer\s+[a-z0-9._-]+)\b|\bsk-[a-zA-Z0-9]{16,}"
        );

    public static string Prose(string text) =>
        string.Join(
                '\n',
                Regex.Replace(text, @"(?s)```.*?```", "").Split('\n').Where(l => !Noise(l))
            )
            .Trim();
}

public sealed partial class ConversationStore
{
    private static bool SavePersonalEpisode(
        SqliteConnection db,
        CurationWindow window,
        string text,
        IReadOnlyList<Evidence> sources
    )
    {
        if (
            string.IsNullOrWhiteSpace(text)
            || text.Length > 2500
            || MemorySignal.Noise(text)
            || sources.Count is < 1 or > 12
        )
            return false;
        foreach (var e in sources)
            if (
                e.Quote.Length is < 3 or > 300
                || !window.Messages.Any(m =>
                    m.Id == e.MessageId
                    && !ExcludesMemory(m.Content)
                    && m.Content.Contains(e.Quote, StringComparison.Ordinal)
                )
                || MemorySignal.Noise(e.Quote)
            )
                return false;
        if (!sources.Any(e => window.Messages.Any(m => m.Id == e.MessageId && m.Role == "user")))
            return false;
        // The model selects the meaningful interaction, but cannot add unsupported context
        // (such as technical progress or inferred feelings) to this personal-memory view.
        var literal =
            "Shared interaction, with original speaker attribution:\n"
            + string.Join(
                "\n",
                sources
                    .Take(7)
                    .Select(e =>
                        window.Messages.Single(m => m.Id == e.MessageId).Role + ": " + e.Quote
                    )
            );
        Execute(
            db,
            "INSERT INTO episodes(session,first_id,last_id,summary,at) VALUES($0,$1,$2,$3,$4)",
            window.SessionId,
            sources.Min(s => s.MessageId),
            sources.Max(s => s.MessageId),
            literal,
            Now
        );
        var id = Scalar(db, "SELECT last_insert_rowid()");
        foreach (var e in sources)
            Execute(
                db,
                "INSERT INTO personal_episode_sources VALUES($0,$1,$2)",
                id,
                e.MessageId,
                e.Quote
            );
        return true;
    }
}
