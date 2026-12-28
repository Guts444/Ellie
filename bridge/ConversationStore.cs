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
                through_id INTEGER NOT NULL,replaces INTEGER REFERENCES facts(id) ON DELETE SET NULL,reason TEXT NOT NULL DEFAULT '',
                route TEXT NOT NULL DEFAULT '');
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

        EnsureColumn(db, "facts", "route", "TEXT NOT NULL DEFAULT ''");
        InitializeRecall(db);
        InitializeQueue(db);
        EnsureColumn(db, "queue", "route", "TEXT NOT NULL DEFAULT ''");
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

    private static void EnsureColumn(SqliteConnection db, string table, string column, string definition)
    {
        var exists = Read(
            db,
            $"PRAGMA table_info({table})",
            r => r.GetString(1)
        ).Any(c => c.Equals(column, StringComparison.OrdinalIgnoreCase));
        if (!exists)
            Execute(db, $"ALTER TABLE {table} ADD COLUMN {column} {definition}");
    }

    private SqliteConnection Open()
    {
        var db = new SqliteConnection(connectionString);
        db.Open();
        Execute(db, "PRAGMA foreign_keys=ON; PRAGMA secure_delete=ON; PRAGMA busy_timeout=4000;");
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

    private static bool IsWordChar(char c) => char.IsLetterOrDigit(c) || c == '_';

    private static readonly Regex NegationPrefix = new(
        @"(?i)(?:^|\b)(?:not|never|no\s+longer|without|don't|dont|doesn't|doesnt|didn't|didnt|isn't|isnt|aren't|arent|wasn't|wasnt|weren't|werent|won't|wont|can't|cant|cannot|n[aã]o|nunca|jamais|sem)\b",
        RegexOptions.CultureInvariant
    );

    internal static bool ValidQuote(string content, string quote, bool checkNegation)
    {
        if (string.IsNullOrWhiteSpace(quote))
            return false;
        var normContent = content.Replace('’', '\'');
        var normQuote = quote.Replace('’', '\'');
        var startsWord = IsWordChar(normQuote[0]);
        var endsWord = IsWordChar(normQuote[^1]);
        var searchAt = 0;
        while (searchAt <= normContent.Length - normQuote.Length)
        {
            var idx = normContent.IndexOf(normQuote, searchAt, StringComparison.Ordinal);
            if (idx < 0)
                return false;
            var leftOk = !startsWord || idx == 0 || !IsWordChar(normContent[idx - 1]);
            var end = idx + normQuote.Length;
            var rightOk = !endsWord || end == normContent.Length || !IsWordChar(normContent[end]);
            if (leftOk && rightOk)
            {
                if (!checkNegation)
                    return true;
                // Walk back to the start of the current sentence/clause (up to 40 chars).
                var clauseStart = Math.Max(0, idx - 40);
                for (var p = idx - 1; p >= clauseStart; p--)
                {
                    if (normContent[p] is '.' or '!' or '?' or ';' or '\n')
                    {
                        clauseStart = p + 1;
                        break;
                    }
                }
                var prefix = normContent[clauseStart..idx];
                if (!NegationPrefix.IsMatch(prefix))
                    return true;
            }
            searchAt = idx + 1;
        }
        return false;
    }

    private static bool SaveFact(
        SqliteConnection db,
        FactCandidate candidate,
        IReadOnlyList<StoredMessage> evidence,
        string route = ""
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
                || !ValidQuote(message.Content, source.Quote, checkNegation: true)
            )
                return false;
            // Do not promote a message explicitly excluded from memory. This is a guard;
            // attribution and entailment additionally remain the extractor's responsibility.
            if (ExcludesMemory(message.Content))
                return false;
            if (MemorySignal.Secret(candidate.Text))
                return false;
            sources.Add((message, source.Quote));
        }
        var through = sources.Max(s => s.Message.Id);
        var oldest = sources.Min(s => s.Message.Id);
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
        // Compare against the newest evidence ever seen for this key using the oldest cited
        // source too: a multi-source batch must not combine an older superseded turn with a
        // newer turn to override a correction or restored revision.
        var maxSeen = Scalar(db, "SELECT COALESCE(MAX(through_id),0) FROM facts WHERE key=$0", key);
        if (maxSeen > through || maxSeen > oldest)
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
            "INSERT INTO facts(key,text,kind,state,importance,at,until_at,through_id,replaces,reason,route) VALUES($0,$1,$2,$3,$4,$5,$6,$7,$8,$9,$10)",
            key,
            candidate.Text,
            candidate.Kind,
            until > 0 && until <= Now ? "archived" : "active",
            candidate.Importance,
            at,
            until,
            through,
            previous?.Id,
            until > 0 && until <= Now ? "expired" : "",
            route ?? ""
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
        var normalized = content.Replace('’', '\'');
        var remaining = FirstPersonForgettingStatement.Replace(normalized, " ");
        return Regex.IsMatch(
            remaining,
            @"(?i)\b(?:(?:do not|don't|dont)\s+(?:ever\s+)?|never\s+)(remember|save|store|retain|memorize|record|log)\b|n[aã]o\s+(lembre|lembrar|guarde|guardar|salve|salvar|memorize|memorizar|registre|registrar|armazene|armazenar)\b|\boff the record\b"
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

public sealed record EpisodeExcerpt(long MessageId, string Role, string Quote);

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

    public static string StripFences(string text)
    {
        // Strip closed or unclosed fenced code blocks (backticks or tildes).
        var stripped = Regex.Replace(text, @"(?s)```.*?```|~~~.*?~~~", "");
        stripped = Regex.Replace(stripped, @"(?s)(?:```|~~~).*$", "");
        return stripped;
    }

    public static bool Secret(string text) =>
        Regex.IsMatch(
            text,
            @"(?i)\b(api[_ -]?key|password|senha|access[_ -]?token|private[_ -]?key|bearer\s+[a-z0-9._-]+)\b|\bsk-[a-zA-Z0-9]{16,}"
        );

    public static bool Diagnostic(string text) =>
        Regex.IsMatch(
            text,
            @"(?im)Traceback \(most recent call last\)|File ""[^""]+"", line \d+|^\s*at \S+\([^\n]*\)|error CS\d+"
        );

    public static bool Noise(string text) => Secret(text) || Diagnostic(text);

    public static string Prose(string text) =>
        string.Join('\n', StripFences(text).Split('\n').Where(l => !Noise(l))).Trim();
}

public sealed partial class ConversationStore
{
    private static bool SavePersonalEpisode(
        SqliteConnection db,
        CurationWindow window,
        string text,
        IReadOnlyList<Evidence> sources,
        bool manualNote = false
    )
    {
        if (
            string.IsNullOrWhiteSpace(text)
            || text.Length > 2500
            || MemorySignal.Noise(text)
            || sources.Count is < 1 or > 12
        )
            return false;
        int userChars = 0,
            assistantCount = 0;
        var kept = sources.Take(7).ToArray();
        foreach (var e in kept)
        {
            var match = window.Messages.FirstOrDefault(m =>
                m.Id == e.MessageId
                && !ExcludesMemory(m.Content)
                && m.Content.Contains(e.Quote, StringComparison.Ordinal)
                && ValidQuote(m.Content, e.Quote, checkNegation: false)
            );
            if (
                e.Quote.Trim().Length < 3
                || e.Quote.Length > 300
                || match == null
                || MemorySignal.Noise(e.Quote)
            )
                return false;
            if (match.Role == "user")
                userChars += e.Quote.Trim().Length;
            else
            {
                assistantCount++;
                if (!manualNote && (assistantCount > 2 || e.Quote.Length > 160))
                    return false;
            }
        }
        if (userChars == 0 || (!manualNote && userChars < 10))
            return false;
        // Persist only verbatim speaker-attributed excerpts from the conversation window.
        // Flatten internal newlines in the derived summary so an assistant quote cannot
        // forge a new speaker-prefixed line; exact quotes stay in personal_episode_sources.
        var literal =
            "Shared interaction, with original speaker attribution:\n"
            + string.Join(
                "\n",
                kept.Select(e =>
                    window.Messages.Single(m => m.Id == e.MessageId).Role
                    + ": "
                    + Regex.Replace(e.Quote, @"\r?\n+", " ")
                )
            );
        Execute(
            db,
            "INSERT INTO episodes(session,first_id,last_id,summary,at) VALUES($0,$1,$2,$3,$4)",
            window.SessionId,
            kept.Min(s => s.MessageId),
            kept.Max(s => s.MessageId),
            literal,
            Now
        );
        var id = Scalar(db, "SELECT last_insert_rowid()");
        foreach (var e in kept)
            Execute(
                db,
                "INSERT INTO personal_episode_sources VALUES($0,$1,$2)",
                id,
                e.MessageId,
                e.Quote
            );
        return true;
    }

    public IReadOnlyList<EpisodeExcerpt> EpisodeExcerpts(long episodeId)
    {
        using var db = Open();
        return Read(
            db,
            """
            SELECT s.message, m.role, s.quote
            FROM personal_episode_sources s
            JOIN messages m ON m.id=s.message
            WHERE s.episode=$0 AND m.memory_allowed=1 AND m.status='complete'
            ORDER BY s.rowid
            """,
            r => new EpisodeExcerpt(r.GetInt64(0), r.GetString(1), r.GetString(2)),
            episodeId
        );
    }
}
