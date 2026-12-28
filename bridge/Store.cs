namespace Ellie.Memory;

public record Note(string Key, string Kind, string Quote);

public sealed partial class ConversationStore
{
    public static bool SkipTurn(string user, string assistant) =>
        string.IsNullOrWhiteSpace(user)
        || string.IsNullOrWhiteSpace(assistant)
        || ExcludesMemory(user)
        || MemorySignal.Secret(user)
        || MemorySignal.Secret(assistant)
        || MemorySignal.Diagnostic(MemorySignal.StripFences(user))
        || MemorySignal.Diagnostic(MemorySignal.StripFences(assistant));

    public HashSet<long> SessionSources(string session)
    {
        using var db = Open();
        return Read(db, "SELECT id FROM messages WHERE session=$0", r => r.GetInt64(0), session)
            .ToHashSet();
    }

    // Fact-backed messages must use Ellie's full key/revision cascade instead.
    public void ForgetUncuratedTurn(long userId)
    {
        using var db = Open();
        using var tx = db.BeginTransaction();
        if (Scalar(db, "SELECT COUNT(*) FROM messages WHERE id=$0 AND role='user'", userId) != 1)
            throw new ArgumentException();
        if (Scalar(db, "SELECT COUNT(*) FROM sources WHERE message=$0", userId) != 0)
            throw new InvalidOperationException();
        // Capture always links each reply to its own user message, plus recall evidence.
        // Ellie's delete triggers invalidate episodes, FTS, vectors and dependency edges.
        Execute(
            db,
            """
            WITH RECURSIVE affected(id) AS (
                SELECT $0 UNION SELECT d.message FROM message_dependencies d JOIN affected a ON d.source=a.id
            )
            DELETE FROM messages WHERE id IN (SELECT id FROM affected)
            """,
            userId
        );
        Execute(db, "UPDATE meta SET value=value+1 WHERE key='generation'");
        BumpRevision(db);
        tx.Commit();
        Execute(db, "PRAGMA wal_checkpoint(TRUNCATE)");
    }

    public object Capture(
        string session,
        string user,
        string assistant,
        Note[] notes,
        long[] dependencies,
        long? generation,
        bool curate,
        string route = ""
    )
    {
        if (generation == null)
            return new { stored = false, reason = "missing_generation" };
        using var db = Open();
        using var tx = db.BeginTransaction();
        if (Scalar(db, "SELECT value FROM meta WHERE key='generation'") != generation.Value)
            return new { stored = false, reason = "generation_mismatch" };
        if (SkipTurn(user, assistant))
            return new { stored = false, reason = "skipped" };
        var at = Now;
        var previousReply = Scalar(
            db,
            "SELECT COALESCE(MAX(id),0) FROM messages WHERE session=$0 AND role='assistant'",
            session
        );
        // Keep titles content-free even after a fact and its original have been forgotten.
        Execute(
            db,
            """
            INSERT INTO sessions VALUES($0,'Hermes',$1)
            ON CONFLICT(id) DO UPDATE SET updated=excluded.updated
            """,
            session,
            at
        );
        StoredMessage Append(string role, string body)
        {
            Execute(
                db,
                """
                INSERT INTO messages(session,role,content,at,status,memory_allowed)
                VALUES($0,$1,$2,$3,'complete',1)
                """,
                session,
                role,
                body,
                at
            );
            return new(
                Scalar(db, "SELECT last_insert_rowid()"),
                session,
                role,
                body,
                at,
                "complete"
            );
        }
        var human = Append("user", user);
        var reply = Append("assistant", assistant);
        // Chain each reply to its own user turn, all supplied recall dependencies, AND the
        // immediately preceding assistant reply in the same session so multi-turn follow-ups
        // referencing earlier recalled context cannot survive erasure of that recalled source.
        var allSources = dependencies.Append(human.Id);
        if (previousReply > 0)
            allSources = allSources.Append(previousReply);
        foreach (var source in allSources.Distinct())
            Execute(
                db,
                "INSERT OR IGNORE INTO message_dependencies SELECT $0,id FROM messages WHERE id=$1",
                reply.Id,
                source
            );

        int saved = 0;
        var noteRoute = route ?? "";
        foreach (var note in notes.Take(8))
        {
            if (
                string.IsNullOrWhiteSpace(note.Quote)
                || !user.Contains(note.Quote, StringComparison.Ordinal)
            )
                continue;
            Evidence evidence = new(human.Id, note.Quote);
            if (note.Kind == "episode")
            {
                var revision = Scalar(db, "SELECT value FROM meta WHERE key='revision'");
                if (
                    SavePersonalEpisode(
                        db,
                        new(session, revision, [human, reply]),
                        note.Quote,
                        [evidence],
                        manualNote: true
                    )
                )
                    saved++;
            }
            else if (
                SaveFact(
                    db,
                    new(note.Key, note.Quote, note.Kind, 0.95, 1, 0, [evidence]),
                    [human],
                    noteRoute
                )
            )
                saved++;
        }
        if (saved > 0)
            BumpRevision(db);
        if (curate && !MemoryBrief.IsSmallTalk(user))
            Execute(
                db,
                "INSERT INTO queue(human,reply,route) VALUES($0,$1,$2)",
                human.Id,
                reply.Id,
                noteRoute
            );
        tx.Commit();
        return new { stored = true, saved };
    }
}
