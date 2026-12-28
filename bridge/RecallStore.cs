using System.Security.Cryptography;
using System.Text;
using Microsoft.Data.Sqlite;

namespace Ellie.Memory;

public sealed record MemoryDocument(
    string Kind,
    long Id,
    int Part,
    string Text,
    long At,
    string State,
    IReadOnlyList<long> Sources,
    string Key = ""
)
{
    public string Identity => $"{Kind}:{Id}:{Part}";
    public string Fingerprint =>
        Convert.ToHexString(
            SHA256.HashData(
                Encoding.UTF8.GetBytes(
                    $"{Kind}|{Id}|{Part}|{At}|{State}|{string.Join(',', Sources)}|{Text}"
                )
            )
        );
}

public sealed record StoredVector(string Identity, string Fingerprint, float[] Values);

public sealed partial class ConversationStore
{
    private static void InitializeRecall(SqliteConnection db)
    {
        Execute(
            db,
            """
            CREATE TABLE IF NOT EXISTS memory_vectors(kind TEXT NOT NULL,entity_id INTEGER NOT NULL,part INTEGER NOT NULL,model TEXT NOT NULL,fingerprint TEXT NOT NULL,vector BLOB NOT NULL,PRIMARY KEY(kind,entity_id,part,model));
            CREATE TRIGGER IF NOT EXISTS recall_message_delete AFTER DELETE ON messages BEGIN DELETE FROM memory_vectors WHERE kind='message' AND entity_id=old.id; END;
            CREATE TRIGGER IF NOT EXISTS recall_message_update AFTER UPDATE OF content,status,memory_allowed ON messages BEGIN DELETE FROM memory_vectors WHERE kind='message' AND entity_id=old.id; END;
            CREATE TRIGGER IF NOT EXISTS recall_fact_delete AFTER DELETE ON facts BEGIN DELETE FROM memory_vectors WHERE kind='fact' AND entity_id=old.id; END;
            CREATE TRIGGER IF NOT EXISTS recall_fact_update AFTER UPDATE ON facts BEGIN DELETE FROM memory_vectors WHERE kind='fact' AND entity_id=old.id; END;
            CREATE TRIGGER IF NOT EXISTS recall_episode_delete AFTER DELETE ON episodes BEGIN DELETE FROM memory_vectors WHERE kind='episode' AND entity_id=old.id; END;
            """
        );
    }

    public IReadOnlyList<MemoryDocument> RecallDocuments()
    {
        using var db = Open();
        return RecallDocuments(db);
    }

    private static IReadOnlyList<MemoryDocument> RecallDocuments(SqliteConnection db)
    {
        var messages = Read(
            db,
            "SELECT * FROM messages WHERE memory_allowed=1 AND status='complete' AND content<>'' ORDER BY id",
            Message
        );
        var eligible = messages.ToDictionary(m => m.Id);
        var documents = new List<MemoryDocument>();
        void Add(
            string kind,
            long id,
            string text,
            long at,
            string state,
            IReadOnlyList<long> sources,
            string key = ""
        )
        {
            // Overlapping bounded chunks cover the entire source, rather than silently embedding only its beginning.
            for (int start = 0, part = 0; start < text.Length; start += 1100, part++)
                documents.Add(
                    new(
                        kind,
                        id,
                        part,
                        text.Substring(start, Math.Min(1400, text.Length - start)),
                        at,
                        state,
                        sources,
                        key
                    )
                );
        }
        foreach (var m in messages)
            Add("message", m.Id, $"{m.Role}: {m.Content}", m.At, "original", [m.Id]);
        foreach (
            var fact in Read(db, "SELECT * FROM facts WHERE state IN ('active','archived')", Memory)
        )
        {
            var sources = Read(
                db,
                "SELECT message FROM sources WHERE fact=$0",
                r => r.GetInt64(0),
                fact.Id
            );
            if (sources.Count > 0 && sources.All(eligible.ContainsKey))
                Add("fact", fact.Id, fact.Text, fact.At, fact.State, sources, fact.Key);
        }
        foreach (
            var e in Read(db, "SELECT id,session,first_id,last_id,summary FROM episodes", r => new
            {
                Id = r.GetInt64(0),
                Session = r.GetString(1),
                First = r.GetInt64(2),
                Last = r.GetInt64(3),
                Summary = r.GetString(4),
            })
        )
        {
            var explicitSources = Read(
                db,
                "SELECT message FROM personal_episode_sources WHERE episode=$0",
                r => r.GetInt64(0),
                e.Id
            );
            if (explicitSources.Count > 0)
            {
                if (explicitSources.All(eligible.ContainsKey))
                    Add(
                        "episode",
                        e.Id,
                        e.Summary,
                        explicitSources.Select(id => eligible[id].At).Min(),
                        "personal interaction summary",
                        explicitSources
                    );
                continue;
            }
        }
        return documents;
    }

    public IReadOnlyList<StoredVector> RecallVectors(string model)
    {
        using var db = Open();
        return Read(
            db,
            "SELECT kind,entity_id,part,fingerprint,vector FROM memory_vectors WHERE model=$0",
            r =>
            {
                var bytes = (byte[])r[4];
                var values = new float[bytes.Length / 4];
                Buffer.BlockCopy(bytes, 0, values, 0, bytes.Length);
                return new StoredVector(
                    $"{r.GetString(0)}:{r.GetInt64(1)}:{r.GetInt32(2)}",
                    r.GetString(3),
                    values
                );
            },
            model
        );
    }

    public bool SaveRecallVectors(
        string model,
        long generation,
        IReadOnlyList<(MemoryDocument Document, float[] Values)> rows
    )
    {
        // Recheck the snapshot after inference, inside the same transaction as index writes.
        using var db = Open();
        using var tx = db.BeginTransaction();
        if (Scalar(db, "SELECT value FROM meta WHERE key='generation'") != generation)
            return false;
        var current = RecallDocuments(db).ToDictionary(d => d.Identity, d => d.Fingerprint);
        foreach (var (doc, values) in rows)
        {
            if (!current.TryGetValue(doc.Identity, out var hash) || hash != doc.Fingerprint)
                return false;
            if (values.Length != 384 || values.Any(v => !float.IsFinite(v)))
                throw new InvalidOperationException(
                    "The embedding model returned an invalid memory vector."
                );
            // Deleted/edited originals cannot be resurrected by a late inference result.
            if (
                doc.Sources.Any(id =>
                    Scalar(
                        db,
                        "SELECT COUNT(*) FROM messages WHERE id=$0 AND memory_allowed=1 AND status='complete'",
                        id
                    ) != 1
                )
            )
                return false;
            var bytes = new byte[values.Length * 4];
            Buffer.BlockCopy(values, 0, bytes, 0, bytes.Length);
            Execute(
                db,
                "INSERT OR REPLACE INTO memory_vectors VALUES($0,$1,$2,$3,$4,$5)",
                doc.Kind,
                doc.Id,
                doc.Part,
                model,
                hash,
                bytes
            );
        }
        tx.Commit();
        return true;
    }

    public IReadOnlyList<StoredMessage> RecallOriginals(IEnumerable<long> ids, int max = 24)
    {
        using var db = Open();
        var result = new List<StoredMessage>();
        foreach (var id in ids.Distinct().Take(max))
        {
            var rows = Read(
                db,
                "SELECT * FROM messages WHERE id=$0 AND memory_allowed=1 AND status='complete'",
                Message,
                id
            );
            result.AddRange(rows);
        }
        return result;
    }

    public IReadOnlyList<Fact> RecallCurrentCorrections(IEnumerable<long> ids)
    {
        using var db = Open();
        var result = new List<Fact>();
        foreach (var id in ids.Distinct().Take(80))
            result.AddRange(
                Read(
                    db,
                    "SELECT DISTINCT current.* FROM sources s JOIN facts old ON old.id=s.fact JOIN facts current ON current.key=old.key WHERE s.message=$0 AND current.state='active'",
                    Memory,
                    id
                )
            );
        return result.DistinctBy(f => f.Id).ToArray();
    }
}
