# Ellie

**Personal memory for Hermes Agent, with evidence you can inspect.** Ellie remembers across local conversations, distinguishes a personal fact from a shared joke, and lets you trace a correction back to the user's own words.

> **Monday** · “My favorite fruit is mango.”<br>
> **Thursday** · “Correction: my favorite fruit is now a pear, no longer mango.”<br>
> **Friday** · A search for *mango* returns the current preference first. Both original statements remain available until you forget them.

Ellie is a Hermes Python SDK memory provider with a local .NET 10 engine. Tested on Windows x64 against Hermes 1.1.1. This preview targets one person using the CLI, TUI or Desktop. It ships without history, credentials, personality prompts or dependencies on another desktop application.

## How it works

1. **Capture** saves completed user messages and final replies in a profile-local SQLite database. The plugin ignores raw tool transcripts and hidden reasoning.
2. **Curate** optionally runs after a quiet period. The model selects exact quotes and topic keys. The engine checks message IDs, speaker, literal text, scores and freshness before committing. Shared moments have their own speaker-attributed episodes.
3. **Recall** combines SQLite full-text search, message-date filters and multilingual E5 embeddings on CPU. An opening brief includes recent moments and current facts even on a greeting.
4. **Revise or forget** keeps a correction history or removes sources and tracked derivatives on an explicit owner action.

A model can misinterpret a real quote or pick a different key. Read [the design and limitations](docs/design.md) before using real conversations.

## Build and install

Use PowerShell, the .NET 10 SDK and a Hermes installation with the Python SDK. The preparation step downloads the pinned [multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small/tree/614241f622f53c4eeff9890bdc4f31cfecc418b3) encoder and tokenizer and checks both hashes.

```powershell
.\tools\Fetch-MemoryModel.ps1
.\build.ps1
```

The complete plugin is in `dist/ellie`. For keyword-only recall run `.\build.ps1 -KeywordOnly` instead and use `dist-keyword/ellie`. Published folders include a self-contained runtime. Ellie never downloads a model on startup.

Choose a fresh test profile. Copy the complete built `ellie` folder into its `plugins` directory. Check for `plugins/ellie/plugin.yaml` and `plugins/ellie/engine/EllieBridge.exe`. Select that same profile and run the following commands.

```powershell
hermes memory setup ellie
hermes memory status
```

Start a new chat. Selecting Ellie changes the external memory provider for this profile. Hermes's built-in memory and session history remain separate. Keep memory tools enabled so Hermes can include the opening brief. Try saving a statement using `ellie_note` and searching in another chat with `ellie_search`.

## Enable automatic curation

By default Ellie stores completed turns and supports explicit notes without calling a second model. To enable background extraction, create `plugin-data/ellie/curation.json` **under the selected profile** and restart Hermes. Choose one configuration.

**Local server** · Set the model ID to one served by an OpenAI-compatible chat completions endpoint on 127.0.0.1.

```json
{"enabled": true, "provider": "localhost", "model": "your-local-model", "port": 1234, "idle_seconds": 8}
```

**OpenCode Go** · This option sends bounded conversation excerpts and current fact text to OpenCode. Calls consume your account allowance. Make `OPENCODE_GO_API_KEY` available in the Hermes process environment. Keep credentials out of the file and repository.

```json
{"enabled": true, "provider": "opencode-go", "model": "deepseek-v4.1-flash", "idle_seconds": 8}
```

No manual note call is needed. Say “I prefer short replies in Portuguese,” allow the curator to finish, and open a new session. Check pending work with the status command below. Set `enabled` to false and restart to stop new curation. Existing work remains in the database. Review [privacy boundaries](docs/design.md#privacy-and-retention) before changing routes.

## Inspect the evidence

From the installed plugin folder, use Python 3 and the exact profile directory. These commands display private data locally.

```powershell
python manage.py --home $env:HERMES_HOME status
python manage.py --home $env:HERMES_HOME facts
python manage.py --home $env:HERMES_HOME history "fruit"
```

Close Hermes before editing. These independent examples use placeholder IDs.

| Action | Arguments after the profile path |
| --- | --- |
| Restore a fact revision | `restore 2 --confirm` |
| Forget every revision and source of a key | `forget 2 --confirm` |
| Remove a turn without a linked fact | `forget-turn 7 --confirm` using its user message ID |
| Clear Ellie's database contents | `forget-all --confirm` |
| Re-enable paused or deferred queue items | `retry` |

Start fresh after editing. Erasure applies only to Ellie's database. It cannot remove separate Hermes transcripts, cached prompts, model-provider copies or backups.

## Evaluation

On a 12-query synthetic follow-up, Ellie and local Mem0 both retrieved the intended source in the first three results for 11 queries. Native Hermes message search did so for 5. This comparison uses raw messages with model extraction disabled. [See the fixtures, results and reproduction commands](benchmarks/README.md).

[Integration checks](docs/testing.md) · [Storage and worker design](docs/design.md) · [MIT license](LICENSE)
