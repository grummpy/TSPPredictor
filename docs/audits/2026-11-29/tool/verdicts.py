"""Verdict table for the ten censuses (Nov 29 2026 idea pack, section 12).

Verdict buckets: ok (already correct), fixed (changed on the census branch), accepted (kept, reason given;
"(risk" in the label marks it as a recommendation), NOT_APPLICABLE (the hit is not the pattern the census is about).
Every detector hit must resolve to one of these; classify() returns UNREVIEWED otherwise and the ledger refuses to build.
"""
SHORT = {"master-chief-hologram": "MC", "commander-nova": "NOVA", "Decker-Family-HUD": "HUD", "TSPPredictor": "TSP"}
OV = {}


def ov(repo, census, file, lines, verdict, label, reason):
    for ln in (lines if isinstance(lines, (list, tuple)) else [lines]):
        OV[(repo, census, file, ln)] = (verdict, label, reason)


# ------------------------------------------------------------------ 12.1 Single-Generation Rotation
NA_CAP = "upload/request size cap, not a log rotation"
ov("MC", "12.1", "diagnostics-store.js", [7, 8], "fixed", "1 generation -> 4 generations",
   "diagnostics.jsonl rotated to one .previous at 256 KB and deleted the older .previous each time (at most ~512 KB of history). Now keeps .previous, .previous.2 ... .previous.4.")
for f in ("document-reader-adapter.js", "document-reader-host.js", "document-reader-runtime.js"):
    ov("MC", "12.1", f, "*", "NOT_APPLICABLE", "size cap", NA_CAP)
ov("MC", "12.1", "local-ai-audit.js", [3, 7, 8], "accepted", "1 generation (.previous) (risk)",
   "local-ai audit rotates to a single .previous at 256 KB; renameSync replaces the older .previous, so at most ~512 KB survives. local-ai-audit.js is under open PR #59; reuse diagnostics-store's rotateGenerations after it merges.")
ov("MC", "12.1", "main.js", [554, 556], "accepted", "1 generation (.previous) (risk)",
   "tool-audit log rotates to a single .previous at 256 KB, overwriting the last one: at most two files ever. main.js is under open PRs; switch to rotateGenerations after they merge.")
ov("MC", "12.1", "main.js", [11, 515, 761, 2183], "accepted", "no rotation (grows forever)",
   "startup-checkpoints.log, worker-operations.jsonl, comfyui-watchdog.log and startup-errors.log are append-only with no cap or rotation. Small lines, but unbounded; give them the same capped multi-generation rotation.")
ov("MC", "12.1", "scripts/launch-mac.sh", "*", "accepted", "no rotation (grows forever)",
   "launcher.log and app.log under ~/Library/Logs are appended on every launch (including npm ci/test/build output) and never rotated. Recommend newsyslog or a size check that keeps a few numbered copies.")
ov("MC", "12.1", "scripts/manage-comfyui-worker.ps1", 112, "accepted", "no rotation (grows forever)",
   "ComfyUI worker stdout/stderr logs on the Windows worker are appended forever. Recommend a size check at worker start that keeps a few numbered copies.")
ov("NOVA", "12.1", "app/src/hooks/useHologram.ts", 74, "NOT_APPLICABLE", "image carousel", "rotateStill cycles hologram stills; not a log")
for f in ("app/backend/app/api/documents.py", "app/backend/app/api/imports_api.py"):
    ov("HUD", "12.1", f, "*", "NOT_APPLICABLE", "size cap", NA_CAP)
ov("HUD", "12.1", "app/backend/app/core/logging_config.py", 31, "fixed", "no rotation -> 5 generations",
   "hud.log was a plain FileHandler that grew forever. Now RotatingFileHandler, 5 MB x 5 numbered generations.")
ov("HUD", "12.1", "app/backend/app/services/backup_service.py", 180, "ok", "append-only audit (keeps all)",
   "restore-override audit trail: one fsync'd JSON line per override; keeping all of it is the point and it stays small")
ov("HUD", "12.1", "app/backend/app/services/recovery_addons_service.py", 88, "ok", "append-only history (keeps all)",
   "restore-rehearsal history, one line per manual rehearsal; small and meant to be kept")
ov("HUD", "12.1", "scripts/Open Decker HUD.command", 19, "accepted", "no rotation (grows forever)",
   "~/Library/Logs/Decker-Family-HUD-launcher.log is appended on every launch and never rotated. Small, but unbounded.")
ov("HUD", "12.1", "scripts/update-and-restart.sh", 34, "accepted", "no rotation (grows forever)",
   "update log gets the full output of every update (pip/npm) appended and is never rotated. update-and-restart.sh is under open PR #12; add a size check there after it merges.")
ov("TSP", "12.1", "tsppredictor/connectors/tracking.py", 31, "ok", "append-only run history (keeps all)", "runs.jsonl: one line per build, meant as full history")
ov("TSP", "12.1", "tsppredictor/journal.py", 159, "NOT_APPLICABLE", "user data file", "the journal is the user's own notes file, kept in full by design; not a log")
ov("TSP", "12.1", "tsppredictor/journal_insights.py", 156, "NOT_APPLICABLE", "user data file", "IFT diary rows are user records kept in full; not a log")

# ------------------------------------------------------------------ 12.2 Unkeyed Hash
NA_CONTENT = "digest of file or content bytes (integrity, cache or dedupe key), not a small guessable user value"
NA_RECORD = "integrity digest of a whole structured record that is stored next to it in the clear"
for f, ls in [("addons/registry.js", 148), ("artifact-data-bundle.js", [13, 147]), ("audio-production.js", 14), ("canonical-governance-bridge.js", 40),
              ("canonical-scorecard-evaluator.js", 14), ("comfyui-client.js", 330), ("document-generator.js", 118), ("document-reader-adapter.js", 27),
              ("evaluation/agent-capability-20/acceptance.js", 82), ("evaluation/agent-capability-20/output-acceptance.js", 17), ("extension-sdk.js", 12),
              ("file-ingestion.js", 25), ("image-output-validator.js", 7), ("local-tool-executor.js", 33), ("main.js", [410, 424, 844, 876, 1120, 1773, 2591, 2740, 2894]),
              ("repository-index.js", 7), ("retrieval-provenance.js", 6), ("scripts/finalize-juggernaut-download.ps1", 11), ("scripts/generate-release-manifest.js", [4, 6]),
              ("scripts/install-downloaded-sdxl-assets.ps1", [59, 66, 75]), ("scripts/install-juggernaut-xl-v9.ps1", 7), ("scripts/install-sdxl-model.ps1", [8, 16]),
              ("scripts/run-canonical-scorecard-parity.py", 22), ("scripts/validate-visual-regression.js", 14), ("verification-engine.js", 75), ("workflow-registry.js", 7),
              ("data-lens.js", 12)]:
    ov("MC", "12.2", f, ls, "NOT_APPLICABLE", "content digest", NA_CONTENT)
for f, ls in [("agent-tool-evidence.js", 14), ("artifact-data-bundle.js", 135), ("bot-coordination-store.js", 79), ("bot-handoff-executor.js", 9),
              ("governed-agent-plan.js", 15), ("durable-workflow.js", 4), ("workflow-schedule-store.js", 7), ("generative-benchmark.js", 65),
              ("scripts/run-canonical-scorecard-parity.js", 17), ("rag-index.js", 51), ("training-data.js", 7)]:
    ov("MC", "12.2", f, ls, "NOT_APPLICABLE", "record digest", NA_RECORD)
ov("MC", "12.2", "build-archive-matcher.js", 214, "NOT_APPLICABLE", "local cache name", "sha1 of a local absolute path used as a short cache file name; the path is not secret and never leaves the Mac")
ov("MC", "12.2", "main.js", 536, "NOT_APPLICABLE", "local scope key", "hash of the project folder path used as a local history folder name; never leaves the Mac")
ov("MC", "12.2", "png-workflow-metadata.js", [97, 98], "NOT_APPLICABLE", "plaintext beside hash", "the prompt and workflow are returned in plain text next to the hash, so the hash hides nothing")
ov("MC", "12.2", "pocket-command-relay.js", 3, "NOT_APPLICABLE", "content digest", "checks uploaded image bytes against their sha256")
ov("MC", "12.2", "pocket-command-relay.js", 49, "ok", "keyed (HMAC)", "pairing proof is an HMAC with the per-pairing secret")
ov("MC", "12.2", "local-telemetry.js", 14, "accepted", "plain sha256 of prompt (risk)",
   "playground() reports promptStored:false but keeps promptHash = sha256(prompt). Short or common prompts can be recovered by hashing guesses. Recommend HMAC with a local key kept in the macOS Keychain.")
ov("MC", "12.2", "src/agents/encrypted-export.js", [8, 19], "accepted", "passphrase -> key by one sha256 (risk)",
   "the export key is sha256(passphrase) with no salt and no work factor, so a guessable passphrase falls to a fast dictionary attack. Recommend scrypt or PBKDF2 with a random salt and a format version byte, keeping a decrypt path for old exports.")
ov("NOVA", "12.2", "addons/asset-integrity/index.mjs", 4, "NOT_APPLICABLE", "content digest", NA_CONTENT)
ov("NOVA", "12.2", "addons/voice-sample-comparer/index.mjs", 5, "NOT_APPLICABLE", "content digest", NA_CONTENT)
ov("NOVA", "12.2", "app/shared/tts-cache.mjs", 4, "NOT_APPLICABLE", "cache key", "in-memory TTS cache key; the cached audio holds the same text, and nothing leaves the process")
for f, ls in [("app/backend/app/services/backup_service.py", 49), ("app/backend/app/services/build_manifest_service.py", 25),
              ("app/backend/app/services/documents_backup_service.py", [23, 50, 84]), ("app/backend/app/utils/hashing.py", [9, 20]),
              ("scripts/start_hud.ps1", 28), ("scripts/update_build_manifest.py", 30), ("scripts/verify-served-frontend.js", 59)]:
    ov("HUD", "12.2", f, ls, "NOT_APPLICABLE", "content digest", NA_CONTENT)
ov("HUD", "12.2", "app/backend/app/services/backup_service.py", [150, 261], "ok", "keyed (HMAC)", "backup manifest seal is an HMAC with a Keychain key, compared in constant time")
ov("HUD", "12.2", "app/backend/app/services/connector_service.py", [137, 317], "NOT_APPLICABLE", "change-detection hash",
   "content hash of calendar/task fields stored in the same DB row as those fields; used to detect edits")
for f, ls in [("tsppredictor/build.py", 92), ("tsppredictor/connectors/localsend.py", 56), ("tsppredictor/data/release_calendar.py", [233, 265]),
              ("tsppredictor/data/snapshot.py", 50), ("tsppredictor/provenance.py", 18)]:
    ov("TSP", "12.2", f, ls, "NOT_APPLICABLE", "content digest", NA_CONTENT)
ov("TSP", "12.2", "tsppredictor/connectors/exports.py", 25, "ok", "id hash for file names",
   "hashes the journal id only to keep paths and raw ids out of file names; the note body carries the id anyway, so no secrecy is claimed")
ov("TSP", "12.2", "tsppredictor/journal.py", 48, "NOT_APPLICABLE", "local identifier", "legacy entry id derived from fields stored in the same entry")

# ------------------------------------------------------------------ 12.3 Embedded Contact String
ov("MC", "12.3", "main.js", 291, "NOT_APPLICABLE", "UI help link", "help link shown in Settings, not sent in a request")
ov("MC", "12.3", "main.js", 320, "ok", "repo link (one place)", "PR list link for this repo; accurate, defined once")
ov("MC", "12.3", "main.js", 703, "accepted", "UA 'master-chief-hologram' (1 of 2)",
   "GitHub requires a User-Agent; this one differs from web-evidence.js ('MasterChiefHologram/1.0 evidence-reader'). Recommend one constant with the app version.")
ov("MC", "12.3", "web-evidence.js", 7, "accepted", "UA 'MasterChiefHologram/1.0' (2 of 2)",
   "evidence reader UA hardcodes version 1.0 (app is newer) and is defined apart from main.js. Recommend one constant built from package.json version.")
ov("MC", "12.3", "scripts/setup-comfyui-windows.ps1", 35, "NOT_APPLICABLE", "clone source", "git clone URL of a third-party repo, not a contact string")
ov("MC", "12.3", "scripts/setup-deepteam.sh", 11, "NOT_APPLICABLE", "clone source", "git clone URL of a third-party repo, not a contact string")
ov("MC", "12.3", "voice-installation.js", 11, "NOT_APPLICABLE", "doc link", "install instructions link shown to the user")
ov("HUD", "12.3", "app/backend/app/services/zillow_service.py", 45, "accepted", "spoofed browser UA, no contact (risk)",
   "Zillow refresh sends a Safari User-Agent from a hardcoded string and identifies no app or contact. Scraping under a browser identity can break or violate site terms. Recommend an honest UA from one setting, or drop the scrape.")
ov("HUD", "12.3", "app/frontend/src/App.tsx", 65, "NOT_APPLICABLE", "UI link", "Vite template link in the UI, not a request header")
for f, ls in [("tsppredictor/backtest/compare.py", 49), ("tsppredictor/connectors/h15.py", 27), ("tsppredictor/journal_insights.py", [46, 147, 194])]:
    ov("TSP", "12.3", f, ls, "NOT_APPLICABLE", "dict key 'from'", "'from' is a date-range key, not a From header")
ov("TSP", "12.3", "tsppredictor/data/ingest_tsp.py", 3, "NOT_APPLICABLE", "docstring", "docstring describing the request headers")
ov("TSP", "12.3", "tsppredictor/data/release_calendar.py", 287, "NOT_APPLICABLE", "docstring", "docstring for the TSP_CONTACT_EMAIL setting")
ov("TSP", "12.3", "tsppredictor/data/release_calendar.py", 295, "ok", "honest UA + optional contact from env",
   "UA names the app and appends TSP_CONTACT_EMAIL when set; one place, nothing personal hardcoded")
ov("TSP", "12.3", "tsppredictor/data/ingest_tsp.py", 62, "accepted", "spoofed Chrome UA (1 of 3)",
   "tsp.gov download sends a Chrome User-Agent (UA constant, line 25) by design per the module docstring. It is one of three different UA strings in the package (also h15.py and release_calendar.py). Recommend one helper that builds the UA.")
ov("TSP", "12.3", "tsppredictor/connectors/h15.py", 48, "accepted", "inline UA (2 of 3)",
   "'Mozilla/5.0 (TSP Predictor; educational)' is set inline, apart from the other two UA strings; no contact. Recommend the shared helper with TSP_CONTACT_EMAIL.")

# ------------------------------------------------------------------ 12.4 Signal Handler
NA_SEND = "sends SIGTERM to a child process; not a handler in this process"
ov("MC", "12.4", "commander-nova.js", 50, "NOT_APPLICABLE", "child kill", NA_SEND)
ov("MC", "12.4", "deepteam-bridge.js", [249, 251], "NOT_APPLICABLE", "child kill", NA_SEND)
ov("MC", "12.4", "main.js", [1536, 2821], "NOT_APPLICABLE", "child kill", NA_SEND)
ov("MC", "12.4", "main.js", 2224, "ok", "before-quit, exit code untouched", "marks a clean shutdown for crash recovery; does not call exit or change the code")
ov("MC", "12.4", "scripts/launch-mac.sh", [28, 96], "ok", "EXIT trap, status preserved",
   "cleanup-only EXIT traps armed after the lock is taken; they do not change the script's exit status")
ov("HUD", "12.4", "scripts/update-and-restart.sh", 26, "ok", "ERR trap keeps the failing code", "failed() writes status, cleans up and exits with the original non-zero code")
ov("HUD", "12.4", "scripts/update-and-restart.sh", 27, "accepted", "EXIT trap armed before lock (risk; open PR #12)",
   "trap cleanup EXIT is set before mkdir of the lock, so a second update that finds the lock busy removes the first update's lock on exit. Fixed on open census PR #12 (Nov 28); not duplicated here.")
ov("TSP", "12.4", "tsppredictor/cli.py", 137, "accepted", "Ctrl-C exits 0",
   "tsp serve catches KeyboardInterrupt, shuts the server down and returns normally, so Ctrl-C exits 0. Fine for a foreground local server where Ctrl-C is the documented stop; use exit 130 if a wrapper ever needs to tell it apart. cli.py is under open PRs #8/#10.")

# ------------------------------------------------------------------ 12.5 Lock Recovery
NA_TEMP = "O_EXCL / 'wx' creates a unique temp file for an atomic write; not a lock"
NA_THREAD = "threading lock inside one server process; released when the process dies"
ov("MC", "12.5", "agent-task-ledger.js", 18, "NOT_APPLICABLE", "temp file", NA_TEMP)
ov("MC", "12.5", "local-tool-executor.js", 195, "NOT_APPLICABLE", "temp file", NA_TEMP)
ov("MC", "12.5", "workflow-schedule-store.js", 39, "NOT_APPLICABLE", "temp file", NA_TEMP)
ov("MC", "12.5", "agent-task-ledger.js", [67, 71, 73, 79, 80], "accepted", "mkdir lock, manual recovery",
   "adapter-dispatch lock dir records no pid or time; after a crash it stays until removed by hand. Deliberate (the error says to reconcile before replaying). Recommend writing pid + time inside it and showing them in the error.")
ov("MC", "12.5", "main.js", 2176, "ok", "OS single-instance lock", "Electron's requestSingleInstanceLock is released by the OS when the process exits or crashes")
ov("MC", "12.5", "scripts/launch-mac.sh", [11, 24, 28, 96], "accepted", "mkdir lock in /tmp, recovery=reboot",
   "a crash-left lock skips update/build until /tmp is cleared at reboot; the second-click path still opens the installed app, so launch keeps working. Recommend storing the pid and reclaiming the lock when it is dead.")
ov("NOVA", "12.5", "app/shared/nova-prompt.mjs", 16, "NOT_APPLICABLE", "prompt text", "'IDENTITY LOCK' heading in the persona prompt, not a file lock")
for f in ("asset_register_service.py", "connector_service.py", "document_scan_service.py", "import_service.py", "recovery_addons_service.py", "reextract_queue.py"):
    ov("HUD", "12.5", f"app/backend/app/services/{f}", "*", "NOT_APPLICABLE", "in-process lock", NA_THREAD)
ov("HUD", "12.5", "scripts/update-and-restart.sh", [7, 19, 29], "accepted", "mkdir lock, no stale recovery (risk; open PR #12)",
   "update.lock holds no pid or time; a killed update leaves it and every later update reports 'busy' until it is deleted by hand. Open census PR #12 (Nov 28) adds pid + time and stale-pid recovery; not duplicated here.")

# ------------------------------------------------------------------ 12.6 Outbound Field (privacy class: public / household / personal / sensitive)
LOCAL = "goes to a local service on this Mac (127.0.0.1) only"
NA_GET = "plain GET with no user fields (health check or public download)"
ov("MC", "12.6", "agent-chat-client.js", 6, "ok", "personal -> caller-chosen agent endpoint", "posts the agent turn payload to the URL the caller passes (local runtime); class: personal")
ov("MC", "12.6", "comfyui-client.js", [279, 340, 341, 343], "ok", "personal -> own LAN ComfyUI",
   "workflow prompt text and reference images go to Chris's own ComfyUI worker on the LAN; class: personal")
ov("MC", "12.6", "comfyui-client.js", [349, 353, 354], "ok", "control only -> own LAN ComfyUI", "free/queue-delete/interrupt calls carry no user fields")
ov("MC", "12.6", "nova-lora-bench.js", 358, "ok", "personal -> own LAN ComfyUI", "bench prompt graph to Chris's ComfyUI worker; class: personal")
ov("MC", "12.6", "document-generator.js", [8, 103, 112, 127], "ok", "personal -> local DOCX/PDF file",
   "report text the user asked for, written to a local file; PDF metadata is Title + Author 'Master Chief' only (no user name or path)")
ov("MC", "12.6", "document-reader-adapter.js", 7, "NOT_APPLICABLE", "MIME table", "MIME type map, nothing sent")
ov("MC", "12.6", "document-reader-runtime.js", 102, "accepted", "sensitive -> configured document reader",
   "document pages/images go to the configured reader (Mistral cloud or a local server). Class: sensitive (whole documents); cloud only when Chris picks Mistral.")
for f, ls in [("generative-benchmark.js", 44), ("main.js", [1670, 1722, 1730, 1981, 1993]), ("ollama-evaluator.js", 30), ("ollama-artifact-transport.js", 13),
              ("scripts/run-agent-20-local-smoke.js", 100), ("scripts/deepteam_runner.py", [126, 229])]:
    ov("MC", "12.6", f, ls, "ok", "personal -> local Ollama", LOCAL)
ov("MC", "12.6", "main.js", 1425, "accepted", "personal -> ElevenLabs (cloud)", "reply text sent to ElevenLabs TTS when a key is set; class: personal. Cloud is opt-in by key.")
ov("MC", "12.6", "main.js", [1585, 1606, 1635, 1943, 1964], "accepted", "personal -> cloud chat provider",
   "chat messages go to the provider Chris configures (OpenAI/xAI/etc.) only with a saved key; class: personal. Opt-in by design.")
ov("MC", "12.6", "main.js", 2061, "ok", "personal -> private MCP endpoint", "fetchPrivate with an allow-list check; private/local hosts only")
ov("MC", "12.6", "index-with-states.html", [489, 510], "accepted", "personal -> xAI / GitHub Models (legacy page)",
   "legacy prototype page posts chat messages straight to api.x.ai and models.inference.ai.azure.com with keys from process.env. Recommend deleting the page if unused.")
ov("MC", "12.6", "renderer.js", 101, "ok", "personal -> user-saved JSON", "user-initiated export of chat history to a file the user saves")
for f, ls in [("scripts/enable-controlnet-aux-cpu.ps1", [22, 30]), ("scripts/install-downloaded-sdxl-assets.ps1", [13, 14]), ("scripts/install-juggernaut-xl-v9.ps1", 4),
              ("scripts/install-sdxl-model.ps1", 4), ("scripts/manage-comfyui-worker.ps1", 52), ("scripts/test-master-chief-windows-readiness.ps1", 19)]:
    ov("MC", "12.6", f, ls, "NOT_APPLICABLE", "GET, no fields", NA_GET)
ov("NOVA", "12.6", "app/shared/api.mjs", 84, "accepted", "personal -> OpenAI (cloud)", "chat messages to OPENAI_BASE_URL when configured; class: personal; opt-in by key")
ov("NOVA", "12.6", "app/shared/api.mjs", 112, "ok", "personal -> local LLM", LOCAL)
ov("NOVA", "12.6", "app/shared/api.mjs", 209, "accepted", "personal -> ElevenLabs (cloud)", "reply text to ElevenLabs TTS with the locked voice; class: personal; opt-in by key")
ov("NOVA", "12.6", "app/src/App.tsx", 218, "ok", "personal -> user-saved markdown", "user-initiated session transcript download")
ov("NOVA", "12.6", "app/src/lib/api.ts", "*", "NOT_APPLICABLE", "UI -> own server", "the React UI calling its own local Nova server; nothing leaves the app")
ov("NOVA", "12.6", "connectors/coqui/index.mjs", 24, "ok", "personal -> local Coqui TTS", LOCAL)
ov("NOVA", "12.6", "connectors/lmstudio/index.mjs", 17, "ok", "personal -> local LM Studio", LOCAL)
ov("NOVA", "12.6", "connectors/discord/index.mjs", 26, "accepted", "personal -> Discord webhook (cloud)", "message text posted to a configured Discord webhook; anyone in that channel sees it")
ov("NOVA", "12.6", "connectors/higgsfield/index.mjs", 25, "accepted", "personal -> Higgsfield (cloud)", "generation prompt to Higgsfield when configured")
ov("NOVA", "12.6", "connectors/openai/index.mjs", 22, "accepted", "personal -> OpenAI (cloud)", "prompt to OpenAI when configured")
ov("NOVA", "12.6", "connectors/runway/index.mjs", 25, "accepted", "personal -> Runway (cloud)", "generation prompt to Runway when configured")
ov("NOVA", "12.6", "connectors/hue/index.mjs", 27, "ok", "household -> LAN Hue bridge", "light state only, to the bridge on the LAN")
ov("NOVA", "12.6", "connectors/keylight/index.mjs", 27, "ok", "household -> LAN Key Light", "light state only, to the light on the LAN")
ov("HUD", "12.6", "app/backend/app/api/asset_register.py", [162, 164], "accepted", "personal -> Google Gemini (cloud)",
   "collectible research sends the item name and its photo to Gemini with Google Search; user-triggered per item, only when GEMINI_API_KEY is set. Class: personal (household possessions).")
ov("HUD", "12.6", "app/backend/app/api/recovery.py", [167, 168], "ok", "household -> evidence binder PDF",
   "backup hashes, sizes, override reasons and actors; downloaded by an authenticated user. Class: household-internal.")
ov("HUD", "12.6", "app/backend/app/api/recovery.py", [173, 174], "ok", "household -> recovery card PDF",
   "recovery steps and Keychain entry names only (no secrets). Class: household-internal.")
ov("HUD", "12.6", "app/backend/app/api/system.py", 108, "NOT_APPLICABLE", "GET, no fields", NA_GET)
ov("HUD", "12.6", "app/backend/app/main.py", [177, 193, 196], "NOT_APPLICABLE", "static files", "serves the built SPA files; no user fields")
ov("HUD", "12.6", "app/backend/app/services/asset_register_service.py", 12, "NOT_APPLICABLE", "inbound read", "openpyxl reads an imported workbook; inbound")
ov("HUD", "12.6", "app/backend/app/services/document_financial_extraction_service.py", 59, "NOT_APPLICABLE", "inbound read", "openpyxl reads a document; inbound")
ov("HUD", "12.6", "app/backend/app/services/connector_service.py", 67, "NOT_APPLICABLE", "inbound ICS", "GET of a subscribed calendar feed; inbound")
ov("HUD", "12.6", "app/backend/app/services/connector_service.py", 370, "ok", "personal -> Microsoft To Do",
   "two-way task sync PATCHes task title/status to the user's own Microsoft account; class: personal")
ov("HUD", "12.6", "scripts/Open Decker HUD.command", [57, 115], "NOT_APPLICABLE", "local POST, no fields", "empty POST to the local update endpoints")
ov("HUD", "12.6", "scripts/start_hud.ps1", [6, 50], "NOT_APPLICABLE", "GET, no fields", NA_GET)
for f, ls in [("tsppredictor/connectors/alfred.py", 71), ("tsppredictor/connectors/h15.py", 52), ("tsppredictor/data/ingest_macro.py", [126, 145, 158]),
              ("tsppredictor/data/ingest_tsp.py", [179, 202, 203, 204, 205])]:
    ov("TSP", "12.6", f, ls, "ok", "public -> local CSV cache", "public market/macro data written to the local cache or snapshot")
ov("TSP", "12.6", "tsppredictor/connectors/exports.py", 60, "ok", "public-derived -> Evidence CSV", "scoreboard metrics computed from public prices; no journal fields")
ov("TSP", "12.6", "tsppredictor/connectors/localsend.py", [59, 65], "accepted", "personal -> LAN device (LocalSend)",
   "sends a report file to a LocalSend device; host is checked to be loopback/private LAN, but HTTPS uses verify=False so another LAN device could intercept it")
ov("TSP", "12.6", "tsppredictor/data/ingest_tsp.py", [62, 66], "NOT_APPLICABLE", "GET, no fields", NA_GET)
ov("TSP", "12.6", "tsppredictor/data/release_calendar.py", [146, 165, 167, 168, 301], "NOT_APPLICABLE", "inbound ICS", "BLS schedule URL and ICS parsing; inbound")
ov("TSP", "12.6", "tsppredictor/data/release_calendar.py", 295, "ok", "personal (optional email) -> BLS", "only the optional TSP_CONTACT_EMAIL leaves, in the UA, when Chris sets it")
ov("TSP", "12.6", "tsppredictor/report/static/app.js", 678, "ok", "personal -> user-saved JSON", "user-initiated journal export download")

# ------------------------------------------------------------------ 12.7 Startup-Only Watcher
NA_WD = "request-timeout or integrity watchdog, not a file watcher"
for f in ("main.js", "ollama-artifact-transport.js", "ollama-watchdog.js", "src/providers/watchdog-telemetry.js"):
    ov("MC", "12.7", f, "*", "NOT_APPLICABLE", "timeout watchdog", NA_WD)
ov("NOVA", "12.7", "addons/latency-watch/index.mjs", 1, "NOT_APPLICABLE", "latency meter", "in-memory latency tracker, not a file watcher")
ov("NOVA", "12.7", "app/shared/dispatch.mjs", [72, 78], "accepted", "fs.watch once at startup, non-recursive (risk)",
   "startManifestWatch attaches one non-recursive fs.watch to professional/ and personal/ at server start. New clips in subfolders (stills/, video/, extended/...) do not invalidate the manifest cache, and a top folder created after start is never watched, so new media needs a restart. dispatch.mjs is under open PRs #8/#10; recommend recursive: true (with a non-recursive fallback) after they merge.")
ov("HUD", "12.7", "app/backend/app/api/recovery.py", [103, 104], "NOT_APPLICABLE", "integrity watchdog", NA_WD)
ov("HUD", "12.7", "app/backend/app/services/automation_service.py", "*", "NOT_APPLICABLE", "integrity watchdog", NA_WD)
ov("HUD", "12.7", "app/backend/app/services/build_manifest_service.py", 216, "NOT_APPLICABLE", "integrity watchdog", NA_WD)
ov("HUD", "12.7", "app/backend/app/api/system.py", 101, "NOT_APPLICABLE", "service probe", "LineWatch readiness probe, not a file watcher")
ov("HUD", "12.7", "app/backend/app/services/startup_service.py", [48, 55, 76], "ok", "polling rescan (sees new folders)",
   "document watcher is a polling thread that runs a full rglob rescan of documents/ each pass, so folders added later are picked up; off when document_watch_seconds <= 0")

# ------------------------------------------------------------------ 12.8 Seed and Draw
REC = "seed is chosen (or taken from the user) and recorded with the job parameters / result"
ov("MC", "12.8", "comfyui-client.js", 36, "ok", "random seed when blank; caller records it", "callers pick and record the seed before templating (main.js:984); fallback only for direct use")
ov("MC", "12.8", "commander-nova.js", [42, 43, 62], "ok", "seed recorded in result", REC)
ov("MC", "12.8", "evaluation/agent-capability-20/acceptance.js", 14, "NOT_APPLICABLE", "test cases", "TRIALS is a table of evaluation tasks, not a draw count")
ov("MC", "12.8", "generative-benchmark.js", 44, "accepted", "fixed seed 42, not in report",
   "benchmark uses seed 42 / temperature 0 from source but the saved report records model and suiteHash only. Recommend writing options into the report.")
ov("MC", "12.8", "ollama-evaluator.js", 30, "accepted", "fixed seed 42, not in report", "same as generative-benchmark: fixed in source, not written to the evaluation output")
ov("MC", "12.8", "main.js", [984, 1011, 1136, 1167, 2568], "ok", "seed recorded", REC)
ov("MC", "12.8", "media-auto-lora.js", [553, 569], "ok", "detailer seed in saved workflow", "detailer seed defaults to 0 and is part of the ComfyUI workflow saved in the PNG metadata")
ov("MC", "12.8", "media-auto-plan.js", 61, "NOT_APPLICABLE", "plan placeholder", "seed: null means 'pick at run time'; the run records it")
ov("MC", "12.8", "media-job-ledger.js", 58, "ok", "seed recorded", "job ledger stores the seed")
ov("MC", "12.8", "nova-lora-bench.js", [282, 313, 317, 382], "ok", "seed recorded", "random seed when blank; recorded in the result and file name")
ov("MC", "12.8", "ollama-runtime.js", 34, "ok", "user seed passed through", "passes the user's seed to Ollama when given")
ov("MC", "12.8", "reference-studio-store.js", 53, "ok", "seed stored", "Reference Studio shot stores its seed")
ov("MC", "12.8", "reference-studio.js", [47, 415], "ok", "seed stored", "shot editor reads/keeps the reviewed seed")
ov("MC", "12.8", "renderer.js", [26, 175, 198, 200, 461, 714, 759], "ok", "seed passed / shown / recorded", "UI passes the user seed or a random one that is shown and recorded by the job")
ov("MC", "12.8", "renderer.js", 161, "NOT_APPLICABLE", "label text", "'seed: random' in a plan summary string")
ov("MC", "12.8", "renderer.js", [728, 729], "NOT_APPLICABLE", "range input", "'rng' is a LoRA strength slider element")
for f, ls in [("scripts/comfy-prompt-fidelity.js", 37), ("scripts/live-comfy-acceptance.js", 31), ("scripts/live-detail-controls-readiness.js", 16),
              ("scripts/live-identity-benchmark.js", 25), ("scripts/live-openpose-readiness.js", 24), ("scripts/live-structure-controls-readiness.js", 16),
              ("scripts/media-auto-art-eval.js", 42)]:
    ov("MC", "12.8", f, ls, "ok", "fixed seed in source", "manual script with a fixed seed in versioned source; the job ledger records it too")
ov("MC", "12.8", "scripts/prepare-training-data.js", 7, "ok", "seed recorded in manifest", "passes the split seed; training-data.js writes it to manifest.json")
ov("MC", "12.8", "training-data.js", [12, 16, 65], "ok", "seed recorded in manifest", "train/eval split seed is written to manifest.json")
ov("NOVA", "12.8", "app/shared/chat-tools.mjs", 96, "NOT_APPLICABLE", "deterministic UI pick", "string seed for picking an idle line; nothing to reproduce")
ov("NOVA", "12.8", "app/shared/persona.mjs", 76, "NOT_APPLICABLE", "deterministic UI pick", "text-derived seed for a reply variant; nothing to reproduce")
ov("NOVA", "12.8", "app/shared/video-pool.mjs", [6, 23, 47], "NOT_APPLICABLE", "UI draw", "clip choice and idle delay for the hologram; injectable random(), nothing to reproduce")
ov("NOVA", "12.8", "app/src/hooks/useHologram.ts", 69, "NOT_APPLICABLE", "UI draw", "random still for the hologram")
ov("HUD", "12.8", "app/backend/app/api/system.py", 221, "NOT_APPLICABLE", "DB seeding", "seeds starter database rows, not a random seed")
ov("HUD", "12.8", "app/backend/app/services/seed_service.py", 95, "NOT_APPLICABLE", "DB seeding", "seeds starter database rows, not a random seed")
ov("TSP", "12.8", "tsppredictor/backtest/honesty.py", [17, 18, 33, 35], "fixed", "seed + block now in result",
   "block_bootstrap_excess_cagr returned n_boot but not seed or block, so its 90% interval could not be reproduced from the result. Both are now returned.")
ov("TSP", "12.8", "tsppredictor/backtest/honesty.py", [64, 81], "ok", "trial count is an input", "n_trials is the number of strategies tried (deflated Sharpe input), counted by build.py")
ov("TSP", "12.8", "tsppredictor/build.py", [217, 745, 792, 794], "ok", "trial count is an input", "n_trials passed through from the counted rule/model trials")
ov("TSP", "12.8", "tsppredictor/build.py", 226, "accepted", "n_boot=400 seed=0 not in scoreboard (risk, low)",
   "_compare keeps only excess_cagr/ci90 from the bootstrap, so the published ci90 does not say it came from 400 draws at seed 0. build.py is under open PR #10; pass n_boot/seed/block (now returned by honesty.py) into the row after it merges.")
ov("TSP", "12.8", "tsppredictor/models/ml.py", [52, 73, 180, 212], "accepted", "random_state=0 fixed in source",
   "deterministic model seed in versioned source; not written to the report. Low risk; record it with the model params if the report ever compares runs.")
ov("TSP", "12.8", "tsppredictor/models/regimes.py", [37, 42, 52, 71], "accepted", "seed=0 fixed in source", "GMM regime seed defaults to 0 in source; not written to the report")
ov("TSP", "12.8", "tsppredictor/report/static/app.js", 458, "NOT_APPLICABLE", "id fallback", "Math.random only in a journal id fallback when crypto.randomUUID is missing")
ov("TSP", "12.8", "tsppredictor/studies.py", [392, 398, 404], "accepted", "fan chart n_boot=300 seed=0 not in output (risk, low)",
   "fan_chart output gives percentiles but not the draw count, seed or block. studies.py is under open PR #10; add them to the dict after it merges.")

# ------------------------------------------------------------------ 12.9 Size-as-Sameness
NA_SHAPE = "length/count check on a list, set or schema, not a file-sameness test"
NA_META = "size/mtime shown or recorded as metadata; nothing is skipped because of it"
for f, ls in [("artifact-data-bundle.js", 39), ("canonical-governance-bridge.js", [36, 121, 139, 177, 216]), ("canonical-scorecard-evaluator.js", [193, 294]),
              ("code-symbol-search.js", 14), ("data-lens.js", 63), ("productivity-artifacts.js", 46)]:
    ov("MC", "12.9", f, ls, "NOT_APPLICABLE", "shape check", NA_SHAPE)
for f, ls in [("local-tool-executor.js", 302), ("main.js", [408, 409, 424, 2894]), ("nova-lora-bench.js", 131), ("project-store.js", 37)]:
    ov("MC", "12.9", f, ls, "NOT_APPLICABLE", "metadata", NA_META)
ov("MC", "12.9", "main.js", 403, "NOT_APPLICABLE", "recency filter", "lists recent documents by mtime cutoff; not a sameness test")
SETTLE = "size/mtime only detect a file still being written (settle check); sameness is decided by sha256"
for f, ls in [("asset_register_service.py", [217, 222]), ("document_scan_service.py", [97, 104]), ("import_service.py", [80, 85])]:
    ov("HUD", "12.9", f"app/backend/app/services/{f}", ls, "ok", "hash decides sameness", SETTLE)
ov("HUD", "12.9", "app/backend/app/services/backup_service.py", [331, 438], "NOT_APPLICABLE", "metadata", NA_META)

# ------------------------------------------------------------------ 12.10 Clear-All Action
NA_TMP = "removes a temporary file or folder the same call created"
NA_MEM = "resets in-memory state (cache, parser, queue or UI selection); nothing persisted is lost"
ov("MC", "12.10", "artifact-data-bundle.js", [198, 199], "NOT_APPLICABLE", "temp cleanup", NA_TMP)
ov("MC", "12.10", "local-tool-executor.js", "*", "NOT_APPLICABLE", "string truncate", "truncate() shortens tool output text; not a delete")
ov("MC", "12.10", "long-report.js", 164, "NOT_APPLICABLE", "temp cleanup", NA_TMP)
ov("MC", "12.10", "main.js", [1421, 1471, 1491, 1574], "NOT_APPLICABLE", "temp cleanup", NA_TMP)
ov("MC", "12.10", "scripts/live-comfy-acceptance.js", 60, "NOT_APPLICABLE", "temp cleanup", NA_TMP)
ov("MC", "12.10", "main.js", [2851, 2852, 2856, 2858, 2861, 2864, 2865], "accepted", "privacy purge: confirm + logged, no reason, no undo (risk)",
   "clear-private-history wipes conversations, the RAG index and (Clear All) every unsaved generated image/video with rmSync. It asks first (renderer confirm) and recordPrivacyClear logs it, but stores no reason and cannot be undone. No undo is right for chats; for media files, recommend moving them to the macOS Trash (shell.trashItem) so an accidental Clear All is recoverable. main.js is under open PRs.")
ov("MC", "12.10", "renderer.js", [58, 75, 90, 91], "accepted", "privacy purge: confirm, no undo",
   "Clear Chat / Clear All buttons show an explicit confirm() describing exactly what is deleted, then call clear-private-history (see main.js).")
ov("MC", "12.10", "renderer.js", 66, "ok", "preferences restored", "localStorage.clear() is followed by restorePrivatePreferences, so settings survive")
ov("MC", "12.10", "media-body-builder.js", [695, 776, 922, 945], "NOT_APPLICABLE", "form reset", "clears unsaved body-builder selections in the form; nothing stored")
ov("MC", "12.10", "p0-evaluation.js", 18, "NOT_APPLICABLE", "text", "rubric text 'preserves saved projects on clear'")
ov("MC", "12.10", "pocket-command-relay.js", 21, "NOT_APPLICABLE", "session reset", "zeroes and drops in-memory pairing images/tasks when a pairing expires; intended")
ov("MC", "12.10", "reference-studio.js", [338, 378], "NOT_APPLICABLE", "UI selection", NA_MEM)
ov("MC", "12.10", "streaming-tool-parser.js", 45, "NOT_APPLICABLE", "parser state", NA_MEM)
ov("MC", "12.10", "scripts/launch-mac.sh", [96, 105, 112, 116], "NOT_APPLICABLE", "build/bundle swap", "removes the staging dir and the previous app bundle during an update; no user data")
ov("NOVA", "12.10", "addons/tts-cache-manager/index.mjs", [6, 7, 8], "NOT_APPLICABLE", "single-key purge", "purges one cache key; audio is regenerable")
ov("NOVA", "12.10", "app/shared/extra-routes.mjs", [258, 261], "NOT_APPLICABLE", "single-key purge", "purges one cache key; audio is regenerable")
ov("NOVA", "12.10", "app/shared/tts-cache.mjs", 31, "NOT_APPLICABLE", "single-key purge", "purges one cache key; audio is regenerable")
ov("NOVA", "12.10", "app/shared/tts-cache.mjs", 43, "NOT_APPLICABLE", "reset", NA_MEM)
ov("NOVA", "12.10", "app/shared/chat-tools.mjs", 79, "NOT_APPLICABLE", "reset", NA_MEM)
ov("NOVA", "12.10", "app/shared/inflight.mjs", 26, "NOT_APPLICABLE", "reset", NA_MEM)
ov("NOVA", "12.10", "app/src/components/ChatPanel.tsx", 45, "accepted", "clear log: no confirm, no undo",
   "'clear log' empties the chat history in one click with no confirm and no undo. ChatPanel.tsx is under open PRs #8/#10; recommend a confirm or a short undo toast after they merge.")
ov("HUD", "12.10", "app/backend/app/api/documents.py", 36, "ok", "queue cleared after full pass", "re-extract queue cleared because a full extraction pass just covered every document")
ov("HUD", "12.10", "app/backend/app/services/automation_service.py", 657, "ok", "queue cleared after full pass", "same: full extraction pass covered the queued documents")
ov("HUD", "12.10", "app/backend/app/services/startup_service.py", 30, "ok", "queue cleared after full pass", "same: full extraction pass at startup")
ov("HUD", "12.10", "app/backend/app/services/reextract_queue.py", [35, 40], "ok", "in-memory queue", "the queue itself; callers clear it only after a full pass")
ov("HUD", "12.10", "app/backend/app/services/document_financial_extraction_service.py", 574, "NOT_APPLICABLE", "re-extract replace",
   "replaces the extracted line items of one paycheck from its own source document")
ov("HUD", "12.10", "app/backend/app/services/scheduler.py", 55, "NOT_APPLICABLE", "thread event", "threading.Event.clear(), not a delete")
ov("HUD", "12.10", "app/backend/app/services/startup_service.py", 82, "NOT_APPLICABLE", "thread event", "threading.Event.clear(), not a delete")
ov("HUD", "12.10", "app/backend/app/api/tsp.py", 186, "fixed", "replace-all now audits old + new",
   "PUT allocations bulk-deleted every allocation and the audit row kept no values, so a mistaken replace could not be undone. The audit row now stores the previous and new sets. The endpoint also 422'd on every JSON call (bare 'list' read as a File field); now a typed JSON array.")
ov("TSP", "12.10", "tsppredictor/backtest/walkforward.py", [1, 5, 46, 48], "NOT_APPLICABLE", "purged CV term", "'purge' is the purged cross-validation method")
ov("TSP", "12.10", "tsppredictor/build.py", [827, 838], "NOT_APPLICABLE", "purged CV term", "'purged' in report text")
ov("TSP", "12.10", "tsppredictor/models/ensemble.py", [4, 36, 114], "NOT_APPLICABLE", "purged CV term", "'purged' in docstrings")
ov("TSP", "12.10", "tsppredictor/data/ingest_tsp.py", [190, 259], "NOT_APPLICABLE", "staging cleanup", "removes the download staging folder after promote or failure")
ov("TSP", "12.10", "tsppredictor/report/static/app.js", 53, "NOT_APPLICABLE", "chart redraw", "Plotly.purge clears a chart before redraw")


def classify(repo, s, _rr=None):
    short = SHORT[repo]
    key = (short, s["census"], s["file"])
    hit = OV.get(key + (s["line"],)) or OV.get(key + ("*",))
    if hit:
        return hit
    return ("UNREVIEWED", "", "")
