# MOVIN AI Security & Safety Architecture (`SECURITY.md`)

MOVIN AI treats safety, sandboxing, and legal/ethical compliance as first-class C++ engineering boundaries (`security/`, `tools/`, `crawler/`, Milestone 13–14).

---

## 1. Agentic Tool Execution Controls (`security/permissions.*`, `tools/code_search.*`)

- **No Unrestricted Shell Access:** The language model never invokes `system()` or raw arbitrary shell strings.
- **Canonical Workspace Sandbox (`WorkspaceSandbox`):** Resolves all paths via `std::filesystem::weakly_canonical`, blocking `..` traversal, null bytes, and symlinks resolving outside the workspace root.
- **Read-Before-Edit & Staleness Verification (`SurgicalEditor`):** Rejects edits to files not yet read in the session, verifies the file's FNV-1a hash has not changed on disk since the last read, requires unique `old_text` anchors, and writes atomically via temporary file + rename.
- **Persistent Granular Permissions (`PermissionEngine`, `.movin/settings.local.json`):** Evaluates `deny > ask > allow` rules (with wildcard prefix matching) and defaults unmatched operations to `RequireApproval`.
- **Deterministic Lifecycle Hooks (`HookManager`):** Executes programmatic `PreToolUse`, `PostToolUse`, and `Stop` checks outside model control (e.g., blocking task completion until `ctest` passes).
- **Immutable Audit Logging:** Permission decisions, sandbox rejections, and surgical edits are recorded via `core::Logger`.

---

## 2. Web Crawler & Documentation Ingestion Ethics (Milestone 13)

- **Strict `robots.txt` Compliance:** Parse and obey `Disallow` and `Crawl-delay` directives before fetching any URL.
- **Rate Limiting & Identity:** Per-host token-bucket throttling and honest `User-Agent` identification.
- **Source Attribution & Separation:** Retrieved passages carry URL/file provenance metadata and are separated from learned model weights so the model cites retrieved sources rather than fabricating citations.

---

## 3. Code & Runtime Security Hygiene

- All C++ code compiles with `-Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion`.
- Untrusted inputs (configs, corpora, crawled HTML, tool arguments) are bounds-checked and tested under AddressSanitizer (`ASan`) and UndefinedBehaviorSanitizer (`UBSan`).
- No hardcoded secrets, API keys, or external telemetry endpoints exist anywhere in the codebase.
