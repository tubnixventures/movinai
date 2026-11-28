# MOVIN AI Security & Safety Architecture (`SECURITY.md`)

MOVIN AI treats safety, sandboxing, and legal/ethical compliance as first-class C++ engineering boundaries (`security/`, `tools/`, `crawler/`, Milestone 13–14).

---

## 1. Agentic Tool Execution Controls (Milestone 14)

- **No Unrestricted Shell Access:** The language model never invokes `system()` or raw arbitrary shell strings.
- **Permission-Controlled C++ Tool Modules:** Every tool (`read_file`, `search_code`, `write_patch`, `run_build`, `run_tests`, `git_status`, `git_diff`) is an explicit C++ module with:
  1. Strict JSON input schema validation.
  2. Workspace root path canonicalization (preventing `..` path traversal or symlink escapes).
  3. Bounded execution timeouts, stdout/stderr byte caps, and max recursion/file-count limits.
- **Human-in-the-Loop Approval Gate:**
  - Read-only inspection tools can be pre-authorized for the active project directory.
  - Any state-mutating, irreversible, or external operation (file writes/deletes, `git commit`/`push`, package installs, network calls) pauses for explicit human approval.
- **Immutable Audit Logging:** Every tool request, approval decision, execution duration, exit status, and modified file path is recorded via `core::Logger`.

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
