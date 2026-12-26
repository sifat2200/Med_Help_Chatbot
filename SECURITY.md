# Security and privacy

MedHelp is an educational/research project. **It is not certified or assessed against HIPAA, GDPR, Bangladeshi data-protection law, or any
medical-device regulation, and must not be described as compliant.** Do not deploy it to real patients without an independent
security, privacy, legal and clinical review.

## Reporting a vulnerability
Contact the maintainer privately (LinkedIn profile in the README) instead of opening a public issue. Please do not include real health data.

## Past incident: exposed key (resolved)
An early version of `research/trials.ipynb` contained a Pinecone API key, and that version is still in the Git history. The maintainer has
since deleted the key in Pinecone. Keys are now read only from the environment or a git-ignored `.env` file.

## Data handling

| Data | Where it goes | Retention |
|---|---|---|
| User message & assistant reply | RAM of the app process only (`src/memory.py`), keyed by a random session id | Last `MEMORY_MAX_TURNS` turns, deleted after `MEMORY_TTL_SECONDS` idle (default 30 min), on "Clear chat", or on restart. `MEMORY_BACKEND=none` disables it entirely. |
| Query text sent to Pinecone | The *embedding vector* of the (follow-up-expanded) query is sent; the text is not stored by the app | Pinecone stores only your indexed documents; queries are not written to the index |
| Logs | stdout (JSON) | Contains **lengths, a 10-char hash tag, status, timings, categories**. Never the message, the answer, retrieved text, keys or exception messages. A redaction filter additionally masks key-like strings, e-mails and phone-like numbers. |
| Cookies | One cookie `medhelp_sid` (random 128-bit id; `HttpOnly`, `SameSite=Lax`, `Secure` when `SECURE_COOKIES=true`) | Session lifetime = memory TTL |
| Knowledge-base PDFs | Added offline by the operator; `store_index.py` checks extension, size and `%PDF` header and skips anything else | n/a |
| **Prescription photos** (`POST /api/prescription/scan`) | Read into RAM, validated, OCR'd by a **local** Tesseract process, then dropped. Not written to disk, not logged, not sent to any third party. Metadata (EXIF/GPS) is discarded when the image is decoded into a fresh buffer | Lifetime of the request only |
| Recognised text and medicine names | Only the proposed medicine **names** are returned to the same browser. Raw OCR text is never returned or logged. Confirmed names are sent back by the browser, looked up in the knowledge base, and not stored | Lifetime of the request only |

A prescription photo normally contains a patient's name, age and diagnosis, so it is personal health information. The UI asks users to cover
names and phone numbers first. Even so, **the web server process does see the whole photo**: if you deploy this where other people can reach it, your
legal/privacy obligations for that data are your responsibility (see the checklist below). This project has had no privacy or compliance assessment.

Users are told not to enter personal details. Conversations are not linked to accounts: there is **no authentication or user database**, so
there is nothing to authorise per user. If you add accounts, you must add authentication, per-user authorisation of history, and a retention policy.

## Controls implemented
* **Secrets** only from environment / `.env` (git-ignored); `.env.example` has no values; Docker image does not contain `.env`.
* **Flask debug off by default** (the original ran `debug=True` on `0.0.0.0`, which allows remote code execution); host defaults to `127.0.0.1`.
* **XSS**: the browser client never assigns HTML (`textContent` only; enforced by a test); strict CSP `default-src 'self'`; no CDN scripts.
* **CSRF**: state-changing JSON endpoints require `Content-Type: application/json` (cross-site forms cannot send it) and the cookie is `SameSite=Lax`. The legacy form endpoint `/get` relies on `SameSite=Lax` only. `/api/prescription/scan` takes `multipart/form-data`, which a cross-site form *can* send; it changes no state and its response is unreadable cross-origin, so the only abuse is spending OCR compute, which the stricter rate limit and 2-job cap bound.
* **Headers**: `X-Content-Type-Options`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`, `Permissions-Policy`, `Cache-Control: no-store` on API routes, HSTS when `SECURE_COOKIES=true`.
* **Abuse**: per-IP rate limit (in-memory, per process), 16 KB request cap, 1000-character message cap.
* **Prompt injection**: input screening, retrieved passages screened and delimited as untrusted data, delimiter look-alikes stripped, output validation (dosage/diagnosis/stop-medication/prompt-leak/unsupported URLs). *These are heuristics; a determined attacker can probably bypass them.* The model has no tools or network access, so the blast radius is limited to the text it returns.
* **Image uploads** (only `/api/prescription/scan` accepts a large body): 5 MB cap (`MAX_IMAGE_BYTES`, enforced while the request is read), JPEG/PNG/WebP only (magic bytes *and* decoder format must agree), pixel cap checked from the header before decoding (decompression-bomb guard), animated images refused, minimum size, separate stricter rate limit (6/min/IP), at most 2 OCR jobs at once (others get "busy"), OCR timeout, filename ignored. Chat routes keep the 16 KB cap. Covered by tests in `tests/test_prescription.py`.
* **Prescription-reader scope limits**: it only proposes medicine *names*, which the user must confirm; looked-up text is quoted from the knowledge base (no model generation), has sentences with doses/schedules removed, is screened for injected instructions, and passages that never mention the medicine are not shown. It does not judge a prescription, report doses, or check interactions.
* **Errors**: clients get generic JSON; exception *types* only are logged.
* **`/metrics`** is disabled unless `METRICS_TOKEN` is set and is bearer-protected. `/health` exposes only booleans/counts.
* **Container**: non-root user, `no-new-privileges`, all capabilities dropped, read-only root filesystem, port bound to localhost by default.

## Deployment security requirements (checklist)
- [ ] Terminate **HTTPS** at a reverse proxy (`docker compose --profile https up` adds Caddy with automatic certificates); set `SECURE_COOKIES=true`, `TRUST_PROXY=true` (only behind exactly one trusted proxy, otherwise clients can spoof their IP and bypass the rate limit).
- [ ] Rotate the Pinecone key; use a key scoped to this project; never reuse it elsewhere.
- [ ] Keep `FLASK_DEBUG=false`; do not expose port 8080 directly.
- [ ] Set `METRICS_TOKEN` only if you need `/metrics`, and restrict it at the proxy.
- [ ] Rate limit is per process and in memory; add proxy-level limiting for real exposure.
- [ ] Use one worker (the image does). History is in-process: multiple workers would each have separate memory.
- [ ] Pin and update dependencies (`ctransformers 0.2.27` and `langchain 0.2.3` are old; scan with `pip-audit`).
- [ ] Review the knowledge-base PDFs for copyright and for any personal data before indexing.
- [ ] Obtain legal advice for your jurisdiction (including Bangladesh) before processing real health information.

## Known risks (not solved)
* The 7B model can still produce wrong or unsafe medical statements that pass the heuristic validators.
* Emergency/refusal detection is regex-based: it will miss unusual phrasings (including other languages, e.g. Bangla) and will occasionally over-trigger.
* **OCR errors can change a medicine's name.** Tesseract is unreliable on handwriting, blur and unusual layouts. Mitigations (user confirmation step, "uncertain" flag, nothing pre-selected unless an exact lexicon match, look-alike names never guessed) reduce but do not remove the risk that a user ticks a wrong name. See `docs/EVALUATION_REPORT.md` for measured behaviour on synthetic images only.
* Look-alike/sound-alike medicine names are exactly where misreading is most harmful; the built-in list is a recognition aid, not a drug database.
* Uploaded images are decoded by Pillow and OpenCV; keep both updated, as image libraries regularly have vulnerabilities (run `pip-audit`).
* In-memory sessions are lost on restart and not shared across workers.
* No authentication: anyone who can reach the server can use it and consume its compute.
