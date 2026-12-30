# Internal AI Security, POPIA Compliance & Operational Policy

**Document ID:** POL-SEC-AI-2026-01
**Classification:** Internal Only (`access_level = internal`)
**Owner:** Information Security & Data Governance Office
**Effective Date:** 2026-01-15
**Review Cycle:** Semi-Annual

---

## Section 1: Purpose and Scope

This policy establishes mandatory security guardrails for all employees, contractors, and automated engineering services interacting with Large Language Models (LLMs), Retrieval-Augmented Generation (RAG) pipelines, and internal policy knowledge bases at the organization. It aligns internal operational controls with the **Protection of Personal Information Act, 2013 (POPIA, Act No. 4 of 2013)** and the **Basic Conditions of Employment Act, 1997 (BCEA, Act No. 75 of 1997)**.

Unauthorized disclosure of this document or its operational thresholds to external parties (`access_level = public`) is strictly prohibited.

---

## Section 2: Generative AI Usage Guardrails

### Section 2.1: Approved Endpoints and Data Boundaries
All production and staging AI workloads must route exclusively through approved OpenAI-compatible endpoints governed by organizational API keys or the corporate AI Gateway. Shadow AI usage (pasting internal source code, HR records, or customer transcripts into unapproved consumer web interfaces) is prohibited.

### Section 2.2: Prohibited Prompt Inputs
Personnel and backend pipelines must NEVER transmit the following data classes to third-party foundation model providers without an approved Data Processing Agreement (DPA) and explicit zero-data-retention (ZDR) configuration:
- Unredacted South African ID numbers, passport numbers, or biometric templates.
- Special Personal Information as defined under POPIA Section 26 (health, trade union membership, criminal behavior, or financial account credentials).
- Production database connection strings, Supabase `service_role` keys, or cloud IAM private keys.
- Unreleased M&A negotiations, legal privilege memoranda, or disciplinary HR case files.

### Section 2.3: Grounding and Hallucination Controls
Customer-facing and compliance RAG assistants must operate at `temperature <= 0.2`, cite exact statutory section references (`Section`, `Chapter`, or `Policy ID`), and refuse to fabricate legal advice when retrieved context scores fall below the configured relevance threshold.

---

## Section 3: POPIA PII Handling and Cross-Border Transfers

### Section 3.1: PII Minimization and Masking
Before indexing any internal document into the vector store, ingestion pipelines must verify data classification (`public` vs `internal`) and strip direct personal identifiers (names, phone numbers, email addresses, ID numbers) unless retention is legally justified and approved by the Information Officer.

### Section 3.2: Cross-Border Inference Transfers (POPIA Section 72 Alignment)
Sending prompts containing personal information to model inference endpoints hosted outside the Republic of South Africa constitutes a transborder information flow under POPIA Section 72. Such transfers are permitted ONLY when:
1. The model provider executes binding Standard Contractual Clauses (SCCs) or equivalent privacy safeguards enforcing zero training on customer prompts; and
2. The Information Officer maintains a signed Transfer Impact Assessment (TIA) in the compliance register.

### Section 3.3: Data Subject Access and Deletion Requests
Any Data Subject Access Request (DSAR) or erasure request affecting indexed embeddings must be fulfilled within **15 business days** by deleting both the parent `documents` record and all cascaded `document_chunks` embeddings, followed by an audit log verification entry.

---

## Section 4: Security Incident Escalation SLAs

All suspected AI data leaks, RBAC authorization bypasses (such as internal chunks appearing in public search responses), prompt-injection exploits, or compromised credentials must be reported immediately to the Security Operations Center (`soc-internal@company.example`) and the Information Officer.

| Severity Tier | Examples | Internal Triage SLA | Executive & Information Officer Notification | Containment Target |
| :--- | :--- | :--- | :--- | :--- |
| **Severity 1 (Critical / P1)** | Active RBAC leakage of `internal` documents to `public` callers; exposed production `service_role` or LLM API key; confirmed POPIA PII exfiltration | **15 minutes** | **1 hour** | **4 hours** |
| **Severity 2 (High / P2)** | Unauthorized shadow AI upload of confidential non-PII policy data; repeated prompt-injection extraction attempt | **1 hour** | **4 hours** | **24 hours** |
| **Severity 3 (Medium / P3)** | Missing audit logs on staging RAG endpoint; expired key rotation warning > 7 days overdue | **4 business hours** | **24 hours** | **5 business days** |
| **Severity 4 (Low / P4)** | Minor documentation drift or non-exploitable retrieval misconfiguration in local dev | **2 business days** | Weekly security digest | **15 business days** |

For any Severity 1 incident involving suspected unauthorized access to personal information, the Information Officer must prepare the statutory **POPIA Section 22** security compromise notification for the Information Regulator and affected data subjects as soon as reasonably possible (internal target: within **72 hours** of confirmation).

---

## Section 5: API Key Rotation and Credential Hygiene

### Section 5.1: Mandatory Rotation Cadence
All service credentials used by RAG ingestion, embedding, and inference pipelines are subject to strict maximum lifetimes:
- **LLM & Embedding Provider API Keys (`LLM_API_KEY`)**: Rotate every **90 calendar days** (or within **1 hour** upon suspected exposure).
- **Supabase `service_role` / Secret Keys**: Rotate every **90 calendar days** using dual-key overlap windows so running services experience zero downtime.
- **CI/CD Ephemeral Tokens & OIDC Credentials**: Short-lived (maximum **1 hour** TTL); static long-lived secrets in GitHub Actions are prohibited where OIDC is supported.

### Section 5.2: Storage and Repository Controls
- Secrets must NEVER be committed to Git repositories, embedded in Docker images, or logged in application tracebacks.
- Local development uses gitignored `.env` files hydrated from the corporate secret manager; repositories may commit only placeholder `.env.example` templates.
- Automated pre-commit and CI secret scanning must block any pull request containing high-entropy provider key prefixes (`AIza`, `sk-`, `sb_secret_`, `eyJ`).

### Section 5.3: Emergency Revocation Protocol
If an API key is accidentally committed or exposed in logs:
1. Revoke the compromised key at the provider console within **15 minutes** (do not wait for git history rewrite before revoking).
2. Issue a replacement key, update secret stores, and redeploy affected services.
3. Open a Severity 1 incident ticket and audit provider usage logs for unauthorized requests during the exposure window.
