# Security and Authentication

## Authentication & Role-Based Access Control (RBAC)

- Passwords are hashed with **bcrypt** (never stored in plaintext).
- Sessions issue signed **JWT Bearer tokens** (`HS256`, configurable expiry via `JWT_EXPIRE_MINUTES`).
- Two roles:
  - `admin`: Can create/toggle/delete ontology rules, edit the Text-to-SQL metadata catalog, ingest custom documents, and trigger dataset re-seeding.
  - `viewer`: Can inspect authenticated profile details and run read-only `/query` and `/verify` demo requests.
- Self-registration (`POST /auth/register`) always assigns the `viewer` role.

## Text-to-SQL Guardrails

Every SQL statement passes through four independent protections before reaching YugabyteDB/SQLite:

1. **Single-Statement & Comment Rejection:** Blocks `;` chaining and `--` / `/* */` comments.
2. **Read-Only Allowlist:** Only `SELECT` and `WITH` statements pass; DDL/DML keywords (`DROP`, `DELETE`, `UPDATE`, `INSERT`, `ALTER`, `TRUNCATE`, `CREATE`, `GRANT`, `REVOKE`, `PRAGMA`, `ATTACH`, `COPY`, `EXEC`) are rejected immediately.
3. **Metadata Catalog Validation:** Every table in `FROM`/`JOIN` and every referenced column must exist in `metadata_catalog.allowed_columns` and must NOT appear in `metadata_catalog.sensitive_columns`.
4. **Database Enforcement & Row Cap:** Executes inside `SET TRANSACTION READ ONLY` (on YugabyteDB/PostgreSQL) with an automatic `LIMIT 50`.

## Secrets Handling

- `.env`, `RELEASE_SECRETS.env`, and `docs/private/` are excluded by `.gitignore`.
- Never commit API keys, JWT secrets, database passwords, or registry tokens.
- Before deploying publicly, replace `JWT_SECRET_KEY`, `ADMIN_PASSWORD`, `VIEWER_PASSWORD`, `MINIO_SECRET_KEY`, and `LANGFUSE_NEXTAUTH_SECRET` with strong random values generated via a password manager or secret vault.
