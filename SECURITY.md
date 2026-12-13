# Security Policy

## Supported versions

| Version | Support |
|---------|---------|
| 0.1.x   | active development |

## Reporting a vulnerability

Please do **not** open a public issue for security problems. Use GitHub's
"Report a vulnerability" (Security → Advisories) or contact the maintainers
directly. You will get an acknowledgement within 5 business days.

## Scope and guarantees

* No secrets, credentials or API keys are stored in the repository. The
  `.env.example` file documents only placeholder values.
* Uploads are validated (extension allowlist, size cap, magic-byte sniffing)
  and stored under generated names; user input never forms filesystem paths.
* The API performs input validation through typed Pydantic schemas and maps
  domain errors to precise HTTP status codes.
* Database credentials belong in `HUMANSENSE_DATABASE__URL` (environment),
  never in `config/*.yaml` committed to git.
* Logs never intentionally contain credentials; model and stream logs carry
  no personal identifiers (the system has no identity data by design).

## Design-level privacy commitments

* No facial recognition, no identity re-identification, no biometric
  database. Track ids are temporary, session-scoped integers.
* Snapshots are configurable and retention-limited
  (`storage.snapshot_retention_hours`).
* Anomaly outputs are neutral statistical signals and are never presented
  as judgments about individuals.
