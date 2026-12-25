# Security Policy

## Reporting a vulnerability

Please report suspected vulnerabilities privately to the repository owner
(GitHub: Hemansh2633B) — open a private vulnerability report via GitHub
Security Advisories if available, or contact a maintainer directly. Do not
open a public issue with exploitation details.

Include: affected component/version, reproduction steps, and impact
(especially anything touching scientific data integrity, artifact loading,
or access control).

By default Enzyme-X runs in local single-user mode without authentication.
For any network-accessible deployment, configure `ENZYME_X_API_KEYS_JSON`,
restrict CORS (`ENZYME_X_CORS_ORIGINS`), and review
`docs/production/security-audit.md`.

## Scope notes

- Model artifacts are pickle files verified by SHA-256 before loading;
  checksum mismatches are hard failures.
- Uploaded evidence files are size-capped and never executed.
- External retrieval is SSRF-guarded (private/loopback targets denied by
  default).
