# Run an authorized OSINT self-audit

Use the OSINT provider to discover public account URLs associated with your
username, review the report, and scan those URLs for sensitive patterns.

## Prerequisites

- Complete the [OSINT setup](setup.md).
- Confirm the username and scope of the authorized audit.
- Use a caller that can invoke the [registered tools](../../reference/osint/tools.md#commands).

## Procedure

Request the following tool invocations in order:

```text
osint.profile_person myusername
osint.status myusername
osint.report myusername --export my_audit.json
osint.scan_secrets myusername
osint.show_secrets myusername --severity high
```

Wait for the background result before requesting downstream work. Alternatively,
`sherlock myusername --async` starts an asynchronous sweep. A report or secrets
request on a cache miss may initiate new network discovery instead of waiting
for an existing job. `--no-cache` disables **both reads and writes** for that
profile job; its later report/secrets request can therefore scan again.

## Review the result

Inspect the returned account URLs manually before attributing them to an
individual. Review each scanner entry's status and findings. A blocked or
failed request can have zero findings. Consult the
[sensitive scanner reference](../../reference/osint/scanner.md) for severity,
redaction, and storage behavior.
