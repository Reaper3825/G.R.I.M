# OSINT tools

Use only for authorized self-audits. Requests
leave the machine; results are leads for manual review, not proof of identity.

## Commands

[The OSINT manifest](../../../plugins/osint_plugin/osint_plugin.tools.json) exposes seven
tools, with raw-text arguments rather than JSON parameter objects:

| Tool | Arguments | Behavior |
|---|---|---|
| `osint.profile_person` | `<username> [--no-cache] [--verbose]` | Starts a background discovery job when the bridge is present |
| `osint.sherlock_sweep` | `<username> [--async]` | Waits for discovery unless `--async` is supplied |
| `osint.report` | `<username> [--export <file>]` | Obtains an audit/cache report, formats it, optionally exports raw JSON |
| `osint.status` | `[username]` | Lists jobs or reads and consumes a named completed result |
| `osint.clear_cache` | none | Removes the OSINT cache directory, including sensitive logs |
| `osint.scan_secrets` | `<username>` | Obtains discovery results and scans found URLs for sensitive patterns |
| `osint.show_secrets` | `<username> [--severity critical\|high\|medium\|low\|all]` | Reads existing JSONL with a minimum-severity filter |

The table uses qualified registry IDs. The manifest preserves the former
unqualified names as aliases, plus `sherlock` for `osint.sherlock_sweep` and
`osint` for `osint.report`.
There is no `profile_self` registration. Six descriptors carry confirmation metadata;
only `osint.show_secrets` is informational. Status can consume state.
The source marks these tools `ToolUsage::Ignore`; registration does not
promise normal model-catalog selection or literal console dispatch.

[handleCommand](../../../commands/commands_core.cpp#L39) sends typed text to the
model. Natural-language requests such as "audit my username" or "scan my profiles
for exposed secrets" are requests, not guaranteed direct handler invocations.
Legacy NLP rules do not create registrations.

Flags are handler-specific. Discovery/report parsers split on whitespace;
`--export` reads one path token and does not implement shell-style quoting.
`osint.status` and `osint.scan_secrets` use the complete supplied
username string, whereas report/show-secrets parse its first token. Supply a
consistent trusted single-token username, without path or shell syntax:
the provider validates filename-safe targets and executes child argument vectors
without a shell. Unknown flags are not comprehensively rejected.
`--verbose` sets a config field but the current collector does not consume it.

## Authorized workflow

See [Run an OSINT self-audit](../../how-to/osint/self-audit.md) for the
procedure.

## Jobs and lifecycle

[cmdProfilePerson / cmdSherlockSweep](../../../plugins/osint_plugin/commands_osint.cpp#L53)
run discovery with `std::async`. Profile always starts in the background;
synchronous sweep uses a worker but waits before returning.

[cmdOsintStatus](../../../plugins/osint_plugin/commands_osint.cpp#L337) reports running elapsed
seconds or complete state, not incremental per-site progress. Empty arguments
list retained jobs without consuming them. A named successful or failed
completed job is removed after its result is returned. A missing job is a
successful informational response, not proof of an audit.

Async sweep avoids starting another running job for the same username; profile
does not have that duplicate guard and can replace the visible status entry.
All jobs remain retained for
[shutdown joining](../../../plugins/osint_plugin/commands_osint.cpp#L649), including overwritten
entries. There is no registered cancellation tool. Cache clearing does not stop
jobs. Storage operations are serialized, so clearing waits for an active
storage operation. A queued job can populate the cache afterward. Shutdown
signals cancellation before joining jobs. Joining and cleanup can swallow
exceptions.

## Reports and cache

[runSelfAudit](../../../plugins/osint_plugin/osit.cpp#L224) calls
[the Sherlock bridge](../../../plugins/osint_plugin/python/osit_bridge.py#L73) on a cache miss.
The bridge parses only `[+] Platform: URL` found lines; it assigns status
`Claimed`, synthetic HTTP `"200"`, and zero response time. The C++ `totalChecked`
counts those parsed entries, not all platforms attempted. Displayed "success
rate" is consequently not detection accuracy or measured coverage. A nonzero
Sherlock exit code is logged but not always propagated by the bridge, so empty
or partial output can appear successful.

[cmdProfilePerson](../../../plugins/osint_plugin/commands_osint.cpp#L93) returns successful,
**unverified URL suggestions** when the bridge is absent. This is not a Sherlock
scan. Availability detection checks bridge/layout presence, not a runnable
installation; see [setup](../../how-to/osint/setup.md#prerequisites).

[cmdOsintReport](../../../plugins/osint_plugin/commands_osint.cpp#L297) uses a footprint count
heuristic: HIGH for **more than 10** found entries, MODERATE for **more than 5**,
otherwise LOW. These labels are not security/privacy ratings. Its JSON export
writes `report.rawJson`, not the wrapper stored in cache; ordinary stream
failures are not reliably checked, and the overall result can remain successful
even if export fails. Verify the intended file independently.

[Cache functions](../../../plugins/osint_plugin/osit.cpp#L132) use
`cache\osint\<username>.json` under the absolute working
directory captured when the provider initializes.
Expiry is checked only on lookup: the hour-truncated age must be **greater than
24 hours**. There is no exact scheduled TTL. Loaded reports receive a new host
timestamp, so "Generated" need not be the original scan time. Cache read/write/
delete failures can be swallowed; verify effects on disk. The wrapper stores
`rawJson`, counts, and findings. Clearing the directory also removes
`sensitive_<username>.jsonl`; it is not merely a discovery-cache reset.

## Review and presentation

Reports list privacy practices: review unused accounts/settings, use unique
passwords and 2FA, separate public/private emails, and monitor breaches.
HaveIBeenPwned, Holehe, and Social-Analyzer are referenced recommendations, not
implemented integrations in this collector.

[Sensitive scanning](scanner.md#sensitive-scanning) owns detector, severity,
storage, and redaction details. `osint.show_secrets --severity high` means
**score ≥7**, including critical findings; medium is ≥5, critical ≥9, low/all
≥0. Values are lowercase; an unrecognized value retains threshold zero.
Missing logs and skipped malformed JSONL can produce successful empty displays.

Use [OSINT panel](../ui/osint-panel.md) for presentation and
[generic panel operations](../ui/panel-operations.md) for UI ownership.
No fixed scan duration, site count, response accuracy, export success, or
UI performance guarantee is established.
