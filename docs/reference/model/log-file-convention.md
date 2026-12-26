# Training log attribution

Training observations are associated with a specific log file and the run that
produced it. This convention applies to training investigations and diagnostic
reports.

| Field | Meaning |
|---|---|
| Log filename | Exact filename or path of the source log |
| Observation timestamp | Timestamp from the cited entry |
| Run identity | Start time and known model artifact and configuration |
| Run status | Current or historical, relative to the investigation |
| Evidence | Exact relevant log entry or a reproducible count |

The conventional log directory is
`resources/models/GRIM-text/training/logs/`. File modification time helps locate
recent candidates but does not establish which model or process produced a log.
A convenience copy or link such as `current_run.log` must be resolved to its
actual source before citing observations.

An investigation's current-run section identifies the log under analysis.
Measurements from preceding runs retain their original timestamps and are
identified separately.

See [Identify and inspect a training log](../../how-to/model/identify-training-log.md)
for discovery and comparison commands.
