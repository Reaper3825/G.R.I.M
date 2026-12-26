# OSINT documentation

The OSINT provider discovers public account URLs and reviews them for sensitive
patterns during authorized self-audits. The results provide leads for manual
review.

## How-to guides

- [Set up OSINT](../how-to/osint/setup.md)
- [Run an authorized self-audit](../how-to/osint/self-audit.md)

## Reference

| Document | Scope |
|---|---|
| [Tools](../reference/osint/tools.md#commands) | Arguments, discovery, jobs, cache, reports, and limitations |
| [Sensitive scanner](../reference/osint/scanner.md#sensitive-scanning) | Detection, browser fallback, severity, privacy, and storage |
| [OSINT panel](../reference/ui/osint-panel.md) | Host-owned findings presentation and controls |

## Ownership and data flow

```text
OSINT manifest → provider dispatch → discovery jobs and cache
  → Python Sherlock bridge → public sites → found-line JSON → report
found URLs → Python sensitive scanner → local JSONL → copied tool results
```

- The [OSINT provider](../../plugins/osint_plugin/README.md) owns the commands,
  collectors, jobs, child processes, Python bridges, and cache.
- The host findings panel consumes the structured result of
  `osint.show_secrets`. Generic UI operations belong to the
  [UI provider](../reference/ui/panel-operations.md).
- The [Plugin API](../reference/plugins/plugin-api.md) defines qualified tool IDs, result
  ownership, and reload behavior. See [plugin deployment](../../plugins/README.md)
  for native library deployment.

Discovery can contact public websites, and scanner results depend on retrieval,
pattern matching, and optional browser and entity-recognition capabilities.
The tool and scanner references describe the limits of these operations.
