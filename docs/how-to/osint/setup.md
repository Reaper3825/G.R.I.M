# OSINT setup and troubleshooting

Prepare the installed interpreter and bridge scripts before requesting a scan. See [tools](../../reference/osint/tools.md#commands) for self-audit scope.

## Prerequisites

- A host and loaded OSINT plugin; see
  [plugin deployment](../../../plugins/README.md) and [API](../../reference/plugins/plugin-api.md).
  Registration metadata is not a sandbox or a substitute for authorization.
- Launch from the intended repository/process working directory.
  [The provider](../../../plugins/osint_plugin/provider_paths.hpp) captures this directory at initialization. Scripts live under `plugins/osint_plugin/python`; cache and temporary files live under `cache/osint`.
- A runnable Python interpreter and a Sherlock release with its own supported
  interpreter/dependencies. No universal "Python 3.7+" minimum is established.
  [getPythonExecutable](../../../plugins/osint_plugin/osit.cpp#L24) selects
  `python.exe` on Windows and `python3` on other platforms. Internal `OSINTConfig.pythonPath` can override it, but the
  registered tools expose no interpreter-selection flag.
- Read access to the provider scripts, write access to `cache\osint`, and any chosen export
  directory, plus authorized connectivity to the public sites being audited.

[find_sherlock](../../../plugins/osint_plugin/python/osit_bridge.py#L13) tries, in order:
importable `sherlock_project`, importable `sherlock`, then local scripts at
`osint\sherlock\sherlock_project\sherlock.py`,
`osint\sherlock\sherlock\sherlock.py`, `osint\sherlock\sherlock.py`, and
`plugins\osint_plugin\python\sherlock\sherlock.py`.
The module route always invokes `sys.executable -m sherlock_project`, even when
only the alternative `sherlock` import succeeded. The local route changes its
working directory to `osint\sherlock`. Presence/import detection alone therefore
does not establish that the selected invocation works.

[Sensitive scanner imports](../../../plugins/osint_plugin/python/sherlock_sensitive_scanner.py#L29)
require `requests`, `beautifulsoup4` (the `bs4` module), and `tldextract`.
spaCy plus `en_core_web_sm` enables optional NER; Playwright plus usable Chromium
browser assets enables optional rendering. An import message is not proof of a
working browser. Install/restore packages only through an explicitly authorized
dependency-maintenance workflow, not by blindly running old setup instructions.

## Read-only local checks

From the repository root, these PowerShell checks do not scan public sites:

```powershell
Get-Command python
where.exe python
Test-Path plugins\osint_plugin\python\osit_bridge.py
Test-Path plugins\osint_plugin\python\sherlock_sensitive_scanner.py
Test-Path osint\sherlock\sherlock_project\sherlock.py
Test-Path osint\sherlock\sherlock\sherlock.py
Test-Path osint\sherlock\sherlock.py
Test-Path plugins\osint_plugin\python\sherlock\sherlock.py
```

They establish paths/PATH candidates only, not importability, package versions,
or successful execution. A filesystem plugin's private `cd` is not proof that
the host process working directory changed.

## Troubleshooting

| Symptom | Check |
|---|---|
| Bridge missing / basic URL list | Correct working directory and bridge path; generated suggestions are unverified |
| Sherlock/module error | Interpreter actually selected, module-route mismatch, local layout, and that release's requirements |
| Empty or partial discovery | Bridge stderr and Sherlock exit code; found-line parsing can mask a failing subprocess |
| Discovery timeout | Network availability and per-site timeout; the bridge deadline is `max(300, timeout * 15)` seconds; the provider allows 30 additional seconds. Sensitive scans have a 600-second provider deadline |
| Scanner failed | Required packages, script path, output permissions, and subprocess result; C++ returns a generic `scan_failed` when no log path is returned |
| Browser/NER absent | Optional package/model/browser assets and stderr; ordinary requests/no NER can still be used |
| Unexpected scanner timeout or robots behavior | [Scanner CLI limitations](../../reference/osint/scanner.md#browser-and-request-behavior); some parsed options are not wired |
| Empty findings / "Clean" | Inspect each JSONL `status`; blocked/error pages and skipped malformed lines are not evidence of no exposure |
| Export/cache clear acknowledged but ineffective | Inspect files and permissions; several I/O failures are masked |
| UI cannot load | Check the result of `osint.show_secrets` for the exact username. The host panel consumes copied findings from the provider; its former opening tool is retired. |

Do not elevate the host simply to suppress filesystem errors. The provider attempts to remove each temporary file on exit; failed cleanup can leave sensitive data on disk.
Logs append across scans and cache clearing deletes them; plan retention before
requesting either operation. Use [scanner storage/privacy](../../reference/osint/scanner.md#storage-and-privacy)
and [OSINT panel](../../reference/ui/osint-panel.md) for the remaining contracts.
