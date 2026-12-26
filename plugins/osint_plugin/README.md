# OSINT provider

The provider owns seven tools classified as `Ignore`. The
[manifest](osint_plugin.tools.json) defines their qualified IDs under
`osint` and compatibility aliases. See the [tool reference](../../docs/reference/osint/tools.md)
for arguments and behavior. Command handlers, collectors, the report cache,
asynchronous jobs, and Python bridges live in the provider. The host reads
copied tool results.

At load, the provider records the absolute working directory as its root. It
leaves Python stopped and does not create cache directories or contact websites.
The provider finds its bridge scripts under `<root>/plugins/osint_plugin/python`
and uses installed Python, Sherlock, and scanner dependencies. It installs
nothing automatically. The bridge looks for a local Sherlock checkout under
`<root>/osint/sherlock`. Keep the scripts in that provider layout when deploying
the DLL.

The cache in `<root>/cache/osint` survives unload, and its reports expire on lookup when their age in whole hours exceeds
24. The provider serializes tool calls and storage access to avoid
collisions with active jobs. Each scan uses a unique temporary file in the cache
directory and removes it when it exits. Target names can contain up to 128 ASCII
letters, digits, or the characters `_`, `-`, `.`, `@`, and `+`. The provider
rejects path traversal, reserved device filenames, and option-like names. Users
choose report export paths explicitly.

The provider starts child processes directly. It uses a kill-on-close Job Object
on Windows and a child process group on POSIX. Canceling a job or reaching its
timeout terminates the child work.
Sherlock's total timeout is `max(300, per-site timeout * 15) + 30` seconds.
Sensitive scans have a 600-second limit. During shutdown the provider signals
cancellation and then joins all remaining asynchronous jobs. The host waits
for any synchronous tool calls to finish before invoking shutdown, so they can
delay unload until they complete or reach their time limit. The Windows process
path has tests. The POSIX path still needs platform validation.

The host findings panel calls the provider through the registry ID
`osint.show_secrets`, which returns this structured output:
`{format:"grim-osint-findings",version:1,username,entries:[...]}`. Entries retain
JSONL source metadata and findings filtered by the requested severity. Missing
reports return the legacy message without structured output. The UI consumes
only this copied snapshot. `osint_show_ui` remains unregistered.

## Validation (no deployment)

```powershell
cmake -S plugins/osint_plugin -B .codex-build/osint-owned -G "Visual Studio 17 2022" -A x64 -DGRIM_DEPLOY_PLUGINS=OFF -DGRIM_OSINT_PROVIDER_TESTS=ON
cmake --build .codex-build/osint-owned --config Release --target osint_plugin osint_provider_tests osint_process_tests --parallel 2
ctest --test-dir .codex-build/osint-owned -C Release --output-on-failure
```

Provider tests use a private temporary root and stub process execution. Native
process tests launch only the test executable to check argument quoting,
timeout, cancellation, and restart. They run without websites, Python
dependencies, the real cache, the UI, GRIM, or model runtimes.
