# Bridges-2 model watcher reference

The watcher synchronizes model artifacts and vocabulary files using SSH for metadata/control and SFTP for transfers. It supports optional remote checkpoint retention. See the [operator guide](../../how-to/model/bridges2-model-watch.md) for setup.

## Options and behavior

- `--interval 30`: poll every 30 seconds (default 60).
- `--prune-remote`: reclaim archived checkpoint storage on the HPC while keeping
  latest PT/SFT pairs in each checkpoint directory. Off unless explicitly passed.
- `--host USER@HOST`: override the data-node target; environment equivalent:
  `GRIM_BRIDGES2_DATA_SSH`. This intentionally does not use `GRIM_BRIDGES2_SSH`,
  which commonly points at the training login node.
- `--control-host bridges2`: override the login-node target for metadata and
  cleanup (environment: `GRIM_BRIDGES2_SSH`; default `bridges2`). For setups
  without an alias, use `--control-host uwadkins@bridges2.psc.edu`.
- `--remote-repo /ocean/projects/.../G.R.I.M`: override the remote repository;
  defaults to `GRIM_BRIDGES2_DIR` when set, otherwise
  `/ocean/projects/cis250124p/uwadkins/G.R.I.M`.
- `--local-dir D:/somewhere/model_store`: override the local destination.
- `--vocab-local-dir D:/somewhere/data`: override the vocabulary destination
  (defaults to this checkout's `resources/models/GRIM-text/training/data`,
  independently of `--local-dir`).
- `--no-sync-vocab`: disable vocabulary downloads; enabled by default.
- `--ssh C:/Windows/System32/OpenSSH/ssh.exe`: choose an SSH executable.
- `--sftp C:/Windows/System32/OpenSSH/sftp.exe`: choose an SFTP executable.
- `--once --interval 5`: take two polls, copy stable files, then exit. Returns
  nonzero if a poll/transfer fails, any listed file remains unsynchronized, or
  requested cleanup is deferred/fails.
- Ctrl+C stops the watcher without affecting the training job.

Every successful scan prints a timestamped `Heartbeat: scan OK; N remote files`
message, even when no files have changed. At the default interval it appears about every
60 seconds while idle. Transfers and checksum verification can extend the time
between scans; failed scans print a warning instead of a success heartbeat.

A file becomes eligible after identical metadata appears in two consecutive
successful polls. New files normally start downloading within 60–120 seconds
at the default interval. Source size, timestamps, and inode are checked before
and after streaming; changed sources are discarded and retried. Downloads go
to temporary sibling files, then replace the local destination atomically.
Disconnects retry automatically. Interrupted downloads restart rather than
resume; completed files are remembered across watcher restarts in
`.cache/bridges2-model-watch`. One watcher per local destination is allowed.
The OS releases that lock when the watcher exits or crashes.

## Remote retention and verification

The watcher identifies stages from `checkpoint_PT_*.grimckpt` and
`checkpoint_SFT_*.grimckpt` filenames. "Latest" matches the trainer's ordering: most recent
modification time, then highest trailing epoch number, then filename. Empty
checkpoints do not displace a nonempty retained checkpoint. Retention applies
independently in every directory under the watched store, so one model never
causes another model's only PT/SFT checkpoint to be deleted.

An older checkpoint and its existing `.opt` sidecar must both be stable and
downloaded before either can be removed. The newer retained PT/SFT files in
that directory must also have been downloaded before cleanup can proceed.
SHA-256 is computed from the local copy and checked against the remote file;
all existing members of a pair must pass before removal begins. Checksums read
files on each machine but do not transfer the checkpoint a second time.
Already-downloaded files from an earlier watcher run can be cleaned up without
downloading them again.

Before deletion, the login-node control process scans retention again and checks remote
file identities and metadata. Changed files, checksum mismatches, incomplete
downloads, and newly retained checkpoints defer cleanup. The next poll retries.
Removal targets individual checkpoint/sidecar files, never a whole directory.
Non-PT/SFT `.grimckpt` files and orphan `.opt` files are eligible once archived;
there is no latest-file exemption for other training stages.

Keeping the newest PT/SFT pairs requires enough HPC storage for those pairs,
the next checkpoint being written, and any atomic-write temporary files.
The watcher cannot prevent a write failure if that working set already exceeds
your quota. Startup cleanup also needs time to download and verify older files.

The watcher mirrors each file individually. The checkpoint and optimizer
sidecar are not published locally as one transaction. The parameter checkpoint writer already uses temporary files
and atomic rename. Optimizer sidecars currently write directly; unchanged
metadata indicates that a sidecar's write may have settled, but cannot prove
that saving has completed. A writer paused longer than a poll interval can appear finished. For
strict pair completion, the trainer would need to publish a manifest/ready
marker after both saves, or publish an immutable checkpoint directory atomically.
Do not load an optimizer/checkpoint pair locally during an ongoing sync.
