# Download model artifacts from Bridges-2

Use the model watcher to synchronize checkpoints, optimizer files, and
vocabularies from Bridges-2 to a local checkout. It can also reclaim older
remote checkpoint files after verifying the local copies.

## Prerequisites

- A local checkout of G.R.I.M. with Python 3.10+ and OpenSSH.
- Access to the Bridges-2 login and data transfer nodes with a configured SSH
  key. See [SSH setup](#ssh-setup).

## Start the watcher

Run the watcher in a separate Bash terminal on your PC while training runs on
Bridges-2. The following command also enables remote pruning.

```bash
./scripts/sync_models_bridges2.sh watch-models --prune-remote
```

The shell script launches the Python watcher. You can also run it directly with
`python scripts/watch_models_bridges2.py --prune-remote`.

The same loop also downloads new or changed `vocab.bin` and `vocab.txt` from
`resources/models/GRIM-text/training/data` into that directory locally. Vocabulary
files are **always retained on the HPC**, including when `--prune-remote` is enabled.
Other training data files, including the GRMT corpus and caches, are excluded.
Missing vocabulary files are skipped until they appear. The watcher applies the same stability checks, atomic local replacement, and
retry behavior to vocabulary files as it does to model artifacts.

The watcher recursively copies new or changed files from
`/ocean/projects/cis250124p/uwadkins/G.R.I.M/resources/models/model_store`
into this checkout's `resources/models/model_store`. The watcher scans model subdirectories for checkpoints, optimizer sidecars,
and other artifacts.
Configuration files are managed by Git and excluded from downloads: `.grimcfg`,
`.json`, `.jsonc`, `.json5`, `.yaml`, `.yml`, `.toml`, `.ini`, `.cfg`, and `.conf`.
This includes `model.grimcfg`, `model_config.json`, and `*_configuration.json`.
**Changed remote artifacts replace matching local files.**
Local files are never deleted. With `--prune-remote`, archived `.grimckpt` and
`.opt` files are removed from the HPC, except the **latest PT and latest SFT
checkpoint in each directory and their matching optimizer sidecars**.
Configuration files, other file types (including LoRA `.grimlorackpt` files),
directories, and files outside the watched model store are preserved.
Omit `--prune-remote` for download-only operation. Temporary/hidden files and
symlinks are skipped. Nothing is built, submitted, or executed in the training runtime.

## SSH setup

Requires existing Python 3.10+ and OpenSSH (`ssh` and `sftp`) locally, and
`python3` on the Bridges-2 **login node**. No extra Python packages or rsync
are needed. The data node restricts executable commands and rejects `python3`;
the watcher uses SSH on `bridges2` for listings, metadata, checksums, and cleanup,
and SFTP on `data.bridges2.psc.edu` for file bytes. Transfers originate on
your PC through PSC's data transfer node, as required by the
[Bridges-2 transfer guide](https://www.psc.edu/resources/bridges-2/user-guide/#transferring-files).
The watcher's login host defaults to the same `bridges2` alias used by training
(or `GRIM_BRIDGES2_SSH` when set).

First test the data-node connection interactively to establish its host key and
confirm your key/agent works:

```bash
ssh bridges2 'python3 --version'
sftp uwadkins@data.bridges2.psc.edu
```

At the SFTP prompt, enter `pwd`, then `bye`. Test the DTN with SFTP, not
`ssh ... true`: arbitrary shell commands are restricted there.

The watcher uses `BatchMode=yes`: it cannot prompt for a password or passphrase
on each poll. Use an SSH key accepted by PSC and load its passphrase into your
SSH agent if needed. If your existing `bridges2` SSH alias specifies a particular
identity, create a separate alias with the same user/identity for the data node:

```sshconfig
Host bridges2-data
    HostName data.bridges2.psc.edu
    User uwadkins
    IdentityFile ~/.ssh/id_ed25519
```

Then test `sftp bridges2-data` and run:

```bash
./scripts/sync_models_bridges2.sh watch-models --host bridges2-data --prune-remote
```

## Verify synchronization and stop the watcher

- Inspect the heartbeat and warnings. Successful scans print a timestamped
  `Heartbeat: scan OK; N remote files` message.
- To perform a finite synchronization, use `--once --interval 5` and inspect
  the exit status. A nonzero result indicates unsuccessful synchronization or
  requested cleanup.
- Wait for the file transfers and checksums to finish before loading local
  checkpoint and optimizer pairs.
- Press Ctrl+C to stop the watcher.

See the [watcher reference](../../reference/model/bridges2-model-watch.md)
for options, file eligibility, retry and remote retention rules.

The watcher does not install itself as a Windows startup task. To start it after
a reboot, run the command again; already completed downloads are skipped.
