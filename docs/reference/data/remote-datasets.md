# Remote GRIM datasets

GRIM's remote dataset repositories are hosted on [Hugging Face](https://huggingface.co/merlinthegrim) under the `merlinthegrim` account. All five repositories are private and can be accessed from Windows, macOS, Linux, and remote training machines using an authorized Hugging Face account. Each machine downloads the data it needs to local storage.

## Repository locations

| Dataset | Remote repository | Contents as of 2027-01-01 |
|---|---|---|
| Pretraining | [merlinthegrim/GRIM-Pretraining](https://huggingface.co/datasets/merlinthegrim/GRIM-Pretraining) | Complete Windows GRIM-text training data directory, including raw and processed data, binary training data, vocabulary, concept blocks, and provenance. 711 files, 12.99 GiB. |
| Reasoning | [merlinthegrim/GRIM-Reasoning](https://huggingface.co/datasets/merlinthegrim/GRIM-Reasoning) | Reserved for reasoning trajectories and supervision. Empty. |
| Specialists | [merlinthegrim/GRIM-Specialists](https://huggingface.co/datasets/merlinthegrim/GRIM-Specialists) | Reserved for specialist training datasets. Empty. |
| Environment | [merlinthegrim/GRIM-Environment](https://huggingface.co/datasets/merlinthegrim/GRIM-Environment) | Recorded environment interactions. Contains `mac-live-goal-pilot-v1/` with 12 files. |
| Evaluation | [merlinthegrim/GRIM-Evaluation](https://huggingface.co/datasets/merlinthegrim/GRIM-Evaluation) | Held-out evaluation data. Contains `mac-live-goal-pilot-v1/` with 5 files. |

The initial Windows training data snapshot is available at [revision dbc9cd04b7e31662280bec54d077d089afd3a269](https://huggingface.co/datasets/merlinthegrim/GRIM-Pretraining/tree/dbc9cd04b7e31662280bec54d077d089afd3a269). All 711 local files matched the remote content hashes, and a sample download of `vocab.txt` matched the original.

The local Windows source directory is `D:\G.R.I.M\resources\models\GRIM-text\training\data`. Its repository-relative path is `resources/models/GRIM-text/training/data`, whose contents are stored at the root of `GRIM-Pretraining`.

## Access from any machine

Install the Hugging Face CLI and authenticate using an account with access to the private repositories. On the Windows development PC, CLI version 2.9.0 was installed and authenticated on 2027-01-01.

```sh
python -m pip install --user huggingface_hub
hf auth login
hf auth whoami
```

If `hf` is unavailable after installing it on Windows, open a new terminal and ensure the Python user scripts directory is on `PATH`. Other platforms can use the [Hugging Face standalone CLI installer](https://huggingface.co/docs/huggingface_hub/guides/cli#getting-started).

Download a dataset to a local directory. The same command works in PowerShell and POSIX shells.

```sh
hf download merlinthegrim/GRIM-Pretraining --repo-type dataset --local-dir ./GRIM-Pretraining
```

Replace `GRIM-Pretraining` with another repository name from the table to retrieve that dataset. Download to a separate local directory when experimenting with an older revision or when a working copy contains local changes.

To retrieve the exact verified initial Windows snapshot, specify its commit hash.

```sh
hf download merlinthegrim/GRIM-Pretraining --repo-type dataset --revision dbc9cd04b7e31662280bec54d077d089afd3a269 --local-dir ./GRIM-Pretraining
```

## Publish Windows training data updates

From PowerShell on the Windows development PC, publish files from the existing training data directory.

```powershell
hf upload merlinthegrim/GRIM-Pretraining "D:\G.R.I.M\resources\models\GRIM-text\training\data" . --repo-type dataset --private
```

The upload preserves relative file paths in the repository and creates a new revision for changed data. Files deleted locally remain in the remote repository until explicitly removed. Use the repository's commit history to identify the dataset revision used by a training run.

## Storage

The Hugging Face free private-storage plan includes 100 GB of capacity shared across private repositories. Previous file versions contribute to storage usage. See [Hugging Face storage limits](https://huggingface.co/docs/hub/storage-limits) and the [CLI documentation](https://huggingface.co/docs/huggingface_hub/guides/cli) for details.
