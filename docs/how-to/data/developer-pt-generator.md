# Generate developer pretraining data

`scripts/generate_developer_pt.py` collects versioned developer documents and
produces raw ConceptBlocks for the existing `Pre-Trainingv1` curriculum. It uses
only the installed Python standard library and the repository's CPU Viterbi
helper. It does not execute downloaded examples or run model/training targets.

## Run

From the repository root, stage a bounded collection:

```powershell
python scripts/generate_developer_pt.py --max-sequences 1000
```

Append that collection (cached source requests are reused):

```powershell
python scripts/generate_developer_pt.py --max-sequences 1000 --append
```

Choose particular sources and increase collection limits:

```powershell
python scripts/generate_developer_pt.py --source python-docs --source pytest-docs --max-documents-per-source 100 --max-sequences-per-source 1000 --max-sequences 2000 --append
```

Use the [generator reference](../../reference/data/developer-pt-generator.md) for defaults, source extraction, token counting, limits and append integrity.

## Recover an interrupted append

After a process crash, ensure the
old process is stopped, remove only its stale `.developer_pt.lock`, then run:

```powershell
python scripts/generate_developer_pt.py --recover
```

Recovery refuses to truncate an unexpected corpus tail or overwrite metadata
changed by another writer. Preserve the journal for investigation in that case.

## Offline input and validation

`--input-jsonl <path>` accepts already-rendered documents with non-empty `text`,
`title`, `source_url`, `revision`, and `licenses` fields. Optional `source_id`,
`topic`, and other metadata are preserved in the document manifest. External
includes in offline text are not fetched or interpreted.

Run focused tests:

```powershell
python -m unittest discover -s scripts -p test_generate_developer_pt.py -v
```

The first append is a small pipeline pilot, not the complete 300,000-sequence
developer allocation. Expand and review the source mix before a large release.
