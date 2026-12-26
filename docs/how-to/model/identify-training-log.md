# Identify and inspect a training log

Use these steps when investigating a training symptom or comparing runs.
From the repository root, use PowerShell with access to the log directory.

## Procedure

1. List candidate logs by modification time.

   ```powershell
   $logs = Get-ChildItem "resources/models/GRIM-text/training/logs/*.log" |
       Sort-Object LastWriteTime -Descending
   $logs | Select-Object Name, LastWriteTime
   ```

2. Identify the log for the intended run from its start, model artifact,
   configuration and run status. Select its exact filename.

   ```powershell
   $log = $logs | Where-Object Name -eq "training_17665346328529499.log"
   ```

   Replace the illustrative historical filename with the actual run.

3. Search that file for the symptom.

   ```powershell
   Get-Content $log.FullName | Select-String "loss=0.0000"
   ```

4. To compare occurrences across logs, retain each result's filename.

   ```powershell
   $logs | ForEach-Object {
       $count = (Get-Content $_.FullName | Select-String "loss=0.0000").Count
       Write-Host "$($_.Name): $count occurrences"
   }
   ```

5. Record the specific source file, log timestamp, model/configuration identity
   and observed evidence according to the
   [log attribution reference](../../reference/model/log-file-convention.md).
   Keep observations from previous runs in a historical section.

If the run cannot be identified from available evidence, leave its identity
unresolved until the correct log can be established.
