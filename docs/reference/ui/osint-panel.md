# OSINT findings panel

The retained host findings panel displays a copied `grim-osint-findings`
version-1 payload from `osint.show_secrets`. The [OSINT provider](../../../plugins/osint_plugin/README.md)
owns the underlying log and scan operations. The former opening command
is unregistered.

## UI features

### Summary header
- Username being scanned
- Total findings count
- Breakdown by severity (CRITICAL, HIGH, MEDIUM, LOW)
- Affected domains count

### Filter buttons
Select a button to set the minimum severity shown.

- **ALL** - Show everything
- **CRITICAL** - Only critical findings (API keys, private keys)
- **HIGH** - High and above (for example, phone patterns)
- **MEDIUM** - Medium and above
- **LOW** - Everything

### Sortable table

| Severity | Type | Match | Domain | Context |
|----------|------|-------|--------|---------|
| CRITICAL | aws_access_key | AKIAIOSFODNN7... | github.com | export AWS_ACCESS... |
| MEDIUM | email | user@example.com | twitter.com | Contact me at... |
| HIGH | phone | +1-555-123-4567 | linkedin.com | Call: +1-555... |

**Color Coding:**
- **CRITICAL** uses red.
- **HIGH** uses orange.
- **MEDIUM** uses yellow.
- **LOW** uses green.

### Table columns

1. **Severity** - Risk level (color-coded)
2. **Type** - What was found (api_key, email, phone, etc.)
3. **Match** - The reported match, shortened for display
4. **Domain** - Website where it was found
5. **Context** - Surrounding text (truncated)

### Scrollbar

When the findings do not fit on screen, use the scrollbar, mouse wheel, or
arrow keys to scroll through them.

### Row selection

Hover over a row to highlight it. Click it to open the detail panel.

## Controls

### Keyboard
- Use the up and down arrow keys to scroll the table.
- Press **Esc** to close the detail panel.

### Mouse
- Click a severity button to filter results.
- Drag the title bar to move the panel or the bottom-right corner to resize it.
- Click a row to open its full details.
- Use the scroll wheel to move through the table.

## Example workflow

Request discovery and wait for completion before requesting sensitive scanning.
See the [OSINT tool workflow](../osint/tools.md#authorized-workflow).
When the retained panel is opened by host code, filter the loaded results and
select a row to inspect its details. Request `osint.show_secrets myusername
--severity critical` for the corresponding text output.

## UI layout

```
OSINT Sensitive Findings                          [X]

Username: myusername
Total: 42 | CRITICAL: 3 | HIGH: 8 | MEDIUM: 15 | LOW: 16
Affected Domains: 12

[ALL] [CRITICAL] [HIGH] [MEDIUM] [LOW]

Severity | Type | Match | Domain | Context

CRITICAL | aws_key | AKIAIO... | github | export AWS_...
CRITICAL | github_token | ghp_16... | github | TOKEN=ghp_...
MEDIUM | email | user@ex... | twitter | Contact...
HIGH | phone | +1-555... | linkedin | Call: +1...
LOW | date | 1990-01-01 | reddit | Born on...

Scrollbar: [thumb]
```

## Finding details

Click a row to see the complete match, surrounding text, and URL. The example
below shows how the detail panel presents a finding.

```
Finding Details              [ESC to close]

Severity: CRITICAL (10/10)
Type: aws_access_key
Domain: github.com
Entropy: 4.52

URL:
https://github.com/myusername/myproject/blob/main/config.py

MATCH (Full Value):

  AKIAIOSFODNN7EXAMPLEKEY

CONTEXT (Full Text):

  export AWS_ACCESS_KEY_ID=
  AKIAIOSFODNN7EXAMPLEKEY
  export AWS_SECRET_ACCESS_KEY=...

CRITICAL: This is sensitive data!
Action required:
- Rotate or revoke this credential now
```

The detail panel shows the following values.

- The full match and surrounding text.
- The complete URL.
- The severity score on a 0–10 scale.
- The entropy measurement, which estimates randomness.
- Warnings for critical findings.

The detail view can expose the full sensitive value.

## Console output and the panel

### Console (`osint.show_secrets`)
Use the text output for:
- Quick terminal checks
- Scripting / automation
- Copy-paste specific findings
- Saving to log files

### Host UI panel
The retained panel supports:
- Visual analysis
- Comparing multiple findings
- Quick filtering
- Non-technical users
- Presentations/demos

## Tips

1. Select **CRITICAL** to review the highest-severity findings first.
2. Drag the corner to show more rows or columns.
3. Use the console when you need a text copy of a finding.
4. Review each username’s scan separately.
5. Review and redact sensitive values before sharing findings.

## Commands summary

| Command | Purpose |
|---------|---------|
| `osint.scan_secrets <username>` | Scan for sensitive data |
| `osint.show_secrets <username>` | Text-based view (console) |
| `osint.show_secrets <username> --severity critical` | Filter text output |

## Finding severity

The panel derives the display label from the numeric score supplied by the
scanner. Critical is 9–10, high is 7–8, medium is 5–6, and low is below 5.
See the [detector and severity reference](../osint/scanner.md#detection-and-severity)
for supported patterns and their limitations.

## Privacy note

The table shortens matches and surrounding text. For example, it may show
`AKIAIO...` for a key or `export AWS_...` for the surrounding line. The detail
view still shows the full finding.

The provider owns the log described in [scanner storage and privacy](../osint/scanner.md#storage-and-privacy).

## Use cases

1. **Security Audit** - Quick visual check for leaks
2. **Reports** - Review and redact findings before sharing
3. **Incident Response** - Rapid triage of exposed data
4. **Training** - Teach users about data exposure
5. **Monitoring** - Regular scans with visual tracking
