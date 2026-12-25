> Since API v11, the retained panel reads copied `osint_show_secrets` results.
> Its UI handler remains unregistered. The cache path shown below documents the
> former implementation. See [provider ownership](../../plugins/osint_plugin/README.md).

# OSINT findings panel

The host still contains the findings panel. The command that used to open it
was removed.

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
- **HIGH** - High and above (PII, phone numbers, emails)
- **MEDIUM** - Medium and above
- **LOW** - Everything

### Sortable table

| Severity | Type | Match | Domain | Context |
|----------|------|-------|--------|---------|
| CRITICAL | aws_access_key | AKIAIOSFODNN7... | github.com | export AWS_ACCESS... |
| HIGH | email | user@example.com | twitter.com | Contact me at... |
| MEDIUM | phone | +1-555-123-4567 | linkedin.com | Call: +1-555... |

**Color Coding:**
- **CRITICAL** uses red.
- **HIGH** uses orange.
- **MEDIUM** uses yellow.
- **LOW** uses green.

### Table columns

1. **Severity** - Risk level (color-coded)
2. **Type** - What was found (api_key, email, phone, etc.)
3. **Match** - The actual data found (truncated for privacy)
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

This example assumes the retained findings panel is already open.

```sh
# 1. Profile username
profile_person reaper3825

# 2. Wait for scan to complete
osint_status reaper3825

# 3. Scan for sensitive data
osint_scan_secrets reaper3825

# 4. With the host findings panel open, review the results

# 5. Use filter buttons to focus on critical issues
#    Click: CRITICAL button

# 6. Review findings in table

# 7. Click on a row to see FULL VALUES
#    Detail panel shows:
#    - Complete match (no truncation)
#    - Full context
#    - Complete URL
#    - Severity warnings

# 8. Press ESC to close detail panel

# 9. For text export, use:
osint_show_secrets reaper3825 --severity critical
```

## UI layout

```
OSINT Sensitive Findings                          [X]

Username: reaper3825
Total: 42 | CRITICAL: 3 | HIGH: 8 | MEDIUM: 15 | LOW: 16
Affected Domains: 12

[ALL] [CRITICAL] [HIGH] [MEDIUM] [LOW]

Severity | Type | Match | Domain | Context

CRITICAL | aws_key | AKIAIO... | github | export AWS_...
CRITICAL | github_token | ghp_16... | github | TOKEN=ghp_...
HIGH | email | user@ex... | twitter | Contact...
HIGH | phone | +1-555... | linkedin | Call: +1...
MEDIUM | date | 1990-01-01 | reddit | Born on...
LOW | username | reaper3825 | steam | Username:...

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
https://github.com/reaper3825/myproject/blob/main/config.py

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

### Console (`osint_show_secrets`)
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
5. Use screenshots to document the review.

## Commands summary

| Command | Purpose |
|---------|---------|
| `osint_scan_secrets <username>` | Scan for sensitive data |
| `osint_show_secrets <username>` | Text-based view (console) |
| `osint_show_secrets <username> --severity critical` | Filter text output |

## What you can see

### Critical Findings (Red)
- AWS Access Keys
- Google API Keys
- GitHub Tokens
- Private Keys (RSA, PEM)
- JWT Tokens
- SSH Keys

### High Findings (Orange)
- Email Addresses
- Phone Numbers
- Social Security Numbers
- Credit Card Patterns
- National IDs

### Medium Findings (Yellow)
- Dates of Birth
- Addresses
- IP Addresses
- Person Names (via NER)

### Low Findings (Green)
- Usernames
- Generic Patterns
- Common Words

## Privacy note

The table shortens matches and surrounding text. For example, it may show
`AKIAIO...` for a key or `export AWS_...` for the surrounding line. The detail
view still shows the full finding.

The former direct-cache implementation used a log at this path:
```
cache/osint/sensitive_reaper3825.jsonl
```

## Use cases

1. **Security Audit** - Quick visual check for leaks
2. **Client Reports** - Screenshot for documentation
3. **Incident Response** - Rapid triage of exposed data
4. **Training** - Teach users about data exposure
5. **Monitoring** - Regular scans with visual tracking
