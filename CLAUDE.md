## Agent skills

### Issue tracker

Issues and specs live as GitHub issues in `robdhyman/core-ultra-neural-engine` (via the `gh` CLI). See `docs/agents/issue-tracker.md`.

### Triage labels

Default five-role vocabulary (`needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`), applied as GitHub labels. See `docs/agents/triage-labels.md`.

### Domain docs

Single-context: one `GLOSSARY.md` and `docs/adr/` at the repo root, created lazily. See `docs/agents/domain.md`.

### Picking the next ticket

- "Next" comes from the open issues and their blocked-by links on GitHub: the open issue with no open blocker that heads the longest chain goes first. Never pick it from what this session just found.
- A defect found mid-ticket: file it as an issue that says which ticket found it and which tickets it blocks, then finish the current ticket.
- Propose a finding's fix as the next step only when it blocks the first ready ticket, and name that ticket. Otherwise, offer the first ready ticket and mention the finding in one clause.
- Research, roadmaps, prices and prospects are never written into this repository. It is public; planning lives in the private repository.
