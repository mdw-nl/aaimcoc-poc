# 0001 One folder database per node

Date: 2026-11-19. Status: accepted.

## Context

A site's vantage6 node hands the algorithm its data as named databases. The first version
declared two: a `csv` database labelled `default` with `labels.csv`, which the vantage6 wrapper
parsed into a DataFrame via `@data(1)`, and a `folder` database labelled `features` whose mount
point reached the algorithm through `FEATURES_DATABASE_URI`. The node-setup project, which
renders node configurations for sites, describes one folder per project, and the pipeline's
`assemble` and `validate` commands already produce and check one folder with `labels.csv` and
`features/<slide_id>.h5`.

## Decision

Each node declares one `folder` database labelled `aaimcoc`, mounted read-only. The entry
points `partial` and `evaluate` read `labels.csv` from that folder themselves and take the
feature files from its `features/` subfolder. The mount point arrives as `AAIMCOC_DATABASE_URI`
and defaults to `/mnt/aaimcoc`.

## Options rejected

- **Keep two databases.** Every site then configures two entries that must point into the same
  folder, the installer and the pipeline disagree on the layout, and the csv database is
  bind-mounted twice. The vantage6 csv parser also adds nothing: the manifest is three string
  columns.
- **Folder database plus the csv as a second database.** Same duplication, and the vantage6
  harness accepts a csv primary only with its experimental run-context feature switched on.

## Consequences

- `vantage6.algorithm.tools.decorators.data` is no longer used; the algorithm owns the read.
- The local test harness runs with `RUN_CONTEXT_FILE=false`, because it rejects non-csv primary
  databases while that experimental feature is on. The algorithm never used the feature.
- The encoder (session 1 of the node-onboarding programme) writes exactly this folder.
