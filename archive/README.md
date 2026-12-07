# Archived implementation sources

This directory preserves inactive implementation snapshots and study harnesses for source inspection. The branch-specific archive README explains each snapshot's original layout, dependencies and restoration requirements.

These files are not a second installed package or an automatically selected runtime. Historical controllers may expect local input manifests, generated candidates, explicit authorization settings or a particular directory layout. Those inputs, working logs, experiment results, response traces and model files are not distributed here.

The root `.gitattributes` preserves archive bytes instead of converting line endings. This keeps the source hashes in an archive's provenance record meaningful across checkouts.

Test sources are retained with their implementation. `conftest.py` excludes the source snapshots from ordinary pytest collection so that copying historical tests into an archive does not execute them accidentally. Follow a snapshot's restoration instructions before running its tests explicitly. The active implementation's focused tests remain under the repository's normal test paths.
