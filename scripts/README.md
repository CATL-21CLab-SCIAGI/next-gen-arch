# Operational scripts

- `evaluation/`: prepare and verify the pinned optional evaluation environment.
- `patches/`: minimal upstream patches, pinned revisions and reproduction notes.
- `check_distribution.py`: manually check a built wheel and source archive.

Keep experiment settings in `recipes/` and reusable Python in `src/archlab`.
Transplantation runs and reports are launched via `archlab.training.transplant`.
Scripts are operational entrypoints, so they do not belong inside recipe folders.
Retired originals are checksum-preserved in the ignored `.legacy/` archive.
