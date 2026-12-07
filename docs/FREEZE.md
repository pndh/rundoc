# Data freeze

**Freeze date: 2026-12-07 (00:00 UTC).**

- Training data (D1–D4, D7) uses only public runs created **before** this date
  (`scripts/build_hf.py --freeze 2026-12-07` drops anything newer).
- D6, the fresh test set, is built **only** from public HF runs created on or after this date,
  scanned after the freeze. No model, prompt or threshold is tuned on D6.
- D5 (real incidents: GitHub issues and our own runs) is test only. It is never used for training
  or for picking checkpoints.

This file was committed before any Run Doctor checkpoint was trained on the new data.
