# Round 8: repeat runs of the BlockPush key comparison

Intent selection (gamma 0.4, N = 8 candidates) against plain partial diffusion (gamma 0.2 and 0.4) on multimodal
BlockPush, tremor 0/5/10/20 mm, 50 episodes per cell, in three new runs (`_s1`, `_s2`, `_s3`) with new initial
states (seeds 210000 / 220000 / 230000) and new noise streams (`--stream`).

The per-episode CSVs were rebuilt from `r8_encoded.txt` (success, intent success and first-block flags per
episode; `dev_mm` holds the cell mean, as per-episode deviations were not transferred). `round8_pooled.csv`,
`round8_cells.csv` and `round8_paired.csv` come from `dp_robust/analyze_round8.py`, which pools these runs with the
original run (round 5 / blockpush) and the round-6 repeat cell at 10 mm.

Pooled over tremor 5/10/20 mm: selection 97.5 % success / 44.5 % intent (run means 42-48 %); plain diffusion
94.0 % / 28.0 % at gamma 0.4 and 92.8 % / 39.5 % at gamma 0.2. Paired difference in intent: +16.5 points
[11, 22] against gamma 0.4 and +6.0 [0.7, 11] against gamma 0.2.
