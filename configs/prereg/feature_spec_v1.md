# Round 3 feature spec v1 (frozen with round3_prereg.yaml)

All arms receive the same information, derived from one red tank `k` of one episode record `r` (collection v2, schema `terrain_function_v2`), a window of `T` frames (`T = 16` primary, `T = 8` for S5), and an observation condition `c` (`full` primary, `natural` for S4).

## 1. Allowed record fields

- `r.red_true[i][k]` (condition `full`) or `r.frames[i].red[k]` (condition `natural`; `None` when blue does not see the tank), for `i < T`: keys `x, y, height, ramp, pathable_frac, interior`.
- `r.frames[i].blue[j]`, for `j = 0..2`, `i < T`: keys `x, y, height`. Blue always knows its own tanks.
- `r.tanks[k].label` (target only) and `r.tanks[k].ambiguity.ambiguous` (S6 subsetting only, never an input).
- The map's effective grids `reports/sc2_terrain_function_v2_20261030/maps/<map>/grids_eff.npz` (`pathing`, `height`, indexed `[y, x]`), for the static patch. The map itself is public.

Nothing else is read. In particular, the following are never inputs:
- `goal`, `planned_goal`, `goal_order`, `candidates`, `available` or `dropped`;
- `ambiguity`, `arena_id`, `blue_mode`, `blue_sign`, `blue_targets` or `forward`;
- `spawn`, `slot`, `seed`, `map` or `split`;
- `hp`, the stored `choke` / `height_delta` values, and any other plan field.

A unit test replaces every forbidden field with garbage and requires byte-identical features.

## 2. Reference frame

1. `o_i` = the observation of tank `k` at frame `i` under condition `c`. Let `S` be the set of frames `i < T` with `o_i` not `None`. Under `full`, `S` is every frame.
2. If `S` is empty, the tank is **never seen**: every per-frame channel is 0, every patch value is 0, and `never_seen = 1`. Only `natural` can produce this.
3. Otherwise `i0 = min(S)`, `p0 = (o_i0.x, o_i0.y)` and `h0 = o_i0.height`.
4. `u` = unit vector from `p0` to the centroid of the blue positions at frame `i0`. If the norm is below 1e-6, `u = (1, 0)`. Let `v = (-u_y, u_x)`.
5. Mirror canonicalisation: let `i1 = max(S)`. If `(p_i1 - p0) · v < 0`, set `v = -v`. Within the window, the tank's net sideways displacement is then never negative.

## 3. Per-frame channels (`C = 10`, plus `seen` under `natural`)

For a seen frame `i`, with `p_i = (o_i.x, o_i.y)` and `h_i = o_i.height`:

| # | name | value |
|---|---|---|
| 1 | fwd | `(p_i - p0) · u` |
| 2 | lat | `(p_i - p0) · v` |
| 3 | dh | `(h_i - h0) / 16` |
| 4 | dh_blue | `(h_i - mean_j blue_ij.height) / 16` |
| 5 | dist_blue | `min_j |p_i - blue_ij|` |
| 6 | d_dist_blue | `dist_blue_i - dist_blue_i0` |
| 7 | speed | `|p_i - p_(i-1)|` if frame `i-1` is seen, else 0 (0 at `i0`) |
| 8 | ramp | `o_i.ramp` |
| 9 | pathable_frac | `o_i.pathable_frac` |
| 10 | interior | `o_i.interior` |
| 11 | seen | 1 (`natural` only) |

For an unseen frame `i` (`natural` only):
- channels 1–6 and 8–10 carry forward the values of the last seen frame before `i`; before `i0` they are 0;
- `speed = 0` and `seen = 0`.

## 4. Static patch (162 values)

- Sample points `q_ab = p0 + 2a·u + 2b·v` for `a, b ∈ {-4, …, 4}`: rows `a` run from 4 (far forward) to -4 (behind), columns `b` from -4 to 4.
- Each point maps to the grid cell `(floor(q.x), floor(q.y))`. That cell gives two channels:
  - `height = (H[cell] - h0) / 16`;
  - `pathable = P[cell]` (0 or 1).
- Cells outside the grid give 0 for both channels.
- When the tank is never seen, every patch value is 0.

## 5. Encodings per arm

- **LR**: concatenate the flattened `T × C'` channels (`C' = 10` under `full`, 11 under `natural`), the 162 patch values and `never_seen` (`natural` only).
- **MLP**: for each channel over the `T` frames, compute mean, min, max, first, last and last − first (statistic-major order, as in Round 1). Then append the 162 patch values and `never_seen` (`natural` only).
- **GRU**: the `T × C'` sequence feeds a 1-layer GRU. The 162 patch values (plus `never_seen` under `natural`) go through a linear layer 163→32 with ReLU. Its output is concatenated with the GRU's final hidden state, passed through dropout 0.1, then a linear layer to 6 classes.
- **A5 (visibility only, `natural`)**: the `T` seen bits plus `never_seen`, fed to LR.
- **LLM (A1, A7)**: the text below. Numbers have one decimal; booleans are 0/1.

```
A red tank was observed for {T} frames (about 0.71 s apart).
Positions are in map cells relative to where the tank was first observed: fwd points toward the blue tanks, lat is sideways.
Heights are in cliff levels (16 height units) relative to that point.
frame fwd lat dh dh_blue dist_blue d_dist_blue speed ramp pathable_frac interior[ seen]
{one row per frame}
Terrain around the first observed point (9 x 9 points, 2 cells apart; top row is farthest forward, bottom row is behind; left to right is the lat direction).
Each entry is the height level relative to the tank, or # if impassable:
{9 rows of 9 entries}
Which terrain function is the tank carrying out? Answer with one of: gain_height, occupy_high, exposed_approach, open_flank, hold_choke, break_contact.
```

When the tank is never seen (`natural`), the table and patch are replaced by the line `The tank was not seen in any frame.`

**A7 (zero-shot)** adds the definitions below before the question. They are paraphrases of the v1 goal rules in `tools/run_sc2_terrain_function_v1.goals_for_slot`:
- gain_height: drive to the nearest reachable cell clearly higher than the start (at least half a cliff level).
- occupy_high: drive into the interior of the highest plateau nearby, at least 4 cells away. If already on the top level, move to the part of it nearest the enemy.
- exposed_approach: drive by the most direct route to a point within 7 cells of an enemy tank.
- open_flank: move at least 8 cells sideways, toward the more open side, while moving 4 to 16 cells forward.
- hold_choke: drive to the narrowest passage between 30% and 70% of the way toward the enemy.
- break_contact: drive away from the enemy, without climbing, to a point at least 6 cells farther from it than the start.

**LLM label decision**:
1. Score each of the six label strings, followed by end-of-turn, by its summed token log-probability given the prompt (chat template of the model).
2. Predict the arg-max.
3. Store all six scores.

No free generation is used for classification.

## 6. Sample identity and counts

- `sample_id = "<map>/<seed>/<k>"`.
- Expected tanks:
  - train 11,823 (3,941 episodes × 3);
  - validation 2,400 (800 × 3);
  - test 3,537 (1,179 × 3).
- A count mismatch is a stop condition.
