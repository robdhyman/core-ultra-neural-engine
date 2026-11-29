# Hand-off: the full dataset and its frozen split rules (issue #11)

Written 2026-11-28 for Rob. The full account is in [records/milestones/S2.md](../../records/milestones/S2.md), under "Issue 11". This note is what you need to know to merge, and what you may want to overrule.

## What exists now

- **The full dataset**: 12,600 examples from 540 simulated sessions, 960 MiB, on this Mac under `artifacts/datasets/full-v1/` in the worktree the work was done in. Nothing was rejected and nothing is missing from what the configuration promised. Its manifest is in git.
- **The split rules**, `configs/splits/v1.json`, frozen. The dataset's manifest carries their fingerprint, and a test fails if the file is ever edited.
- **Five parts.** Every example is in exactly one:

  | Part | Examples | What it is for |
  | --- | --- | --- |
  | `train` | 5,576 | Learning |
  | `validation` | 622 | Choosing between versions of the network while training |
  | `test` | 830 | A trained arrangement and look at a window size not trained on |
  | `held-out-pairs` | 2,388 | Six pairings of arrangement and look, each seen apart and never together |
  | `held-out-families` | 3,184 | Two arrangements never seen: `top-bar-list-right` and `left-rail-list-left` |

- **A picture**: [long-lists.png](long-lists.png), the twelve-document list in each of the eight layout families, across the four presets and six of the ten window sizes. It is the one thing in the full dataset that the pilot gallery could not show you.

## One decision that is yours

**Issue #40** (found by the session on #13, not yet triaged): the runtime renderer draws a border about one pixel wide slightly too heavy at rounded corners. Fixing it changes the pictures of every dataset, this one included. It changes no model input, no target and no split.

- If it is fixed **after** this is merged, the full dataset's manifest is written again once (about five minutes), as the pilot's was after #37. Nothing has to be retrained for it, because training reads the scene data and not the stored pictures.
- If it is fixed **before**, this pull request waits for it and the dataset is generated once, on the fixed renderer.

Either order works. The question was put to you as a form when this note was sent.

## Decisions I made that you may want to overrule

Each has its reason in the record. Overruling any of the first four means new split rules (`v2.json`) and is cheap now and expensive after the first training run.

1. **Examples are divided by design, not by session.** A design is one arrangement in one look at one window size, and it always stays whole in one part. Every session starts from the same empty screen, so sessions in the same design share identical examples; dividing by session would have put look-alikes on both sides. 30% of the examples have such a look-alike.
2. **Which two families are held out.** `top-bar-list-right` and `left-rail-list-left`: the pair that differ in every layout setting and leave every setting's values evenly spread over the six families that are trained on.
3. **Which six pairings are held out**, one for each trained family. Two were taken on purpose: `dense-ink` in a compact family and `warm-paper` in a roomy one, each held out once and trained on once.
4. **Nothing unseen is used for tuning.** `validation` holds only trained arrangements and looks at another window size. The two hard parts are for measuring a result and nothing else.
5. **12,600 examples.** Not a round number: 17 kinds of session, each run once in each of the 32 pairings of arrangement and look. Half the runs leaves each kind of session out of half the pairings; twice the runs passes the spec's 20,000.
6. **Ten window sizes, where the pilot had five.** The five new ones lie between the pilot's, in the same three proportions. You did not see them in the gallery. They are why 44% of the data can be trained on and not 31%.
7. **Lists of up to twelve documents.** Twelve is what the roomiest design holds.

## What is weaker than it sounds

- Less than half of the data is trained on: 5,576 examples. Whether that is enough is not known until the first full training run (#20).
- `validation` and `test` are small, 5% and 7% of the data, and uneven: a result broken down by layout family there rests on four to eight sessions.
- One held-out pairing, `top-bar-list-left` in `calm-blue`, is also in the tiny dataset that the first network is fitted to (#15). A full training run has to start from new weights, or that pairing is not unseen.
- Lists are still mostly short: 57% of the examples show two rows or fewer.
- No test generates the full dataset, because it takes five minutes. `data check` was run on it by hand and passes.

## To have the dataset in another checkout

The data is not in git. In any checkout of this branch or of `main` after the merge:

```bash
uv run core-ultra data generate --config configs/data/full-v1.json
```

```bash
uv run core-ultra data check artifacts/datasets/full-v1
```

The first takes about five minutes and must print the manifest hash the pull request states. The second takes about as long again and proves that nothing related is divided between two parts.

## Next

Issue #15, the first network on the tiny dataset. The first full training run (#20) has its data and waits on #15, #16, #17 and #19.
