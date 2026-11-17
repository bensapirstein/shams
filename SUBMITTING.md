# Submitting a system to the leaderboard

You submit by pull request. You add two files per task. A GitHub Action scores
your predictions with `shams-eval` and checks the files. You do not report any
score yourself: the board shows only what the scorer computes.

## What to add

For each task you want to enter, add these to `predictions/submissions/<task>/`,
where `<task>` is `asr`, `diacritization`, `g2p` or `a2p`:

```
predictions/submissions/asr/my-system.jsonl        the predictions
predictions/submissions/asr/my-system.meta.json    the description of the system
```

The two files share one key (`my-system`). Use letters, digits, `-` and `.` in
the key, and do not reuse the key of a released system of the same task (the
files in `predictions/<task>/`). Add new files only. Do not change or delete an
existing file. Submitted systems are listed on the board as "submitted" and are
kept out of the paper's results and tables.

## The predictions file

JSON Lines, one record per utterance, in the format of the README section
"Evaluating your own system". Each record has the `seg_id` and one hypothesis
field: `prediction` for `asr`, `prediction_raw` for `diacritization`,
`prediction_translit` for `g2p` and `a2p`. Cover all 1,300 utterances once.
Score a file locally before you open the pull request. Give `--out` and
`--no-tables`, so the paper's `results/` stay as they are:

```bash
pip install -e . datasets
shams-eval score asr predictions/submissions/asr/my-system.jsonl \
    --no-tables --out my-system.json
```

An empty hypothesis counts as a full deletion. It is not dropped.

## The metadata file

```json
{
  "name": "My System",
  "type": "fine-tuned",
  "url": "https://example.org/my-system",
  "note": "Optional. One sentence a reader needs to compare this row fairly."
}
```

| Field | Required | Value |
|---|---|---|
| `name` | yes | The name shown on the board |
| `type` | yes | `base-zero-shot`, `prompted-zero-shot`, `fine-tuned`, `task-trained` or `rule-based` |
| `url` | yes | A page that describes the system or the model. It must start with `https://` |
| `note` | no | One sentence, printed under the table |

Use `fine-tuned` if any part of the system was trained on Levantine data, and
say in `note` if that data overlaps the SHAMS sources. Any other field is an
error.

## What the Action checks

When a pull request touches `predictions/`, the workflow in
`.github/workflows/leaderboard.yml`:

1. fails if the pull request does more than add files in a task folder under
   `predictions/submissions/`: if it changes or deletes any existing file, adds
   a file anywhere else, or adds a symbolic link;
2. checks that every key follows the rule above, that every `.jsonl` line is
   valid JSON with a `seg_id` and a hypothesis field, that every system has a
   valid `.meta.json`, and that nothing else is in `predictions/submissions/`;
3. scores every submitted file against the pinned dataset revision, into
   `results/submissions/<task>.json`;
4. fails if a file misses released utterances, repeats a `seg_id` or has one the
   release does not have;
5. rebuilds `leaderboard/` and attaches it to the run for the reviewer.

Each failure names the file, and the line where a line is at fault. The
workflow runs from the pull request's own copy, so these checks catch mistakes,
not a pull request that rewrites them: a maintainer reads every pull request in
full before merging it.
After the merge, the maintainer regenerates the scores and the board with
`make submissions leaderboard` and commits `results/submissions/` and
`leaderboard/`.
