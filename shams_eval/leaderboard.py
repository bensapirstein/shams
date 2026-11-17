"""The leaderboard: one table per task, built from the scored results.

    shams-eval leaderboard                 # results/*.json -> leaderboard/

Nothing is scored here. The scorer (``shams-eval score``) writes
``results/<task>.json``; this module reads those files and lays them out, so a
number on the page is a number in the results file. Per task it prints the
primary metric overall, any further metric the task has, and the primary metric
per variety, under the task's primary normalization, best system first. A system
the paper footnotes (``report/names.FOOTNOTES``) keeps its place by score but
takes no rank, as it takes no bold in the paper's tables. The JSON carries every
normalization and metric the results hold.

Before it writes anything it checks the inputs and reports every problem at
once (``--check-files`` runs the line and metadata checks alone, before scoring):

* each ``predictions/<task>/<key>.jsonl`` is well-formed JSON Lines, every
  record has a ``seg_id`` and a hypothesis field, and the file covers the whole
  release once;
* the results hold exactly the prediction files that exist, so a file added by a
  pull request is not shown from a stale results file;
* every system has a name and a type: from ``report/names.py`` for the released
  systems, from ``<key>.meta.json`` beside the file for a submitted one;
* a submitted system's key uses letters, digits, ``-`` and ``.`` only;
* every result was scored against the same dataset revision.

Released systems live in ``predictions/<task>/`` and are scored into
``results/<task>.json``, which also feeds the paper's tables. Submitted systems
live in ``predictions/submissions/<task>/`` and are scored into
``results/submissions/<task>.json`` (``make submissions``), so they never reach
the paper. The board shows both, and marks a submitted system as such.

The scorer skips a malformed line without complaint. A leaderboard row has to
mean "this file, in full", so the check lives here.
"""
from __future__ import annotations

import html
import json
import re
from pathlib import Path

from .report import names
from .tiers import TASKS

GENERATED_BY = "shams-eval leaderboard (shams_eval/leaderboard.py); do not edit by hand"

#: ``type`` values a submission may give in its metadata, and what the board
#: prints. The same five labels ``report/names.py`` uses for the released systems.
TYPES = {
    "base-zero-shot": "Base zero-shot",
    "prompted-zero-shot": "Prompted zero-shot",
    "fine-tuned": "Fine-tuned",
    "task-trained": "Task-trained",
    "rule-based": "Rule-based",
}
REQUIRED_META = ("name", "type", "url")

#: The key rule of SUBMITTING.md: a submitted system's key (its file name
#: without ``.jsonl``) uses letters, digits, ``-`` and ``.`` only.
SUBMISSION_KEY = re.compile(r"[A-Za-z0-9.-]+")
OPTIONAL_META = ("note",)

#: Metric names for the page where ``report/names.METRIC`` is too short: A2P's
#: capped CER is a different quantity from G2P's CER and the page says so.
METRIC_LONG = {"cer_capped": "capped CER"}

#: Footnote marks, handed out in table order. A table with more footnoted
#: systems than marks is an error, not a silently unmarked row.
MARKS = ("*", "†", "‡")


class LeaderboardError(Exception):
    """The inputs are not fit to publish. ``args[0]`` lists every problem."""


def _metric(m: str) -> str:
    return METRIC_LONG.get(m, names.METRIC[m])


# --- inputs ---------------------------------------------------------------

def _file_problems(path: Path, task) -> list[str]:
    """Malformed lines in one prediction file, as readable messages."""
    out: list[str] = []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError) as exc:
        return [f"{path.name}: cannot be read as UTF-8 text ({exc})"]
    for i, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError as exc:
            out.append(f"{path.name} line {i}: not valid JSON ({exc.msg})")
            continue
        if not isinstance(rec, dict) or not rec.get("seg_id"):
            out.append(f"{path.name} line {i}: no \"seg_id\"")
        elif task.hypothesis(rec) is None:
            out.append(f"{path.name} line {i}: none of the hypothesis fields "
                       f"{list(task.prediction_fields)} is present")
        if len(out) >= 5:
            out.append(f"{path.name}: more problems not listed")
            break
    return out


def _meta(path: Path, key: str, task: str, submitted: bool = False
          ) -> tuple[dict | None, list[str]]:
    """A system's name, type, url and note, and the problems found reading them.

    A released system may take them from ``report/names.py``; a submitted one
    has to bring its own."""
    meta_path = path.with_name(f"{key}.meta.json")
    if meta_path.exists():
        try:
            raw = json.loads(meta_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            return None, [f"{meta_path.name}: not valid JSON ({exc})"]
        if not isinstance(raw, dict):
            return None, [f"{meta_path.name}: must be a JSON object"]
        problems = [f"{meta_path.name}: missing \"{f}\"" for f in REQUIRED_META
                    if not str(raw.get(f, "")).strip()]
        unknown = sorted(set(raw) - set(REQUIRED_META) - set(OPTIONAL_META))
        problems += [f"{meta_path.name}: unknown field \"{f}\"" for f in unknown]
        problems += [f"{meta_path.name}: \"{f}\" must be a string"
                     for f in (*REQUIRED_META, *OPTIONAL_META)
                     if f in raw and not isinstance(raw[f], str)]
        if problems:
            return None, problems
        if raw.get("type") and raw["type"] not in TYPES:
            problems.append(f"{meta_path.name}: \"type\" must be one of {sorted(TYPES)}")
        if raw.get("url") and not str(raw["url"]).startswith("https://"):
            problems.append(f"{meta_path.name}: \"url\" must start with https://")
        if problems:
            return None, problems
        return {"system": raw["name"].strip(), "type": TYPES[raw["type"]],
                "url": raw["url"], "note": str(raw.get("note", "")).strip()}, []

    known = {} if submitted else names.info(key, task)
    if not known:
        return None, [f"{key}.jsonl: {meta_path.name} is missing"
                      + ("" if submitted else " and no system is registered under this name")]
    return {"system": known["display"], "type": known["regime"],
            "url": known.get("url", ""), "note": ""}, []


def _inspect(root: Path) -> tuple[dict[str, list[tuple[Path, dict | None, bool]]], list[str]]:
    """Every prediction file with its metadata, and the problems in the files alone.

    Each file comes with a flag that says whether it is a submission. Needs no
    results, so it can run before the scorer and give a clear message for a file
    the scorer would reject with a traceback.
    """
    found: dict[str, list[tuple[Path, dict | None, bool]]] = {}
    problems: list[str] = []
    for key, task in TASKS.items():
        found[key] = []
        for submitted, sub in ((False, Path(key)), (True, Path("submissions") / key)):
            for f in sorted((root / "predictions" / sub).glob("*.jsonl")):
                where = f"predictions/{sub}"
                if submitted and not SUBMISSION_KEY.fullmatch(f.stem):
                    problems.append(f"{where}/{f.name}: the key \"{f.stem}\" may use "
                                    "letters, digits, - and . only")
                problems += [f"{where}/{p}" for p in _file_problems(f, task)]
                meta, meta_problems = _meta(f, f.stem, key, submitted)
                problems += [f"{where}/{p}" for p in meta_problems]
                found[key].append((f, meta, submitted))
    return found, problems + _stray_submission_files(root)


def _stray_submission_files(root: Path) -> list[str]:
    """Paths under ``predictions/submissions/`` that are not a submission's two files.

    A submission adds ``<task>/<key>.jsonl`` and ``<task>/<key>.meta.json``, both
    regular files. Anything else there is reported, so it is not merged unseen."""
    base = root / "predictions" / "submissions"
    if not base.is_dir():
        return []
    problems = []
    for path in sorted(base.rglob("*")):
        rel = path.relative_to(root).as_posix()
        parts = path.relative_to(base).parts
        if path.is_symlink():
            problems.append(f"{rel}: a symbolic link; add the file itself")
        elif path.is_dir():
            if len(parts) > 1 or parts[0] not in TASKS:
                problems.append(f"{rel}: not a task folder ({', '.join(TASKS)})")
        elif len(parts) != 2 or parts[0] not in TASKS:
            problems.append(f"{rel}: a submission's files go in <task>/")
        elif path.name.endswith(".meta.json"):
            if not path.with_name(path.name[:-len(".meta.json")] + ".jsonl").exists():
                problems.append(f"{rel}: no .jsonl file of the same key beside it")
        elif path.suffix != ".jsonl":
            problems.append(f"{rel}: not a .jsonl or .meta.json file")
    return problems


def check_files(root: Path) -> None:
    """Raise :class:`LeaderboardError` if a prediction file or its metadata is malformed."""
    _, problems = _inspect(root)
    if problems:
        raise LeaderboardError("\n".join(f"  - {p}" for p in problems))


def _load(root: Path) -> tuple[dict, list[str]]:
    """Results joined to system metadata, per task, and every problem found."""
    found, problems = _inspect(root)
    tasks: dict[str, list[dict]] = {}
    for key in TASKS:
        rows = []
        for submitted in (False, True):
            group = [(f, m) for f, m, sub in found[key] if sub == submitted]
            sub_dir = f"submissions/{key}" if submitted else key
            res_rel = f"results/submissions/{key}.json" if submitted else f"results/{key}.json"
            hint = "make submissions" if submitted else f"make {key}"
            results_path = root / res_rel
            if not results_path.exists():
                if group or not submitted:
                    problems.append(f"{res_rel} is missing; run `{hint}`")
                continue
            results = json.loads(results_path.read_text(encoding="utf-8"))
            scored = {r["provenance"]["file"]: r for r in results}
            files = {f.name for f, _ in group}
            for name in sorted(files - set(scored)):
                problems.append(f"predictions/{sub_dir}/{name} is not in {res_rel}; "
                                f"run `{hint}`")
            for name in sorted(set(scored) - files):
                problems.append(f"{res_rel} scores {name}, which is not in "
                                f"predictions/{sub_dir}/")
            for f, meta in group:
                res = scored.get(f.name)
                if res is None:
                    continue
                prov = res["provenance"]
                for field, what in (("missing_from_predictions",
                                     "released utterances missing"),
                                    ("unknown_seg_ids", "seg_ids not in the release"),
                                    ("duplicate_seg_ids", "repeated seg_ids")):
                    if prov[field]:
                        problems.append(f"predictions/{sub_dir}/{f.name}: "
                                        f"{len(prov[field])} {what} (first: {prov[field][0]})")
                if meta is not None:
                    rows.append({"key": f.stem, "result": res, "meta": meta,
                                 "submitted": submitted})
        keys = [r["key"] for r in rows]
        for k in sorted({k for k in keys if keys.count(k) > 1}):
            problems.append(f"predictions/submissions/{key}/{k}.jsonl: the key is already "
                            f"used by a released system of this task")
        tasks[key] = rows
    revisions = {row["result"]["provenance"]["dataset"]
                 for rows in tasks.values() for row in rows}
    if len(revisions) > 1:
        problems.append("results were scored against different datasets: "
                        + "; ".join(sorted(revisions)))
    return tasks, problems


# --- the board ------------------------------------------------------------

def _task_block(key: str, rows: list[dict]) -> dict:
    task = TASKS[key]
    norms = list(task.scored_normalization_tiers)
    metrics = list(task.scored_metrics)
    primary_norm, primary = norms[0], metrics[0]
    varieties = [v for v in names.VARIETY
                 if all(v in r["result"]["by"]["subdialect"] for r in rows)]
    entries = []
    for row in rows:
        res = row["result"]
        scores = {n: {m: {"overall": res["overall"][n][m]["rate"],
                          "subdialect": {v: res["by"]["subdialect"][v][n][m]["rate"]
                                         for v in varieties}}
                      for m in metrics} for n in norms}
        entries.append({"model_key": row["key"], **row["meta"],
                        "submitted": row["submitted"],
                        "footnote": ("" if row["submitted"]
                                     else names.footnote(row["key"], key)),
                        "n": res["n"], "scores": scores})
    entries.sort(key=lambda e: (e["scores"][primary_norm][primary]["overall"], e["system"]))
    marked = [e for e in entries if e["footnote"]]
    if len(marked) > len(MARKS):
        raise LeaderboardError(f"{key}: {len(marked)} systems need a footnote and only "
                               f"{len(MARKS)} marks are defined")
    # A footnoted system is not what the rest of the table is: the paper leaves
    # it out of the best-per-row comparison, so the board leaves it out of the
    # rank. It keeps its place by score, with no rank number.
    ranks = iter(range(1, len(entries) + 1))
    for e in entries:
        e["rank"] = None if e["footnote"] else next(ranks)
    for e, mark in zip(marked, MARKS, strict=False):
        e["mark"] = mark
    return {"task": key, "name": names.TASK[key], "metric": primary,
            "metrics": metrics, "normalization": primary_norm, "normalizations": norms,
            "lower_is_better": True, "varieties": varieties, "entries": entries}


def build_board(root: Path) -> dict:
    """The leaderboard as a dict; raises :class:`LeaderboardError` on bad inputs."""
    tasks, problems = _load(root)
    if problems:
        raise LeaderboardError("\n".join(f"  - {p}" for p in problems))
    dataset = next((r["result"]["provenance"]["dataset"]
                    for rows in tasks.values() for r in rows), "")
    return {"generated_by": GENERATED_BY, "dataset": dataset,
            "tasks": {k: _task_block(k, rows) for k, rows in tasks.items()}}


# --- the page -------------------------------------------------------------

CSS = """
:root{--bg:#fff;--fg:#1b1b1f;--mute:#62626b;--line:#d9d9e0;--head:#f3f3f7;--link:#1a4fa3}
@media (prefers-color-scheme:dark){:root{--bg:#16161a;--fg:#e8e8ee;--mute:#9a9aa6;
--line:#33333b;--head:#202026;--link:#8db4f2}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);
font:16px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:64rem;margin:0 auto;padding:1.5rem 1rem 3rem}
a{color:var(--link)}
h1{font-size:1.6rem;margin:0 0 .25rem}
h2{font-size:1.25rem;margin:2.5rem 0 .25rem}
p{margin:.4rem 0}
.mute{color:var(--mute);font-size:.9rem}
nav a{margin-right:1rem}
.wrap{overflow-x:auto;margin-top:.75rem}
table{border-collapse:collapse;width:100%;font-size:.92rem;font-variant-numeric:tabular-nums}
th,td{padding:.4rem .6rem;border-bottom:1px solid var(--line);text-align:right;
white-space:nowrap}
th{background:var(--head);font-weight:600}
th:nth-child(-n+3),td:nth-child(-n+3){text-align:left}
td.main{font-weight:700}
ul.notes{font-size:.88rem;color:var(--mute);padding-left:1.2rem;margin:.5rem 0}
code{font-size:.88em}
"""


def _pct(x: float) -> str:
    return f"{x * 100:.1f}"


def _table(block: dict) -> str:
    norm = block["normalization"]
    metrics, primary = block["metrics"], block["metric"]
    entries, varieties = block["entries"], block["varieties"]
    head = ["<th>#</th><th>System</th><th>Type</th>"]
    head += [f"<th>{html.escape(_metric(m))}</th>" for m in metrics]
    head += [f"<th>{html.escape(names.VARIETY[v])}</th>" for v in varieties]
    group = (f"<tr><th colspan=\"3\"></th><th colspan=\"{len(metrics)}\">Overall</th>"
             f"<th colspan=\"{len(varieties)}\">{html.escape(_metric(primary))} by variety</th>"
             "</tr>")
    rows = []
    for e in entries:
        name = html.escape(e["system"])
        if e["url"]:
            name = f"<a href=\"{html.escape(e['url'], quote=True)}\">{name}</a>"
        if e.get("mark"):
            name += f"<sup>{e['mark']}</sup>"
        rank = "&ndash;" if e["rank"] is None else e["rank"]
        cells = [f"<td>{rank}</td>", f"<td>{name}</td>",
                 f"<td>{html.escape(e['type'])}"
                 f"{' (submitted)' if e['submitted'] else ''}</td>"]
        for m in metrics:
            cls = " class=\"main\"" if m == primary else ""
            cells.append(f"<td{cls}>{_pct(e['scores'][norm][m]['overall'])}</td>")
        for v in varieties:
            cells.append(f"<td>{_pct(e['scores'][norm][primary]['subdialect'][v])}</td>")
        rows.append("<tr>" + "".join(cells) + "</tr>")
    return ("<div class=\"wrap\"><table>\n<thead>" + group + "<tr>" + "".join(head)
            + "</tr></thead>\n<tbody>\n" + "\n".join(rows) + "\n</tbody></table></div>")


def _section(block: dict) -> str:
    key = block["task"]
    task = TASKS[key]
    metric = _metric(block["metric"])
    others = ", ".join(_metric(m) for m in block["metrics"][1:])
    n = block["entries"][0]["n"] if block["entries"] else 0
    sentence = (f"{task.source} to {task.target}. Ranked by {metric}, lower is better, "
                f"under the <code>{html.escape(block['normalization'])}</code> "
                f"normalization; {n:,} utterances per system.")
    if others:
        sentence = sentence[:-1] + f"; {others} is shown beside it."
    notes = "".join(f"<li><sup>{e['mark']}</sup> Not ranked. "
                    f"{html.escape(e['footnote'])}</li>"
                    for e in block["entries"] if e.get("mark"))
    notes += "".join(f"<li>{html.escape(e['system'])}: {html.escape(e['note'])}</li>"
                     for e in block["entries"] if e["note"])
    return (f"<section id=\"{key}\">\n<h2>{html.escape(block['name'])}</h2>\n"
            f"<p class=\"mute\">{sentence}</p>\n{_table(block)}\n"
            + (f"<ul class=\"notes\">{notes}</ul>\n" if notes else "") + "</section>")


def render_html(board: dict) -> str:
    dataset = html.escape(board["dataset"])
    nav = " ".join(f"<a href=\"#{k}\">{html.escape(b['name'])}</a>"
                   for k, b in board["tasks"].items())
    return (
        "<!doctype html>\n"
        f"<!-- Generated by {html.escape(GENERATED_BY)} -->\n"
        "<html lang=\"en\"><head><meta charset=\"utf-8\">\n"
        "<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">\n"
        "<title>SHAMS Leaderboard</title>\n"
        f"<style>{CSS}</style></head>\n<body><main>\n"
        "<h1>SHAMS Leaderboard</h1>\n"
        "<p>Levantine Arabic ASR, diacritization, G2P and A2P, scored with "
        "<a href=\"https://github.com/bensapirstein/shams\">shams-eval</a> on the "
        "<a href=\"https://huggingface.co/datasets/shams-nlp/shams\">SHAMS</a> benchmark "
        "(<a href=\"https://arxiv.org/abs/2610.01427\">paper</a>).</p>\n"
        f"<p class=\"mute\">Scored against <code>{dataset}</code>. Every score is an error "
        "rate in percent computed from the system's prediction file in the "
        "repository; it is not self-reported. To add a system, see "
        "<a href=\"https://github.com/bensapirstein/shams/blob/main/SUBMITTING.md\">"
        "SUBMITTING.md</a>.</p>\n"
        f"<nav>{nav}</nav>\n"
        + "\n".join(_section(b) for b in board["tasks"].values())
        + "\n</main></body></html>\n")


def write(root: Path, out_dir: Path) -> list[Path]:
    """Build the board from ``root`` and write ``leaderboard.json`` and ``index.html``."""
    board = build_board(root)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [out_dir / "leaderboard.json", out_dir / "index.html"]
    paths[0].write_text(json.dumps(board, ensure_ascii=False, indent=2) + "\n",
                        encoding="utf-8")
    paths[1].write_text(render_html(board), encoding="utf-8")
    return paths
