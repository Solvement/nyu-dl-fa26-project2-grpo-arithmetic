"""Register validation-scored GRPO runs and submit the highest-scoring ready candidates."""

import argparse
import csv
import json
import re
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from reward import parse_answer
from .submission import verify

ROOT = Path(__file__).resolve().parents[1]
QUEUE = ROOT / "runs" / "kaggle_queue"
COMPETITION = "nyu-dl-f26-project-2"
CLOSE = datetime(2026, 12, 14, 4, 59, 59, tzinfo=timezone.utc)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def csv_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def register(name, step, val, test, eligible_at=None):
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", name) or step < 1:
        raise ValueError("Use a plain run name and a positive GRPO checkpoint step")
    validation = read(val / "config.json")
    tested = verify(test, ROOT / "test.csv")
    if (validation.get("adapter") != tested["adapter"] or Path(validation["data"]).name != "validation.csv"
            or validation.get("limit") or validation["backend"] != "hf" or validation["max_completion_length"] != 128):
        raise ValueError("Expected full HF validation and test from the same adapter")
    gold = csv_rows(ROOT / "validation.csv")
    traces = [json.loads(line) for line in (val / "traces.jsonl").read_text(encoding="utf-8").splitlines()]
    correct = 0
    if len(gold) != 300:
        raise ValueError("Expected 300 validation examples")
    for row, trace in zip(gold, traces, strict=True):
        if row["id"] != trace["id"] or row["expression"] != trace["expression"]:
            raise ValueError("Validation ID or expression mismatch")
        pred = parse_answer(trace["completion"])
        if pred != trace["prediction"]:
            raise ValueError("Saved prediction disagrees with fixed parser")
        correct += pred == int(row["answer"])
    if read(val / "stats.json")["accuracy"]["all"] != correct / 300:
        raise ValueError("Recorded and verified validation scores differ")
    record = {"name": name, "step": step, "correct": correct, "validation": str(val.resolve()),
              "test": str(test.resolve()), "sha256": tested["sha256"],
              "message": f"{name} step {step} val {correct}/300 ({correct/300:.2%})"}
    if eligible_at:
        release = datetime.fromisoformat(eligible_at)
        if release.tzinfo is None or release >= CLOSE:
            raise ValueError("An eligibility time needs a UTC offset and must precede closing")
        record["eligible_at"] = release.isoformat()
    path = QUEUE / f"{name}-step-{step}.json"
    if path.exists():
        previous = read(path)
        if any(previous[key] != record[key] for key in ("sha256", "correct", "message")):
            raise ValueError("An existing candidate with this name has different evidence")
        return
    write(path, record)


def cli(*args):
    executable = shutil.which("kaggle") or str(Path.home() / ".local" / "bin" / "kaggle.exe")
    result = subprocess.run([executable, "competitions", *args], capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or result.stdout.strip())
    return result.stdout.strip()


def remote_submissions():
    data = cli("submissions", COMPETITION, "--page-size", "200", "--format", "json")
    if data == "No submissions found":
        return []
    rows = json.loads(data)
    if not isinstance(rows, list):
        raise ValueError("Unexpected submission list response")
    return rows


def sync():
    records = {entry["message"]: entry for entry in (read(path) for path in QUEUE.glob("*.json"))}
    ledger = ROOT / "reports" / "kaggle_submissions.md"
    log = ROOT / "docs" / "implementation-codex.md"
    header = ["# Kaggle submissions", "",
              "The daily team limit is five. Candidate ordering uses full-validation exact match. Public scores are recorded after Kaggle scores each upload.", "",
              "| UTC submission date | Submission message | Validation | Public score | Kaggle reference | CSV SHA-256 |",
              "| --- | --- | ---: | ---: | ---: | --- |"]
    existing = ledger.read_text(encoding="utf-8").splitlines() if ledger.exists() else header
    rows = {line.split("|")[5].strip(): line for line in existing if re.match(r"^\| \d{4}-", line)}
    decisions = log.read_text(encoding="utf-8")
    for submitted in sorted(remote_submissions(), key=lambda row: str(row.get("date"))):
        msg = submitted["description"]
        if msg not in records:
            continue
        item = records[msg]
        ref = str(submitted["ref"])
        day = str(submitted["date"]).replace("T", " ").split(".")[0]
        score = submitted.get("publicScore")
        shown = score if score not in (None, "") else submitted.get("status", "pending")
        rows[ref] = f"| {day} | {msg} | {item['correct']}/300 | {shown} | {ref} | `{item['sha256']}` |"
        marker = f"Kaggle entry {ref}"
        if marker not in decisions:
            number = max(map(int, re.findall(r"^## C(\d+)", decisions, re.M)), default=0) + 1
            entry = (f"\n## C{number:02d} · {day[:10]} · {marker}\n\n"
                     f"- **Background and options.** A daily slot and a verified 600-row test file were available. "
                     "Eligible registered candidates were ordered by full-validation exact match.\n"
                     f"- **Choice and reasons.** Submit `{msg}` using the verified plain-greedy output. "
                     f"The checkpoint scored {item['correct']}/300 on validation.\n"
                     "- **Deferred.** Candidates awaiting evaluation enter the queue after verification. "
                     "The public score is recorded in the submission table and excluded from model selection.\n")
            with log.open("a", encoding="utf-8", newline="\n") as stream:
                stream.write(entry)
            decisions += entry
    if rows:
        ledger.write_text("\n".join([*header, *sorted(rows.values())]) + "\n", encoding="utf-8")


def drain():
    if datetime.now(timezone.utc) >= CLOSE:
        return
    records = sorted(((path, read(path)) for path in QUEUE.glob("*.json")),
                     key=lambda item: (-item[1]["correct"], item[1]["step"], item[1]["name"]))
    remote = {r.get("description"): r for r in remote_submissions()}
    for path, item in records:
        if item["message"] in remote or item.get("sent_at"):
            continue
        if item.get("eligible_at") and datetime.now(timezone.utc) < datetime.fromisoformat(item["eligible_at"]):
            continue
        quota = json.loads(cli("submission-limits", COMPETITION, "--json"))
        if int(quota.get("numAllowedNow", 0)) <= 0 or datetime.now(timezone.utc) >= CLOSE:
            return
        test = Path(item["test"])
        checked = verify(test, ROOT / "test.csv")
        if checked["sha256"] != item["sha256"]:
            raise ValueError("Test CSV changed after registration")
        # A crash after dispatch leaves a receipt for manual reconciliation
        # against Kaggle, preventing a duplicate request on the next invocation.
        if item.get("dispatching"):
            raise RuntimeError(f"Reconcile {item['message']} against Kaggle before retrying")
        item["dispatching"] = datetime.now(timezone.utc).isoformat()
        write(path, item)
        receipt = cli("submit", COMPETITION, "-f", str(test / "submission.csv"), "-m", item["message"])
        print(receipt, flush=True)
        item["sent_at"] = datetime.now(timezone.utc).isoformat()
        item["receipt"] = receipt
        write(path, item)


def publish_records():
    docs = ["docs/implementation-codex.md", "reports/kaggle_submissions.md"]
    def git(*args):
        return subprocess.run(["git", *args], cwd=ROOT, text=True, capture_output=True, check=True).stdout.strip()
    if git("branch", "--show-current") != "main":
        return
    changed = git("status", "--porcelain", "--", *docs)
    if changed:
        git("commit", "--only", "-m", "results: sync verified Kaggle submission records", "--", *docs)
    # Retry a previously failed push only when all outstanding commits are
    # restricted to the two published result records.
    paths = set(git("diff", "--name-only", "origin/main..HEAD").splitlines())
    if paths and paths <= set(docs):
        git("push", "origin", "main")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    candidate = actions.add_parser("register")
    candidate.add_argument("name")
    candidate.add_argument("step", type=int)
    candidate.add_argument("validation", type=Path)
    candidate.add_argument("test", type=Path)
    candidate.add_argument("--eligible-at", help="Earliest upload time, ISO 8601 with UTC offset")
    actions.add_parser("drain")
    actions.add_parser("scheduled")
    actions.add_parser("sync")
    args = parser.parse_args()
    QUEUE.mkdir(parents=True, exist_ok=True)
    if args.action == "register":
        register(args.name, args.step, args.validation, args.test, args.eligible_at)
    elif args.action == "sync":
        sync()
    else:
        # Windows releases a byte-range lock when the owning process exits.
        import msvcrt
        with (QUEUE / "drain.lock").open("a+b") as lock:
            lock.seek(0)
            try:
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError:
                return
            drain()
            sync()
            if args.action == "scheduled":
                publish_records()


if __name__ == "__main__":
    main()
