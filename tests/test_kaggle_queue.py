from datetime import datetime, timedelta, timezone

from grpo_arith import kaggle_queue as queue


def test_drain_uses_validation_rank_and_live_quota(tmp_path, monkeypatch):
    monkeypatch.setattr(queue, "QUEUE", tmp_path)
    monkeypatch.setattr(queue, "CLOSE", datetime.now(timezone.utc) + timedelta(days=1))
    monkeypatch.setattr(queue, "remote_submissions", lambda: [])
    monkeypatch.setattr(queue, "verify", lambda *_: {"sha256": "verified"})
    sent = []

    def cli(command, *args):
        if command == "submission-limits":
            return '{"numAllowedNow": 0}' if sent else '{"numAllowedNow": 1}'
        assert command == "submit"
        sent.append(args[-1])
        return "accepted"

    monkeypatch.setattr(queue, "cli", cli)
    for name, correct in (("weak", 140), ("strong", 220)):
        queue.write(tmp_path / f"{name}.json", {"name": name, "correct": correct, "step": 5,
                    "sha256": "verified", "message": name, "test": str(tmp_path)})
    queue.drain()
    queue.drain()
    assert sent == ["strong"]
