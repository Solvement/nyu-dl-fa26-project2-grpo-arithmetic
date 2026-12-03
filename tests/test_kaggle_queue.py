from grpo_arith import kaggle_queue as queue


def test_local_candidate_list_is_ranked_by_validation(tmp_path, monkeypatch):
    monkeypatch.setattr(queue, "QUEUE", tmp_path)
    for name, correct in (("weak", 140), ("strong", 220)):
        queue.write(tmp_path / f"{name}.json", {"name": name, "correct": correct, "step": 5})
    assert [r["name"] for r in queue.candidates()] == ["strong", "weak"]
