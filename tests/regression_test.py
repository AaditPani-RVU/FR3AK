"""Checks for bugs that once reached the demo. Run: python tests/regression_test.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi.testclient import TestClient

import server
from models.emotion_model import PLUTCHIK_EMOTIONS
from utils.parser import parse_conversation


def test_timestamps_stay_out_of_messages():
    for stamp in ("10:00", "09:05:00", "10:00:00::Mon:01:02:2024", "2024-02-01 10:00:00", "9:05 PM"):
        record = parse_conversation(f"Alice at {stamp} : See you at 5:30: ok").records[0]
        assert record.cleaned_message == "See you at 5:30: ok", (stamp, record.cleaned_message)
        assert record.timestamp.raw == stamp


def test_clock_only_messages_keep_file_order():
    parsed = parse_conversation("A at 23:59 : first\nB at 00:01 : second")
    assert [r.cleaned_message for r in parsed.records] == ["first", "second"]


def test_emotions_are_not_flattened():
    scores = server.get_analyzer().emotion_model.predict("I am so happy, this is wonderful!")
    assert max(scores, key=scores.get) == "joy" and scores["joy"] > 0.5, scores


def test_batch_matches_single():
    model = server.get_analyzer().emotion_model
    texts = ["hi", "I am scared about this outage and what it means for me.", ""]
    for text, batched in zip(texts, model.predict_batch(texts)):
        single = model.predict(text)
        assert all(abs(single[e] - batched[e]) < 1e-4 for e in PLUTCHIK_EMOTIONS)


def test_api():
    client = TestClient(server.app)
    sample = (server.static_dir / "sample_conversation.txt").read_bytes()
    ok = client.post("/api/analyze", files={"file": ("s.txt", sample)})
    assert ok.status_code == 200 and len(ok.json()["insights"]) == 4
    assert ok.json()["analysis"]["model_failures"] == 0
    assert client.post("/api/analyze", files={"file": ("s.json", b"{bad")}).status_code == 422
    assert client.post("/api/analyze", files={"file": ("s.txt", b"")}).status_code == 422


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
