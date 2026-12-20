import json
import logging

from aichar.observability import new_trace, setup_logging


def test_json_log_has_trace_and_extra(tmp_path):
    setup_logging(tmp_path, "INFO", keep_days=3)
    try:
        tid = new_trace()
        logging.getLogger("aichar.test").info("message received len=%d", 5, extra={"chat": "console:private:1"})
        for h in logging.getLogger().handlers:
            h.flush()
        rows = [json.loads(l) for l in (tmp_path / "aichar.jsonl").read_text(encoding="utf-8").splitlines()]
        row = rows[-1]
        assert row["msg"] == "message received len=5" and row["trace"] == tid and row["level"] == "INFO"
        assert row["extra"] == {"chat": "console:private:1"}
        assert row["ts"].endswith("+00:00")  # the file always uses UTC
    finally:
        root = logging.getLogger()
        for h in list(root.handlers):
            h.close()
            root.removeHandler(h)


def test_setup_logging_twice_does_not_duplicate_handlers(tmp_path):
    setup_logging(tmp_path)
    setup_logging(tmp_path)
    try:
        assert len(logging.getLogger().handlers) == 2  # console + file
    finally:
        root = logging.getLogger()
        for h in list(root.handlers):
            h.close()
            root.removeHandler(h)
