"""Picture size by shape. Does not call a real service."""
from aichar.core.config import WorkConfig
from aichar.work import service as ws
from aichar.work.make import IMAGE_SPEC


class Svc:
    _size_for = ws.WorkService._size_for

    def __init__(self, **cfg):
        self._cfg = WorkConfig(**cfg)


def test_shape_picks_the_size():
    s = Svc()
    assert s._size_for("portrait") == "1536x2048"
    assert s._size_for("landscape picture") == "2048x1536"
    assert s._size_for("square") == "2048x2048"
    assert s._size_for("") == "2048x2048"  # square if nothing is given
    assert s._size_for("whatever") == "2048x2048"


def test_falls_back_to_image_size_when_not_configured():
    s = Svc(image_sizes={}, image_size="1024x1024")
    assert s._size_for("portrait") == "1024x1024"


def test_spec_asks_for_the_shape():
    assert "shape" in IMAGE_SPEC


async def test_big_size_failure_retries_with_the_default(monkeypatch):
    calls = []

    async def fake(base, key, model, prompt, size, timeout_s=300):
        calls.append(size)
        if size != "1024x1024":
            raise RuntimeError("network error")
        return b"png"

    monkeypatch.setattr(ws, "draw_image", fake)
    monkeypatch.setattr("aichar.core.config.read_secret", lambda name: "x")
    s = Svc(image_size="1024x1024")
    s._drawer = None
    assert await ws.WorkService._draw(s, "a cat", "portrait") == b"png"
    assert calls == ["1536x2048", "1024x1024"]

