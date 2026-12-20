"""Switching the reply model by hand: the router reads data/model_switch.json, the chosen model comes first, and errors still move on to the next one."""
import json
import os

from aichar.llm_router import ChatMessage, LLMError
from aichar.llm_router.router import LLMRouter
from aichar.storage import LLMCallRepo

from .conftest import FakeProvider, llm_config, ok

MSG = [ChatMessage("user", "you there?")]


def _router(db, clock, provider, switch_file=""):
    return LLMRouter(config=llm_config(["main", "spare"]), providers={"p": provider}, calls=LLMCallRepo(db),
                     clock=clock, switch_file=switch_file)


def _write(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")
    st = path.stat()  # two changes within a second may leave mtime as it was: move it forward so that the file is read again
    os.utime(path, (st.st_atime, st.st_mtime + 1 + len(path.read_text())))


async def test_no_file_uses_config(db, clock, tmp_path):
    p = FakeProvider([ok()])
    r = await _router(db, clock, p, str(tmp_path / "none.json")).complete("chat_reply", MSG)
    assert r.model_name == "main" and p.calls[0]["model"] == "main-id"


async def test_switch_takes_effect_without_restart(db, clock, tmp_path):
    f = tmp_path / "model_switch.json"
    p = FakeProvider([ok()])
    router = _router(db, clock, p, str(f))
    assert (await router.complete("chat_reply", MSG)).model_name == "main"
    _write(f, {"chat_reply": "spare"})
    assert (await router.complete("chat_reply", MSG)).model_name == "spare"
    _write(f, {})
    assert (await router.complete("chat_reply", MSG)).model_name == "main"


async def test_switched_model_failing_falls_back(db, clock, tmp_path):
    f = tmp_path / "model_switch.json"
    _write(f, {"chat_reply": "spare"})
    p = FakeProvider([LLMError("quota used up", retryable=False), ok()])
    r = await _router(db, clock, p, str(f)).complete("chat_reply", MSG)
    assert [c["model"] for c in p.calls] == ["spare-id", "main-id"] and r.model_name == "main"


async def test_bad_file_or_unknown_model_ignored(db, clock, tmp_path):
    f = tmp_path / "model_switch.json"
    p = FakeProvider([ok()])
    router = _router(db, clock, p, str(f))
    f.write_text("{broken", encoding="utf-8")
    assert (await router.complete("chat_reply", MSG)).model_name == "main"
    _write(f, {"chat_reply": "no-such-model", "no_such_task": "spare"})
    assert router.switched() == {}
    assert (await router.complete("chat_reply", MSG)).model_name == "main"


async def test_scripts_without_switch_file_ignore_it(db, clock, tmp_path):
    p = FakeProvider([ok()])
    router = _router(db, clock, p)  # a caller that passes no switch_file is not affected by the switch
    assert router.switched() == {} and (await router.complete("chat_reply", MSG)).model_name == "main"
