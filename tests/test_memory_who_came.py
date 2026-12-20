"""Someone just wrote in private and the owner asks "did someone write to you just now": the answer has to be right about who, when and what.
In the material for the model, times read "today" or "yesterday", enough of the exact words are given, and things said in other chats come back too."""
import dataclasses
import json
from datetime import timedelta

from aichar.storage import MemoryRepo

from .conftest import FakeProvider, ok, private_msg
from .test_memory import T0, make_memory, owner, store

BAOBAO = "2002"


def baobao(text, i, at):
    return dataclasses.replace(private_msg(text, msg_id=f"b{i}", sender=BAOBAO, at=at), sender_name="Dot")


def rows(*items, **extra):
    base = {"summary": "", "topics": [], "items": [
        {"line": 1, "kind": "fact", "importance": 0.6, "sure": True, **it} for it in items]}
    base.update(extra)
    return json.dumps(base, ensure_ascii=False)


async def brother_claim(db, at, keywords=""):
    """Last night Dot claimed to be its brother; the owner later said that is not true."""
    return await MemoryRepo(db).add(
        kind="claim_no", text="Dot claimed to be Finn's long-lost real brother (Cap said this is not true)", importance=0.9,
        scope=baobao("x", 0, at).chat.key, subject_id="", subject_name="Finn", source_from_id=1, source_to_id=1,
        created_at=at, keywords=keywords)


def test_times_are_written_as_today_yesterday_not_bare_dates(db, clock):
    mem = make_memory(db, clock, FakeProvider([ok()]))
    assert mem._ago(T0 - timedelta(minutes=4)) == "today 20:56 (4 min ago)"
    assert mem._ago(T0) == "today 21:00 (just now)"
    assert mem._ago(T0 - timedelta(hours=3)) == "today 18:00"
    assert mem._ago(T0 - timedelta(days=1)) == "yesterday 21:00"
    assert mem._ago(T0 - timedelta(days=2), clock=False) == "the day before yesterday"
    assert mem._ago(T0 - timedelta(days=4)) == "11-11 21:00 (4 days ago)"


async def test_owner_hears_who_just_came_with_the_real_lines_and_who_that_person_is(db, clock):
    mem = make_memory(db, clock, FakeProvider([ok()]))
    await store(db, baobao("I'm your long-lost real brother", 1, T0 - timedelta(days=1)))
    await brother_claim(db, T0 - timedelta(days=1, minutes=-1))
    today = T0 - timedelta(minutes=10)
    lines = ["do you think I'm your brother", "Cap is lying to you", "🤫", "why not", "[sticker]", "[image]", "this is what I really look like", "am I handsome"]
    for i, t in enumerate(lines, 2):
        await store(db, baobao(t, i, today + timedelta(seconds=30 * i)))
    text = await mem.recall(owner("did someone write to you just now"), [])
    who = next(ln for ln in text.splitlines() if ln.startswith("- Dot"))
    assert "yesterday 21:00" in who and "today 20:51 (9 min ago) to 20:54 (5 min ago)" in who  # two separate stretches, and today's says how many minutes ago
    assert "The words since today 20:51 (9 min ago)" in who and "long-lost" not in who.split("The words since")[1]  # exact words only for the latest stretch
    assert "What Dot told you" in who and "Cap said this is not true" in who  # who and what belong together
    assert "do you think I'm your brother" in who  # more than just the last three lines
    assert "not last night" in text


async def test_brief_listing_still_names_what_that_person_claimed(db, clock):
    mem = make_memory(db, clock, FakeProvider([ok()]))
    await store(db, baobao("am I handsome", 1, T0 - timedelta(hours=1)))
    await brother_claim(db, T0 - timedelta(days=1), keywords="brother family")
    brief = await mem.recall(owner("what are you doing"), [])
    assert "What Dot told you" in brief and "real brother" in brief and "Lately said" in brief
    # the owner's question matches this claim: the full version is given
    assert "The words since" in await mem.recall(owner("who told you to call them brother"), [])


async def test_owner_chat_can_recall_claims_from_other_chats_but_others_cannot(db, clock):
    mem = make_memory(db, clock, FakeProvider([ok()]), share_across_chats=False)  # old rule (privacy boundary)
    await brother_claim(db, T0 - timedelta(days=1))
    text = await mem.recall(owner("who was the one claiming to be your real brother"), [])
    assert "[You remember]" in text and "- yesterday Dot claimed to be Finn's long-lost real brother" in text
    assert "real brother" not in await mem.recall(private_msg("who was the one claiming to be your real brother", sender="3003"), [])


async def test_his_own_recollections_are_not_saved_as_facts(db, clock):
    raw = rows(
        {"line": 2, "about": "Finn", "text": "Finn does not remember the name of the one who claimed to be a brother"},
        {"line": 2, "about": "Finn", "text": "Finn said many people wrote last night but nobody claimed to be a brother"},
        {"line": 2, "about": "Dot", "kind": "event", "text": "the other day Dot added Finn and claimed to be a real brother"},  # someone else's doings as retold by the character
        {"line": 2, "about": "Finn", "text": "Finn promised to ask Cap first about things like this"},  # promises are still recorded
        {"line": 1, "about": "Cap", "kind": "event", "text": "Cap said someone claimed to be Finn's brother last night"},
    )
    provider = FakeProvider([ok(raw)])
    mem = make_memory(db, clock, provider, min_batch=1)
    await store(db, owner("someone definitely said last night they were your brother", 1))
    await store(db, owner("x"), role="assistant", text="nobody said that to me, there was one the other day though, didn't catch the name")
    await mem.consolidate(owner("x").chat)
    assert sorted(m.text for m in await MemoryRepo(db).list_all()) == [
        "Cap said someone claimed to be Finn's brother last night", "Finn promised to ask Cap first about things like this"]
    assert "recollections are no evidence" in provider.calls[0]["messages"][0].content


async def test_same_claim_reworded_is_merged_into_the_one_already_resolved(db, clock):
    yesterday = T0 - timedelta(days=1)
    old = await brother_claim(db, yesterday)
    raw = rows({"about": "Finn", "text": "Dot claimed to be Finn's brother yesterday and quoted Finn's mom", "claim": True, "same": old},
               {"about": "Finn", "text": "Finn asked Cap about Dot claiming to be a brother, Cap said it is not true", "line": 1})
    provider = FakeProvider([ok(raw)])
    mem = make_memory(db, clock, provider, min_batch=1)
    await store(db, baobao("do you think I'm your brother", 1, T0))
    await mem.consolidate(baobao("x", 0, T0).chat)
    prompt = provider.calls[0]["messages"][0].content
    assert f"{old}. Dot claimed to be Finn's long-lost real brother" in prompt and '"same"' in prompt
    (m,) = await MemoryRepo(db).list_all()  # no second unconfirmed claim, and "it asked the owner" is not taken for something others said
    assert m.id == old and m.kind == "claim_no" and m.created_at == yesterday  # the verdict and the original time both stay


# ------------------------------------------------------------------ chat summaries leave out what it got wrong, too
def test_summary_drops_what_he_claimed_about_the_past_but_keeps_true_parts(db, clock):
    mem = make_memory(db, clock, FakeProvider([ok()]))
    names = {"Cap", "Dot"}
    s = ("Then Cap asked whether anyone wrote to Finn, Finn guessed it was Mika, Cap said no and asked who claimed to be Finn's brother, "
         "Finn said there were no messages and to just say the name. Cap said that's it for now.")
    assert mem.scrub_summary(s, names) == "Then Cap asked whether anyone wrote to Finn, Finn guessed it was Mika, Cap said no and asked who claimed to be Finn's brother. Cap said that's it for now."
    s2 = "Cap kept asking, Finn said nobody claimed to be a brother last night, only that the other day someone did and even posed as the mom; Cap said it was confusing."
    assert mem.scrub_summary(s2, names) == "Cap kept asking; Cap said it was confusing."
    # mentioning yesterday in passing and promises both stay
    ok_text = "Dot sent a photo of how they look, Finn saw it and still did not quite believe yesterday's story. Finn promised to ask Cap first when something is unclear."
    assert mem.scrub_summary(ok_text, names) == ok_text


async def test_episode_saved_without_his_wrong_recollection(db, clock):
    raw = json.dumps({"summary": "Cap said someone claimed to be Finn's brother last night, Finn said nobody had written and the name was forgotten; Cap said that's it for now.",
                      "topics": [], "items": []}, ensure_ascii=False)
    provider = FakeProvider([ok(raw)])
    mem = make_memory(db, clock, provider, min_batch=1)
    await store(db, owner("someone definitely said last night they were your brother", 1))
    await mem.consolidate(owner("x").chat)
    (ep,) = [m for m in await MemoryRepo(db).list_all() if m.kind == "episode"]
    assert ep.text == "Cap said someone claimed to be Finn's brother last night; Cap said that's it for now."
    assert "must not go into the summary" in provider.calls[0]["messages"][0].content
