"""Multi-step knowledge-base sequences (single-step tests never ran these):
update -> update -> activate, activate -> rollback -> rebuild, and the same doc_id claimed by two files.
After every activation we check that every document that should be live is live."""
from datetime import datetime

from support_platform.security.rbac import Principal

POLICY = """---
doc_id: {doc_id}
title: {title}
doc_type: policy
policy_key: {key}
version: 1
product: all
region: global
access_level: public
effective_date: 2025-02-01
expiry_date: null
---
{body}
"""
ADMIN = Principal("admin-1", "admin")


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def add_policy(kb_dir, name, title, body):
    write(kb_dir / f"policies/{name}.md", POLICY.format(doc_id=f"policies/{name}", title=title, key=name, body=body))


def run_job(p):
    p.kb.request_update(Principal("system", "admin"))
    return p.kb.tick()


def window(clock, day=30):
    clock.set(datetime(2026, 10, day, 2, 30))          # inside the 02:00-04:00 maintenance window


def live_docs(p) -> set[str]:
    return set(p.store.manifest(p.store.active_id())["documents"])


def incoming_docs(p, kb_dir) -> set[str]:
    """Every document that should be live: the doc_ids of all valid files in the incoming folder."""
    from support_platform.kb.documents import load_document
    out = set()
    for f in kb_dir.rglob("*"):
        if f.is_file() and not f.name.endswith(".meta.yaml"):
            out.add(load_document(f, kb_dir).doc_id)
    return out


def test_two_approved_updates_before_one_window_keep_both_documents(platform, kb_dir, clock):
    before = live_docs(platform)
    add_policy(kb_dir, "gift_wrap", "Gift Wrap", "Gift wrapping costs $2.99 per item and is available at checkout.")
    assert any("approved" in e for e in run_job(platform))        # v2 approved, outside the window
    add_policy(kb_dir, "trade_in", "Trade-in", "Trade-in credit is offered for old phones in working condition.")
    assert any("approved" in e for e in run_job(platform))        # v3 approved, built on v2 (not on active v1)
    assert platform.store.get(3)["parent_version"] == 2
    window(clock)
    assert "activated v3" in platform.kb.tick()
    live = live_docs(platform)
    assert {"policies/gift_wrap", "policies/trade_in"} <= live     # the first update was not lost
    assert before <= live                                         # nothing that was live went missing
    assert live == incoming_docs(platform, kb_dir)                # exactly the valid files on disk
    # and the assistant really answers from both
    a = platform.assistant()
    from datetime import date
    who = Principal("cust-1", "customer")
    assert "2.99" in a.answer("How much is gift wrapping?", who, date(2026, 10, 30)).answer
    assert "Trade-in" in a.answer("Do you offer trade-in for old phones?", who, date(2026, 10, 30)).answer


def test_rollback_does_not_hide_a_documents_files_forever(platform, kb_dir, clock):
    add_policy(kb_dir, "gift_wrap", "Gift Wrap", "Gift wrapping costs $2.99 per item and is available at checkout.")
    run_job(platform)
    window(clock)
    platform.kb.tick()                                            # v2 active (has gift_wrap)
    assert "policies/gift_wrap" in live_docs(platform)
    assert platform.kb.rollback(ADMIN, "bad content reported") == 1
    assert "policies/gift_wrap" not in live_docs(platform)        # v1 is live again
    # an unrelated change triggers the next build: gift_wrap's file is unchanged on disk, but it is not in the
    # version being built on (v1), so it must be ingested again - not skipped as "already processed"
    add_policy(kb_dir, "trade_in", "Trade-in", "Trade-in credit is offered for old phones in working condition.")
    events = run_job(platform)
    assert any("approved" in e for e in events), events
    window(clock, day=31)
    platform.kb.tick()
    live = live_docs(platform)
    assert {"policies/gift_wrap", "policies/trade_in"} <= live
    rep = platform.store.manifest(platform.store.active_id())["build_report"]
    assert "policies/gift_wrap" in rep["added"]


def test_same_doc_id_in_two_files_is_a_conflict_not_an_overwrite(platform, kb_dir, clock):
    live_text = (kb_dir / "policies/shipping_policy.md").read_text(encoding="utf-8")
    write(kb_dir / "policies/shipping_copy.md", live_text.replace("Dispatch. Orders placed before 2 PM",
                                                                "Dispatch. Orders placed before 6 PM"))
    report = platform.pipeline.build_candidate("test")
    assert report.conflicts and report.conflicts[0]["doc_id"] == "policies/shipping_policy"
    assert set(report.conflicts[0]["files"]) == {"policies/shipping_policy.md", "policies/shipping_copy.md"}
    reasons = [q["reason"] for q in report.quarantined]
    assert sum("doc_id conflict" in r for r in reasons) == 2       # both files quarantined and reported
    assert report.candidate_version is None                      # nothing changed: no silent overwrite
    # the live answer is still the original wording
    from datetime import date
    ans = platform.assistant().answer("What time should I order by for same-day dispatch?",
                                      Principal("cust-1", "customer"), date(2026, 10, 29)).answer
    assert "2 PM" in ans and "6 PM" not in ans


def test_two_new_files_with_the_same_doc_id_neither_is_indexed(platform, kb_dir):
    add_policy(kb_dir, "gift_wrap", "Gift Wrap", "Gift wrapping costs $2.99 per item.")
    write(kb_dir / "policies/gift_wrap_v2.md", POLICY.format(doc_id="policies/gift_wrap", title="Gift Wrap",
                                                             key="gift_wrap", body="Gift wrapping is free."))
    report = platform.pipeline.build_candidate("test")
    assert report.conflicts and "policies/gift_wrap" not in report.added


def test_conflict_resolved_by_deleting_one_file_then_indexed(platform, kb_dir, clock):
    add_policy(kb_dir, "gift_wrap", "Gift Wrap", "Gift wrapping costs $2.99 per item.")
    write(kb_dir / "policies/gift_wrap_v2.md", POLICY.format(doc_id="policies/gift_wrap", title="Gift Wrap",
                                                             key="gift_wrap", body="Gift wrapping is free."))
    assert platform.pipeline.build_candidate("test").conflicts
    (kb_dir / "policies/gift_wrap_v2.md").unlink()
    (kb_dir / "policies/gift_wrap.md").write_text(POLICY.format(doc_id="policies/gift_wrap", title="Gift Wrap",
                                                                key="gift_wrap",
                                                                body="Gift wrapping costs $2.99 per item, at checkout."),
                                                  encoding="utf-8")
    report = platform.pipeline.build_candidate("test")
    assert not report.conflicts and "policies/gift_wrap" in report.added


def test_every_activation_keeps_every_document(platform, kb_dir, clock):
    """update, update, activate, rollback, update, activate - after each activation nothing is missing."""
    expected = set(live_docs(platform))
    for i, (name, body) in enumerate([("gift_wrap", "Gift wrapping costs $2.99 per item."),
                                      ("trade_in", "Trade-in credit is offered for old phones."),
                                      ("student", "Students get an extra 5% off laptops.")]):
        add_policy(kb_dir, name, name.replace("_", " ").title(), body)
        expected.add(f"policies/{name}")
        run_job(platform)
        if i == 1:
            continue                       # two updates queue up before the window
        window(clock, day=30 + (i > 1))
        platform.kb.tick()
        assert expected <= live_docs(platform), expected - live_docs(platform)
    platform.kb.rollback(ADMIN, "test")
    (kb_dir / "policies/student.md").write_text(POLICY.format(doc_id="policies/student", title="Student",
                                                              key="student", body="Students get an extra 5% off laptops and monitors."),
                                                encoding="utf-8")
    run_job(platform)
    clock.set(datetime(2026, 11, 2, 2, 30))
    platform.kb.tick()
    assert expected <= live_docs(platform), expected - live_docs(platform)
