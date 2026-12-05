"""Quality gate run on every candidate KB version before it can be activated.

Metrics (computed on config/eval_set.yaml):
  accuracy  - share of cases where the assistant cited the expected document
              (or returned the expected refusal / clarification) and respected
              must_contain / must_not_contain checks
  grounding - share of answered cases where every sentence was grounded and cited
  retrieval - mean retrieval score of answered cases (reported, informational)
A candidate is rejected if it falls below the absolute minimums OR regresses
against the currently active version by more than ``max_regression``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import yaml

from ..rag.assistant import KnowledgeAssistant
from ..rag.index import VectorIndex
from ..security.rbac import Principal


@dataclass
class QualityReport:
    accuracy: float
    grounding: float
    retrieval: float
    cases: int
    failures: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"accuracy": self.accuracy, "grounding": self.grounding, "retrieval": self.retrieval,
                "cases": self.cases, "failures": self.failures}


def load_eval_set(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    return data.get("cases", [])


def evaluate(index: VectorIndex, cfg, cases: list[dict], today: date) -> QualityReport:
    assistant = KnowledgeAssistant(index, cfg, llm=None)  # deterministic: gate never depends on an external LLM
    ok = grounded = answered = 0
    retrieval_scores = []
    failures = []
    for case in cases:
        principal = Principal("quality-gate", case.get("role", "customer"))
        as_of = date.fromisoformat(case["as_of"]) if case.get("as_of") else None
        res = assistant.answer(case["question"], principal, today, region=case.get("region"), as_of=as_of)
        passed = True
        reason = ""
        if "expect_status" in case and res.status != case["expect_status"]:
            passed, reason = False, f"status {res.status} != {case['expect_status']}"
        if case.get("expect_doc"):
            cited = [c.doc_id for c in res.citations]
            if res.status != "answered" or not cited or not cited[0].startswith(case["expect_doc"]):
                passed, reason = False, f"cited {cited or res.status} != {case['expect_doc']}"
        text = res.answer.lower()
        for s in case.get("must_contain", []) or []:
            if str(s).lower() not in text:
                passed, reason = False, f"missing '{s}'"
        for s in case.get("must_not_contain", []) or []:
            if str(s).lower() in text:
                passed, reason = False, f"contains forbidden '{s}'"
        if res.status == "answered":
            answered += 1
            retrieval_scores.append(res.retrieval_score)
            if res.citations and res.grounding >= 0.999:
                grounded += 1
        ok += passed
        if not passed:
            failures.append({"question": case["question"], "reason": reason})
    n = len(cases) or 1
    return QualityReport(round(ok / n, 3), round(grounded / answered, 3) if answered else 0.0,
                         round(sum(retrieval_scores) / len(retrieval_scores), 3) if retrieval_scores else 0.0,
                         len(cases), failures)


def gate(candidate: QualityReport, active: QualityReport | None, cfg) -> tuple[bool, str]:
    min_acc = float(cfg.get("knowledge_base.quality_gate.min_accuracy", 0.8))
    min_gr = float(cfg.get("knowledge_base.quality_gate.min_grounding", 0.9))
    max_reg = float(cfg.get("knowledge_base.quality_gate.max_regression", 0.0))
    if candidate.accuracy < min_acc:
        return False, f"accuracy {candidate.accuracy} < minimum {min_acc}"
    if candidate.grounding < min_gr:
        return False, f"grounding {candidate.grounding} < minimum {min_gr}"
    if active is not None:
        if candidate.accuracy < active.accuracy - max_reg:
            return False, f"accuracy regressed {active.accuracy} -> {candidate.accuracy}"
        if candidate.grounding < active.grounding - max_reg:
            return False, f"grounding regressed {active.grounding} -> {candidate.grounding}"
    return True, "passed"
