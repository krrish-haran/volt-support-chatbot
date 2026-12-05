"""Symptom-based diagnosis: narrow a problem down with one or two questions, then answer from the manual section
for the most likely cause.

The flows are data (``dataset/diagnosis/symptom_flows.yaml``): symptom -> questions -> causes, where each cause
names the troubleshooting-manual sections that fix it. This module only decides *which* sections to read; the
answer itself is retrieved from the knowledge base and cited (``KnowledgeAssistant.answer(..., only_docs=...)``),
so a diagnosis can never state a fix that is not in the manuals.

Issue memory: the conversation's current issue (product, symptom, the customer's answers, causes already tried,
open/solved) is kept in the session state as ``state["issue"]`` so that "it's still not working" moves on to the
next most likely cause instead of repeating the first answer, and a ticket raised later carries the diagnosis.
"""
from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_FLOWS = ROOT / "dataset" / "diagnosis" / "symptom_flows.yaml"
DEFAULT_PRODUCTS = ROOT / "dataset" / "amazon_reviews_2023" / "products.csv"

# "it worked" / "still not working" - answers to "Did this fix it?" and the feedback buttons
SOLVED = re.compile(r"^\s*(yes|yeah|yep|yup|it (worked|works)|that (worked|fixed it|solved it|helped)|fixed|solved|"
                    r"working now|works now|all good|perfect|great,? (it|that) (works|worked)|haan|ha|ji|hogaya|ho gaya|"
                    r"sí|si|funcionó|oui|ça marche|ça a marché)\b|^\s*(हाँ|हां|जी)", re.I)
NOT_SOLVED = re.compile(r"^\s*(no|nope|nah|not really|not yet|didn'?t (work|help|fix)|did not (work|help|fix)|that didn'?t|"
                        r"still (not|no|the same|broken|disconnect|dropping|nothing|doesn'?t|won'?t|isn'?t|can'?t)|"
                        r"(it'?s|it is) still|same (problem|issue)|nahi|nahin|abhi bhi|ab bhi|todavía no|sigue|"
                        r"non|toujours pas)\b|^\s*(नहीं|अभी भी)|\b(still|again) (not working|the same|disconnect\w*|"
                        r"dropping|no sound|not detected|not charging|offline|no internet)\b|\bdidn'?t (work|help|fix)\b|"
                        r"\bstill (doesn'?t|won'?t|isn'?t|can'?t|has no)\b", re.I)
# numbers and ordinal words only ("one" is not used: "only one device" is an answer, not "option 1")
ORDINAL = [(0, r"^\W*(1|option 1|first|the first|1st|pehla|primero|premier)\W*$|^\W*पहला"),
           (1, r"^\W*(2|option 2|second|the second|2nd|doosra|dusra|segundo|deuxième)\W*$|^\W*दूसरा"),
           (2, r"^\W*(3|option 3|third|the third|3rd|teesra|tercero|troisième)\W*$|^\W*तीसरा")]


@dataclass
class Step:
    """What the diagnoser wants to do next: ask a question, or answer for a cause."""
    kind: str                     # "ask" | "leaf"
    flow: dict
    node_id: str
    node: dict


class Diagnoser:
    def __init__(self, flows_path: Path | str | None = None, products_csv: Path | str | None = None):
        path = Path(flows_path or DEFAULT_FLOWS)
        data = yaml.safe_load(path.read_text(encoding="utf-8")) if path.exists() else {}
        self.groups: dict = data.get("groups") or {}
        self.flows: list[dict] = data.get("flows") or []
        for f in self.flows:
            f["_rx"] = re.compile(f["symptom"], re.I)
        self.sub_category: dict[str, str] = {}
        pcsv = Path(products_csv or DEFAULT_PRODUCTS)
        if pcsv.exists():
            with pcsv.open(encoding="utf-8") as fh:
                for row in csv.DictReader(fh):
                    self.sub_category[row["product_key"]] = row.get("sub_category") or ""

    # ------------------------------------------------------------------ matching
    def groups_of_product(self, product: str | None) -> set[str]:
        sub = self.sub_category.get(product or "", "")
        return {g for g, spec in self.groups.items()
                if sub and any(s.lower() in sub.lower() for s in spec.get("sub_categories", []))}

    def groups_in_text(self, text: str) -> set[str]:
        low = (text or "").lower()
        return {g for g, spec in self.groups.items()
                if any(re.search(rf"\b{re.escape(w)}\b", low) for w in spec.get("words", []))}

    def match(self, text: str, product: str | None = None) -> dict | None:
        """The flow for a described symptom, if the product (or the words used) belongs to the flow's group."""
        groups = self.groups_of_product(product) if product and product in self.sub_category else set()
        if not groups:
            groups = self.groups_in_text(text)
        for f in self.flows:
            if f["_rx"].search(text or "") and f["group"] in groups:
                return f
        return None

    def flow(self, flow_id: str) -> dict | None:
        return next((f for f in self.flows if f["id"] == flow_id), None)

    # ------------------------------------------------------------------ walking a flow
    def start(self, flow: dict) -> Step:
        return self.step(flow, flow["start"])

    def step(self, flow: dict, node_id: str) -> Step:
        if node_id in flow.get("nodes", {}):
            return Step("ask", flow, node_id, flow["nodes"][node_id])
        return Step("leaf", flow, node_id, flow["leaves"][node_id])

    @staticmethod
    def pick(text: str, node: dict) -> dict | None:
        """The option the customer chose: by number/ordinal ("2", "the second") or by its words."""
        options = node.get("options") or []
        low = (text or "").strip().lower()
        if not low:
            return None
        if len(low.split()) <= 3:
            for idx, rx in ORDINAL:
                if idx < len(options) and re.search(rx, low, re.I) and not any(
                        re.search(rx2, low, re.I) for j, rx2 in ORDINAL if j != idx):
                    return options[idx]
        scores = []
        for o in options:
            words = set(o.get("words", []))   # only the curated answer words (label words like "with" are too common)
            scores.append(sum(1 for w in words if re.search(rf"\b{re.escape(w.lower())}\b", low)))
        best = max(scores) if scores else 0
        if best and scores.count(best) == 1:
            return options[scores.index(best)]
        return None

    @staticmethod
    def question_text(node: dict) -> str:
        lines = [node["ask"]] + [f"{n}) {o['label']}" for n, o in enumerate(node.get("options", []), 1)]
        return "\n".join(lines)

    def next_leaf(self, flow: dict, tried: list[str]) -> tuple[str, dict] | None:
        """The next most likely cause not yet tried (when the first fix did not work)."""
        rest = sorted(((lid, lf) for lid, lf in flow.get("leaves", {}).items() if lid not in tried),
                      key=lambda x: x[1].get("order", 99))
        return rest[0] if rest else None

    def docs_for_groups(self, groups: set[str]) -> list[str]:
        """The troubleshooting manuals for these product groups (from the flows), e.g. network -> network_devices."""
        docs: list[str] = []
        for f in self.flows:
            if f["group"] in groups:
                for d in self.guides(f):
                    if d not in docs:
                        docs.append(d)
        return docs

    @staticmethod
    def guides(flow: dict) -> list[str]:
        """Documents the first, general answer may come from: the flow's own manuals (+ any extra guides)."""
        docs = list(flow.get("guides") or [])
        for leaf in (flow.get("leaves") or {}).values():
            if leaf["doc"] not in docs:
                docs.append(leaf["doc"])
        return docs

    @staticmethod
    def leaf_query(flow: dict, leaf: dict) -> str:
        return " ".join(leaf.get("sections", [])) + " " + flow.get("label", "")

    # ------------------------------------------------------------------ dataset check
    def validate(self, kb_incoming: Path | str) -> list[str]:
        """Every section a cause names must exist as a paragraph heading in that manual (tests call this)."""
        problems = []
        base = Path(kb_incoming)
        for f in self.flows:
            for nid, node in (f.get("nodes") or {}).items():
                for o in node.get("options", []):
                    if o["next"] not in f.get("nodes", {}) and o["next"] not in f.get("leaves", {}):
                        problems.append(f"{f['id']}.{nid}: option '{o['label']}' points to missing '{o['next']}'")
            for lid, leaf in (f.get("leaves") or {}).items():
                doc = base / (leaf["doc"] + ".md")
                if not doc.exists():
                    problems.append(f"{f['id']}.{lid}: manual {leaf['doc']} missing")
                    continue
                text = doc.read_text(encoding="utf-8")
                for sec in leaf.get("sections", []):
                    if not re.search(rf"^{re.escape(sec)}\.", text, re.M):
                        problems.append(f"{f['id']}.{lid}: section '{sec}' not in {leaf['doc']}")
            if f["group"] not in self.groups:
                problems.append(f"{f['id']}: unknown group {f['group']}")
        return problems


def issue_summary(issue: dict | None) -> str:
    """One line for tickets and the chat header: product, symptom, what was checked, status."""
    if not issue:
        return ""
    bits = [issue.get("product_label") or "", issue.get("symptom") or ""]
    head = " - ".join(b for b in bits if b)
    answers = "; ".join(issue.get("answers", []))
    tried = ", ".join(issue.get("tried_causes", []))
    out = f"Issue: {head}"
    if answers:
        out += f" | customer said: {answers}"
    if tried:
        out += f" | causes checked: {tried}"
    out += f" | status: {issue.get('status', 'open')}"
    return out
