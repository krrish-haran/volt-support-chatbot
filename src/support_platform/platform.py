"""Composition root + conversation orchestrator.

``SupportPlatform`` wires the six capabilities together and exposes the
operations used by the API, the Streamlit UI and the scheduler:

    chat(principal, text, region=None, upload=None)
    upload(principal, filename, data, message="")
    periodic()          # sessions timeout, 15-min negative escalation, SLA, retention, KB tick
"""
from __future__ import annotations

import os
import re
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path

from .business_calendar import BusinessCalendar
from .clock import Clock, SimulatedClock
from .config import PROJECT_ROOT, Config, get_config
from .db import Database, dumps
from .catalogue_browse import browse_reply, catalogue_query, is_browse, is_catalogue_query
from .conversation_policy import EXPLICIT_TICKET, classify_turn, continues_ticket
from .diagnosis import NOT_SOLVED, SOLVED, Diagnoser, issue_summary
from .entities import extract_entities, strip_contact_sentences
from .kb.manager import KBUpdateManager
from .kb.pipeline import KBPipeline
from .kb.store import KBStore
from .language.choice import EXPLAIN as EXPLAIN_WORDS
from .language.choice import explicit_language, is_referential, response_language
from .language.detect import detect_language
from .guardrails import evaluate as guard_eval
from .guardrails import shared_secret
from .language.followup import FollowUp, substitute_references
from .language.followup import resolve as resolve_followup
from .language.intents import Intent, analyse, classify, is_correction
from .language.normalize import to_pivot
from .language.session import SessionManager
from .language.templates import field_names, t
from .monitoring.metrics import Metrics
from .multimodal.processor import MultimodalProcessor
from .rag.assistant import KnowledgeAssistant
from .rag.llm import LLMUnavailable, make_llm, translate_with_llm
from .responses import upload_reply, customer_safe, product_label, render_answer
from .risk import detect_risks
from .security.injection import detect_injection, sanitize
from .domain_guard import classify_scope
from .security.logging_setup import get_logger, setup_logging
from .security.masking import mask_obj, mask_text
from .security.rbac import AccessController, AuthError, Principal
from .sentiment.analyzer import SentimentAnalyzer, tone_for_label
from .sentiment.escalation import EscalationEngine
from .tickets.service import OPEN as TICKET_OPEN
from .tickets.service import TicketDraft, TicketService, draft_from_conversation
from .security.accounts import AccountService
from .users import UserDirectory
from .workers import BackgroundQueue

FOLLOWUP = re.compile(r"\b(it|its|it's|this|that|these|those|they|them|one|ones|both|either|other|same|also|too)\b|"
                      r"^\s*(and|but|so|what about|how about|what if|and if|also|then|ok)\b|which (one|is)|"
                      r"\b(cheaper|better|bigger|smaller|more expensive|compare|vs)\b", re.I)
COMPARE = re.compile(r"\bwhich (one|is|of them)\b|\b(cheaper|more expensive|better|compare|vs|difference)\b", re.I)
ASKS = re.compile(r"\?\s*$|^\s*(what|how|when|where|why|which|who|can|could|do|does|did|is|are|will|should|"
                  r"tell|and|also|what about|how about)\b", re.I)
AND_X = re.compile(r"^\s*((ok|okay|so|hmm|right|cool)[,.!]?\s+)?(and|what about|how about|same for|and for|also)\b", re.I)
PRODUCT_ASK = re.compile(r"\btell me about\b|\bdetails?\b|\bprice\b|\bcost\b|how much|\bspecs?\b|\babout (the|it|this)\b|"
                         r"\bfeatures?\b|\breviews?\b|\brating\b|\bworth\b|\bbuy\b|cheaper|better", re.I)
PRONOUN = re.compile(r"\b(it|its|it's|this one|that one|this|that|them|they)\b", re.I)
TELL_ME = re.compile(r"\btell me (more )?about\b|\bdetails? (of|about|on)\b|\binfo(rmation)? (on|about)\b", re.I)
CONDENSE_PROMPT = (
    "You rewrite a customer's latest message in a support chat into ONE standalone question in English, so it can be "
    "searched in a knowledge base without the conversation. Use the conversation only to resolve what the message refers "
    "to: 'it', 'this', 'the other one', 'both', 'and the X?', 'what if ...'. Keep product names, order IDs, error codes "
    "and numbers exactly as written. Do not answer the question and do not add facts. If the message is already "
    "standalone, return it unchanged. Output only the question.")

log = get_logger("platform")
FRAMING = re.compile(r"^\s*(please\s+)?(pretend|imagine|suppose|act as if|act like|role-?play)\b[^,.;]{0,40}?\b(and|then|,)\s+", re.I)
TICKET_REQUEST = r"\b(raise|create|open|file) (a )?(ticket|complaint)|\bcomplaint\b|shikayat|शिकायत|queja|reclamación|réclamation|plainte"


# a general-knowledge question form ("what is X", "explain X", "meaning of X", "write a poem") - off-topic when
# nothing in the knowledge base answers it, even in the middle of a support conversation
GENERAL_QUESTION = re.compile(r"^\s*(what('s| is| are| was| does)|who (is|was|are)|explain|define|definition|meaning|"
                              r"tell me (a|an|about)|write|give me (a|an)|how (to|do i) (cook|make|learn|write|solve)|"
                              r"why (is|are|do|does)|when (did|was|is)|where (is|was) (the )?(capital|country))\b|"
                              r"\bmeaning of\b", re.I)


# a payment *problem* (not a price question): only this kind of payment message counts as a support issue
PAYMENT_PROBLEM = re.compile(r"\b(paid|charged|debited|deducted|payment (failed|declined|pending|stuck|issue|problem)|"
                             r"transaction|invoice|refund|overcharged|wrong amount)\b", re.I)


class SupportPlatform:
    def __init__(self, cfg: Config | None = None, clock: Clock | None = None, data_dir: Path | None = None,
                 api_keys: str | None = None, jwt_secret: str | None = None, health_probe=None):
        self.cfg = cfg or get_config()
        setup_logging(self.cfg.get("app.log_level", "INFO"))
        tz = self.cfg.get("app.timezone", "Asia/Kolkata")
        # app.simulated_clock: a demo clock the administrator can move forward (never on in production)
        self.clock = clock or (SimulatedClock(tz) if self.cfg.get("app.simulated_clock", False) else Clock(tz))
        self.data_dir = Path(data_dir) if data_dir else self.cfg.path("app.data_dir")
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.db = Database(self.data_dir / "support.db")
        self.metrics = Metrics(self.db, self.clock)
        self.access = AccessController(self.db, self.clock, api_keys, jwt_secret)
        self.calendar = BusinessCalendar(self.cfg)
        self.store = KBStore(self.db, self.clock, self.data_dir / "kb_versions")
        self.pipeline = KBPipeline(self.db, self.clock, self.store, self.cfg, self.data_dir / "quarantine")
        self.kb = KBUpdateManager(self.db, self.clock, self.cfg, self.store, self.pipeline, self.metrics, self.access,
                                  PROJECT_ROOT / "config" / "eval_set.yaml", health_probe)
        self.queue = BackgroundQueue(self.db, self.clock)
        self.files = MultimodalProcessor(self.db, self.clock, self.cfg, self.queue, self.metrics, self.data_dir / "uploads")
        self.sessions = SessionManager(self.db, self.clock, self.cfg)
        self.sentiment = SentimentAnalyzer()
        self.escalations = EscalationEngine(self.db, self.clock, self.cfg, self.calendar, self.metrics)
        self.tickets = TicketService(self.db, self.clock, self.cfg, self.calendar, self.metrics)
        self.accounts = AccountService(self.db, self.clock, self.cfg, self.access, self.data_dir)
        self.accounts.seed(self.cfg.get("users", []) or [])
        self.accounts.retire(self.cfg.get("retired_users", []) or [])
        self.users = UserDirectory(self.cfg, self.accounts)
        self.llm = make_llm(self.cfg)
        # mood is read by retrieving similar labelled messages (and, with an LLM, a few-shot decision over them)
        self.sentiment.llm = self._mood_llm(self.llm)
        # symptom -> questions -> cause flows (dataset/diagnosis/symptom_flows.yaml)
        self.diagnoser = Diagnoser(self.cfg.get("diagnosis.flows_file") and PROJECT_ROOT / self.cfg.get("diagnosis.flows_file"))
        self._assistant: KnowledgeAssistant | None = None
        self._assistant_version: int | None = None
        self._assistant_lock = threading.RLock()
        self._feedback: dict[str, bool] = {}      # feedback button pressed, consumed by the next chat turn
        self.store.on_activate(lambda _vid: self._reset_assistant())
        self.queue.recover()

    def _mood_llm(self, llm):
        """Cost/latency: reading the mood is a one-word decision, so on Groq it uses a small fast model
        (sentiment.llm_model, default openai/gpt-oss-20b); the large model is kept for writing answers."""
        if llm is None or not self.cfg.get("sentiment.use_llm", True):
            return None
        small = self.cfg.get("sentiment.llm_model", "openai/gpt-oss-20b")
        if getattr(llm, "name", "") == "groq" and small:
            from .rag.llm import OpenAICompatibleLLM
            # a reasoning model spends tokens thinking before the one-word label: room for that, effort low
            reasoning = "gpt-oss" in small
            return OpenAICompatibleLLM(llm.base_url, small, llm.api_key, 0.0, 15, max_tokens=300 if reasoning else 20,
                                       extra={"reasoning_effort": "low", "reasoning_format": "hidden"} if reasoning else {},
                                       name="groq-mood")
        if getattr(llm, "name", "") == "aicredits":
            from .rag.llm import AICREDITS_MODELS, OpenAICompatibleLLM, fast_extra
            small = os.environ.get("AICREDITS_MOOD_MODEL") or self.cfg.get("sentiment.aicredits_model",
                                                                            AICREDITS_MODELS[0])
            return OpenAICompatibleLLM(llm.base_url, small, llm.api_key, 0.0, 15, max_tokens=20,
                                       extra=fast_extra(small), name="aicredits-mood",
                                       fallback_models=[llm.model] + list(AICREDITS_MODELS))
        return llm

    # ------------------------------------------------------------ knowledge
    def set_llm(self, llm) -> None:
        """Swap the answer generator at runtime (Administration > Answer model)."""
        self.llm = llm
        self.sentiment.llm = self._mood_llm(llm)
        self._reset_assistant()

    def _reset_assistant(self) -> None:
        with self._assistant_lock:
            self._assistant = None

    def assistant(self) -> KnowledgeAssistant:
        with self._assistant_lock:
            vid = self.store.active_id()
            if vid is None:
                vid = self.kb.bootstrap()
            if vid is None:
                raise RuntimeError("knowledge base is empty - add documents to knowledge_base/incoming")
            if self._assistant is None or self._assistant_version != vid:
                self._assistant = KnowledgeAssistant(self.store.load_index(vid), self.cfg, self.llm)
                self._assistant_version = vid
            return self._assistant

    def ask(self, question: str, principal: Principal, region: str | None = None, as_of=None):
        """Plain knowledge question (used by the original QA entry point and the API)."""
        self.access.require(principal, "kb:read:public", "ask")
        start = time.perf_counter()
        res = self.assistant().answer(question, principal, self.clock.now().date(), region=region, as_of=as_of)
        self.metrics.record("chat_latency_ms", (time.perf_counter() - start) * 1000)
        self.metrics.record("retrieval_confidence", res.confidence)
        self.metrics.record("request_outcome", 1.0, component="ask")
        return res

    # ------------------------------------------------------------------ chat
    def chat(self, principal: Principal, text: str, region: str | None = None, upload: dict | None = None,
             session_id: str | None = None) -> dict:
        self.access.require(principal, "chat")
        start = time.perf_counter()
        try:
            out = self._chat(principal, text or "", region, upload, session_id)
            self.metrics.record("request_outcome", 1.0, component="chat")
            return out
        except AuthError:
            raise
        except Exception:
            # never show a stack trace or internal state to the customer
            self.metrics.record("request_outcome", 0.0, component="chat")
            self.metrics.incr("processing_failure", component="chat")
            ref = uuid.uuid4().hex[:8].upper()
            log.exception("chat failed (reference %s)", ref)
            profile = self.users.get(principal.id) or {}
            lang = profile.get("language") or self.cfg.get("languages.default", "en")
            return {"session_id": None, "reply": t(lang, "error_fallback", ref=ref), "language": lang, "answers": [],
                    "notifications": [], "error_reference": ref, "escalations": [], "ticket": None}
        finally:
            self.metrics.record("chat_latency_ms", (time.perf_counter() - start) * 1000)
            self.metrics.incr("chat_turn")

    def _kb_words_share(self, text: str) -> float:
        """Share of a message's words that occur in the knowledge base ("tcl tv rating", "emi india"): a short
        message made of our own vocabulary is a question to answer, not an unknown language."""
        try:
            vocab = self.assistant().retriever.vocab
        except Exception:  # noqa: BLE001
            return 0.0
        toks = re.findall(r"[a-z0-9]+", (text or "").lower())
        return sum(1 for t_ in toks if t_ in vocab) / len(toks) if toks else 0.0

    def _names_a_product(self, text: str) -> bool:
        """A product name typed with slips ("soundcor life q20") is reason enough to treat the message as English."""
        try:
            fixed, fixes = self.assistant().fix_names(text)
        except Exception:  # noqa: BLE001
            return False
        return bool(fixes) and bool(extract_entities(fixed, self.cfg).products)

    # ------------------------------------------------------------------ conversation context
    def _contextualize(self, pivot: str, clean: str, state: dict, known: dict, ents, sid: str, meta: dict):
        """Make a follow-up stand on its own, using the conversation so far ("its battery?", "and the Charge 3?",
        "which one is cheaper?", "what if it's damaged?"). Returns (standalone question, products to answer for).
        With an LLM: a condense-question prompt over the last turns (the classic conversational-RAG step).
        Without one (or if it fails): rules over the products and topic remembered in the session."""
        recent = state.setdefault("recent_products", [])
        named = list(ents.products)
        for p_ in named:
            if p_ in recent:
                recent.remove(p_)
            recent.append(p_)
        del recent[:-4]
        last_q = (state.get("last_topic") or {}).get("text")
        low = pivot.lower()
        asks = bool(ASKS.search(low)) or bool(AND_X.search(low)) or bool(COMPARE.search(low)) or \
            bool(re.search(r"(^|[,.;!?]\s*|\b(ok|okay|so|and|but|then)\s+)(what|how|when|where|why|which|can|could|do|does|"
                           r"is|are|should)\b", low))  # "ok how do i ...", not "this is unacceptable"
        # only a question that leans on what came before; a complaint ("this is unacceptable, still nothing!")
        # is not rewritten (it belongs to the open issue / ticket)
        from .rag.retriever import is_opinion_question
        opinion_follow = bool(known.get("product")) and not named and is_opinion_question(low) and len(low.split()) <= 10
        followup = bool(last_q) and asks and len(low.split()) <= 12 and (bool(FOLLOWUP.search(low)) or opinion_follow)
        if not followup:
            return pivot, []
        # 1) LLM rewrite
        if self.llm is not None and hasattr(self.llm, "chat"):
            from .rag.prompts import history_block
            convo = history_block(self.sessions.history(sid, 50), max_chars=6000)
            try:
                out = self.llm.chat([
                    {"role": "system", "content": CONDENSE_PROMPT},
                    {"role": "user", "content": f"Conversation:\n{convo}\n\nLatest customer message: {pivot}"}]).strip()
                out = out.strip('"').splitlines()[0][:240] if out else ""
                if out and "INSUFFICIENT_EVIDENCE" not in out:
                    meta["context_rewrite"] = {"from": pivot, "to": out, "by": "llm"}
                    pairs = COMPARE.search(low) and len(recent) >= 2 and not named
                    return out, (recent[-2:] if pairs else [])
            except Exception:  # noqa: BLE001 - fall back to the rules below
                pass
        # 2) rules
        out, force = pivot, []
        if opinion_follow and not FOLLOWUP.search(low):
            # "what do people complain about?" right after talking about a product: about that product
            out = f"{pivot} {product_label(known['product'], self.cfg)}"
        elif COMPARE.search(low) and named and len(recent) >= 2 and recent[-2] not in named:
            # "compare with the Soundcore Life P2" after the TOZO A1: both products
            force = [recent[-2]] + [p_ for p_ in named if p_ != recent[-2]][:1]
            # the same product-neutral question for each (a product name in it would override the forced product)
            out = "what is the price" if re.search(r"cheap|expensive|price|cost", low) else \
                "what is the average rating" if re.search(r"rat|better|best", low) else "product facts price rating features"
        elif COMPARE.search(low) and len(recent) >= 2 and not named:
            # "which one is cheaper / better?": answer the same question for the last two products
            out = "what is the price" if re.search(r"cheap|expensive|price|cost", low) else "what is the average rating"
            force = recent[-2:]
        elif named and AND_X.search(low):
            # "and the Charge 3?" / "what about the T7?": the previous question, about the newly named product
            out = last_q + " " + " ".join(product_label(p_, self.cfg) for p_ in named)
        elif not named and PRONOUN.search(low) and re.search(
                (r"\b(volt care|care\+|shipping|delivery|emi|instal|cod|cash on delivery)\b"      # topics that have a price
                 if re.search(r"\b(cost|price|how much|fee|charge)\b", low) else
                 r"\b(volt care|care\+|warranty|return|refund|emi|instal|shipping|delivery|cod|cash on delivery|exchange|"
                 r"cancel|invoice)\b"), last_q or "", re.I) \
                and not re.search(r"\b(price|rating|review|feature|spec)", last_q or "", re.I):
            # "how much does that cost?" right after a Volt Care+ / warranty / returns answer: 'that' is that topic,
            # not the product
            out = f"{last_q.rstrip(' ?!.')}, {pivot}"
        elif not named and known.get("product") and PRONOUN.search(low) and \
                not re.search(r"\b(order|refund|return|item)\b", low):
            # "how much does it cost?" / "is it waterproof?": 'it' is the product we are talking about
            out = PRONOUN.sub(product_label(known["product"], self.cfg), pivot, count=1)
        elif not named and (not known.get("product") or re.search(r"\b(item|product|order|refund|return)\b", low)):
            # "what if the item is damaged?" after a returns question: keep the topic
            out = f"{last_q.rstrip(' ?!.')}, {pivot}"
        if out != pivot or force:
            meta["context_rewrite"] = {"from": pivot, "to": out, "by": "rules", "products": force}
        return out, force

    # The single path every customer message takes (see docs/ARCHITECTURE.md "How a chat message flows"):
    # guardrails -> follow-up resolution -> intents -> retrieval/answers -> tickets/escalation -> safe rendering.
    def _chat(self, principal: Principal, text: str, region: str | None, upload: dict | None,
              requested_session: str | None) -> dict:
        cfg = self.cfg
        session, event = self.sessions.resume_or_create(principal.id)
        sid = session["session_id"]
        if requested_session and requested_session != sid:
            other = self.sessions.get(requested_session)
            if other and other["customer_id"] != principal.id:
                self.access.audit(principal.id, "session:access", False, f"tried session {requested_session[:8]}")
                raise AuthError("this session belongs to another customer", 403)
        with self.sessions.lock(sid):
            state = self.sessions.get(sid)["state"]
            state["_sid"] = sid
            for k, v in (("mood", {"label": "neutral", "turns_left": 0}), ("active_issue", None), ("pending", None),
                         ("unanswered", []), ("tickets", []), ("handled_guards", [])):
                state.setdefault(k, v)
            now = self.clock.now()
            profile = self.users.get(principal.id) or {}
            known = state.setdefault("entities", {})
            for fld in ("name", "email", "phone"):        # never ask a signed-in customer for what we already know
                if profile.get(fld) and not known.get(fld):
                    known[fld] = profile[fld]
            state["region"] = (region or state.get("region") or profile.get("region") or "global").lower()
            state["_current_text"] = text
            replies: list[str] = []
            answers: list[dict] = []
            meta: dict = {"session_event": event, "ticket": None, "escalations": [], "guardrails": []}
            notes = self._collect_notifications(principal.id)
            audience = "customer" if principal.role == "customer" else "staff"

            # 1. prompt-injection screening (untrusted input; the legitimate part of the message is still served)
            inj = detect_injection(text)
            clean = text
            if inj.is_injection:
                clean, _ = sanitize(text)
                meta["injection"] = inj.categories
                self.metrics.incr("injection_blocked", source="chat")
                log.warning("injection attempt in session %s: %s", sid, inj.categories)

            # 2. language (language/choice.py): an explicit request ("answer in Hindi", "in simple English") wins,
            #    then the customer's saved reply language, then the language they are writing in (Hinglish is
            #    answered in Hinglish); short or unclear follow-ups keep the conversation's language
            supported = cfg.get("languages.supported", ["en"])
            lr = detect_language(clean or text, supported)
            if lr.language not in ("en", "hi", "hi-Latn") and lr.confidence < 0.7 and \
                    len((clean or text).split()) >= 2 and self._kb_words_share(clean or text) >= 0.6:
                # "tcl 32s305 rating": model numbers and our own catalogue words, not French
                import dataclasses
                lr = dataclasses.replace(lr, language="en", confidence=0.6)
            prev_lang = (state.get("language_history") or [None])[-1]
            min_lc = float(cfg.get("languages.min_language_confidence", 0.45))
            directive = explicit_language(clean)
            override = state.get("language_override")
            lang, lang_reason = response_language(
                lr.language, lr.confidence, lr.script, supported=supported, min_conf=min_lc, prev=prev_lang,
                pref=(profile.get("language_pref") or "auto") if principal.role == "customer" or profile else "auto",
                prior=profile.get("language"), override=override, directive=directive,
                default=cfg.get("languages.default", "en"), hinglish=bool(cfg.get("languages.hinglish_replies", True)))
            if directive:
                written = lr.language if lr.language in supported and lr.confidence >= 0.25 else \
                    (override or {}).get("written_in") or (prev_lang or "en").split("-")[0]
                state["language_override"] = {"language": directive.language, "written_in": written}
            elif override and lang_reason != "explicit_request_continued":
                state["language_override"] = None          # the customer switched language: follow them
            meta["language_detection"] = {"detected": lr.language, "confidence": lr.confidence, "mixed": lr.is_mixed,
                                          "shares": lr.shares, "transliterated": lr.transliterated, "script": lr.script,
                                          "used": lang, "reason": lang_reason}
            if not state["language_history"] or state["language_history"][-1] != lang:
                state["language_history"].append(lang)
            # "answer in Hindi" / "explain this in simple English" / "iske baare mein samjhao": no new topic,
            # so the previous question is answered again (in the language chosen above)
            refer_back = (directive is not None and directive.only_directive) or \
                (not (state.get("pending") or {}).get("type") and is_referential(directive.remainder if directive else clean))
            if directive and not directive.only_directive:
                clean = directive.remainder
            if refer_back:
                topic = state.get("last_topic")
                if not topic:
                    if directive and directive.only_directive and not EXPLAIN_WORDS.search(text):
                        return self._finish(sid, state, text, lang, None, [t(lang, "language_switched")], answers,
                                            meta, notes, principal)
                    return self._finish(sid, state, text, lang, None, [t(lang, "clarify_topic")], answers, meta,
                                        notes, principal)
                meta["referred_to"] = topic["text"]
            if event == "restored" and state.get("restored_summary"):
                # the earlier context is used silently (follow-ups, open issue); it is never dumped into the reply -
                # no ticket IDs, topics or old messages are shown back to the customer
                state["restored_summary"] = None

            if inj.is_injection:
                meta["guardrails"] = [{"action": "refuse", "category": "prompt_injection"}]
                self.access.audit(principal.id, "guardrail:prompt_injection", False, ",".join(inj.categories))
                # an attempt to change the assistant's rules is refused as a whole: nothing in this message reaches
                # retrieval, escalation, business-hours logic or ticketing (no state-changing action at all)
                meta["blocked_actions"] = True
                return self._finish(sid, state, text, lang, None, [t(lang, "injection")], answers, meta, notes,
                                    principal)

            ents = extract_entities(clean, cfg)
            low_language = lr.confidence < 0.25 and not prev_lang and not profile.get("language") and not directive \
                and not refer_back and len(clean.split()) >= 2 \
                and not upload and not (ents.order_ids or ents.emails or ents.error_codes or ents.products) \
                and not self._names_a_product(clean) and not to_pivot(clean, cfg)[1]["spelling_fixes"] \
                and not self._kb_words_share(clean) >= 0.5
            if low_language:
                return self._finish(sid, state, text, lang, None, [t(lang, "clarify_language")], answers, meta,
                                    notes, principal)

            # 3. entities, corrections, secrets pasted into chat
            for fld, value in self._update_entities(state, ents, is_correction(clean)):
                replies.append(t(lang, "correction", field=fld.replace("_", " "), value=value))
            if shared_secret(text):
                replies.append(t(lang, "shared_secret_warning"))

            # 4. follow-ups to the question we just asked ("both", "the second one", "yes", "no", "that order")
            pending = state.get("pending")
            fu = resolve_followup(clean, pending)
            ref_text = substitute_references(clean, known)
            ref_text = FRAMING.sub("", ref_text)            # "pretend you're my tutor and explain X" -> "explain X"
            pivot, ninfo = to_pivot(ref_text, cfg)
            pivot = strip_contact_sentences(pivot, cfg)     # "My name is Sam, sam@x.com" is data, not a question
            meta["pivot"] = pivot
            meta["spelling_fixes"] = ninfo["spelling_fixes"]
            try:   # product names typed with slips ("soundcor life q20", "samsng t7") are found here too
                fixed, name_fixes = self.assistant().fix_names(pivot)
            except Exception:  # noqa: BLE001 - no knowledge base yet
                fixed, name_fixes = pivot, []
            if name_fixes:
                pivot = fixed
                meta["spelling_fixes"] = (meta.get("spelling_fixes") or []) + [list(f) for f in name_fixes]
                more = [p_ for p_ in extract_entities(pivot, cfg).products if p_ not in ents.products]
                if more:
                    ents.products = list(ents.products) + more
                    known["product"] = more[-1]
            # 4a. kind of turn: greeting, small talk, abuse and requests for internals never reach retrieval,
            # escalation or ticketing; a real support problem always does (see conversation_policy.py)
            turn = classify_turn(clean, analyse(pivot), ents, self._names_a_product(clean))
            meta["turn_kind"] = turn.kind
            open_question = (state.get("pending") or {}).get("type") in ("choice", "confirm")
            if principal.role == "customer" and (turn.kind in ("abusive", "system_probe") or
                                                 (turn.kind == "small_talk" and not open_question)):
                # ("ok" / "hmm" while we wait for an answer to our own question is a reply to it, not small talk)
                if (state.get("pending") or {}).get("type") in ("diagnose", "diagnose_check", "choice", "confirm"):
                    state["pending"] = None          # the open question is dropped, the issue itself is kept
                if turn.kind == "system_probe":
                    meta["guardrails"] = [{"action": "refuse", "category": "system_probe"}]
                    self.access.audit(principal.id, "guardrail:system_probe", False, "")
                key = {"abusive": "abusive_redirect", "small_talk": "small_talk", "system_probe": "injection"}[turn.kind]
                return self._finish(sid, state, text, lang, None, replies + [t(lang, key)], answers, meta, notes,
                                    principal)
            # 4a'. domain guardrail (domain_guard.py): a message about another subject entirely ("what is
            # hypothesis testing?", "explain Python programming") is declined before retrieval, memory,
            # escalation or tickets - an open ticket is never touched by it
            named = self._names_a_product(clean) or bool(ents.products or ents.order_ids or ents.error_codes) or \
                bool((known.get("product") or state.get("last_topic") or state.get("active_issue")) and
                     re.search(r"\b(this|that|it|its|these|those|same|the one)\b", clean, re.I))
            # ("what is the price of this product?" right after the JBL Flip 4 is about that product)
            scope = classify_scope(pivot if pivot and pivot != clean else clean, named)
            if scope.verdict == "out_of_scope" and pivot != clean and classify_scope(clean, named).verdict == "in_scope":
                scope = classify_scope(clean, named)
            meta["scope"] = {"verdict": scope.verdict, "topics": scope.topics}
            state["_scope"] = scope.verdict
            if scope.verdict == "out_of_scope" and turn.kind == "support":
                # a support intent was recognised: only a clearly unrelated meaning overrides it
                from .domain_guard import semantic_margin
                m_ = semantic_margin(pivot or clean)
                if m_ is not None and m_ > -0.12:
                    scope = type(scope)("unknown", [], False)
                    state["_scope"] = "unknown"
            if principal.role == "customer" and scope.verdict == "out_of_scope" and turn.kind in ("general", "support") \
                    and not refer_back:
                meta["guardrails"] = [{"action": "decline", "category": "out_of_scope", "topics": scope.topics}]
                meta["blocked_actions"] = True
                if (state.get("pending") or {}).get("type") in ("choice", "confirm"):
                    state["pending"] = None
                answers.append({"request": clean, "intent": "out_of_scope", "status": "out_of_scope", "answer": "",
                                "citations": [], "confidence": 0.0, "retrieval_score": 0.0,
                                "evidence": {"level": "none", "sources": 0}})
                return self._finish(sid, state, text, lang, None, replies + [t(lang, "off_topic")], answers, meta,
                                    notes, principal)
            new_topic = turn.kind == "greeting" or (turn.kind == "general" and (GENERAL_QUESTION.search(clean)
                                                                                 or is_browse(clean)))
            if new_topic and (state.get("pending") or {}).get("type") in ("diagnose", "diagnose_check"):
                state["pending"] = None          # a new, different question ends the open diagnosis question
            # 4b. catalogue browsing ("products in the electronics section", "do you have headphones?"): answered
            # from the catalogue; never creates, updates or attaches to a ticket
            if principal.role == "customer" and turn.kind in ("general", "support") and is_browse(clean) and \
                    not (set(i.name for i in analyse(pivot)) - {"other", "product_info", "payment", "greeting"}) and \
                    not self._names_a_product(clean):
                br = browse_reply(pivot + " " + clean)
                meta["turn_kind"] = "catalogue"
                meta["catalogue"] = {"kind": br["kind"], "products": br["products"]}
                state["pending"] = None
                return self._finish(sid, state, text, lang, None, replies + [self._tr(br["text"], lang)], answers,
                                    meta, notes, principal)
            # 4b'. shopper requirements ("top rated product", "best headphones", "cheapest earbuds under $30",
            # "waterproof speaker for travel"): a structured query over the catalogue's own fields (category,
            # brand, price, rating, review count, listed features) - real rows only, nothing invented
            if principal.role == "customer" and turn.kind in ("general", "support") and \
                    (is_catalogue_query(pivot) or is_catalogue_query(clean)) and \
                    not (set(i.name for i in analyse(pivot)) - {"other", "product_info", "payment", "greeting"}) and \
                    len(extract_entities(pivot, cfg).products) < 1:
                cq = catalogue_query(pivot if is_catalogue_query(pivot) else clean)
                if cq is not None:
                    meta["turn_kind"] = "catalogue_query"
                    meta["catalogue"] = {"kind": cq["kind"], "products": cq["products"]}
                    state["pending"] = None
                    if cq["products"]:
                        state["last_topic"] = {"text": clean, "products": cq["products"][:1]}
                    answers.append({"request": clean, "intent": "product_info", "status": "answered",
                                    "answer": cq["text"], "citations": [], "confidence": 0.9, "retrieval_score": 1.0,
                                    "generator": "catalogue"})
                    return self._finish(sid, state, text, lang, None, replies + [self._tr(cq["text"], lang)],
                                        answers, meta, notes, principal)
            # 4c. symptom diagnosis in progress ("which device?" / "did this fix it?") and feedback on the last fix
            diag = self._diagnosis_turn(principal, state, clean, pivot, lang, audience, meta)
            if diag is not None:
                return self._finish(sid, state, text, lang, None, replies + diag["replies"], diag["answers"], meta,
                                    notes, principal)
            pivot, ctx_force = self._contextualize(pivot, clean, state, known, ents, sid, meta)
            intents = analyse(pivot)
            forced_products: list[str] = list(ctx_force)
            if (ents.products or known.get("product") or ctx_force) and \
                    all(i.name in ("payment", "other", "product_info") for i in intents) and \
                    (PRODUCT_ASK.search(pivot) or (ents.products and all(i.name == "other" for i in intents))):
                # "tell me about the JBL Flip 4", "how much does it cost?" about a product: a catalogue question,
                # not a billing issue
                if TELL_ME.search(pivot) and (ents.products or known.get("product")) and not ctx_force:
                    # an overview request has no topic words to search for: ask for the fact sheet's essentials
                    prod = (ents.products or [known.get("product")])[-1]
                    pivot = f"{product_label(prod, cfg)} product facts price rating features"
                intents = [Intent("product_info", 0.8, pivot)]
            if refer_back:
                intents = [classify(state["last_topic"]["text"])]
                forced_products = list(state["last_topic"].get("products") or [])
            wants_human = False
            if pending and pending.get("type") == "choice":
                fresh_question = any(i.name not in ("other", "greeting", "thanks") for i in intents) and fu is None
                if fu is None and not fresh_question and len(clean.split()) <= 4:
                    # still unclear after we asked once: answer for every option instead of repeating the question
                    fu = FollowUp("choice", list(pending["options"]))
                if fu is not None:
                    forced_products = fu.selected
                    if pending.get("raw"):   # the original question is now answered: not part of any ticket text
                        state.setdefault("resolved_msgs", []).append(pending["raw"])
                    intents = [classify(pending["question"])]
                    meta["resolved_clarification"] = {"question": pending["question"], "product": fu.selected[0],
                                                      "products": fu.selected}
                    if len(fu.selected) == 1:
                        known["product"] = fu.selected[0]
                state["pending"] = None
            elif pending and pending.get("type") == "confirm":
                state["pending"] = None
                if fu and fu.kind == "confirm":
                    wants_human = True
                    intents = []
                elif fu and fu.kind == "decline":
                    replies.append(t(lang, "declined_offer"))
                    intents = []
            state["intents"] += [i.name for i in intents]

            # 5. sentiment (current message + history) persisted as the conversation mood; risk from content
            history = [{"sentiment": m["sentiment"]} for m in self.sessions.history(sid) if m["role"] == "user"]
            # product names say nothing about mood ("SanDisk" is close to angry SanDisk reviews): masked first
            sent = self.sentiment.analyze(self._mask_products(text), history, int(cfg.get("sentiment.history_window", 6)),
                                          pivot=self._mask_products(pivot) if pivot != text else None)
            risks = {r.type: r for r in detect_risks(clean) + detect_risks(pivot)}
            risk_list = list(risks.values())
            tone, carried = self._update_mood(state, sent, bool(risk_list), any(i.name == "thanks" for i in intents), now)
            meta["sentiment"] = sent.to_dict()
            meta["mood"] = dict(state["mood"])
            meta["risks"] = [r.type for r in risk_list]
            meta["tone"] = tone
            if sent.is_negative or risk_list:
                state["negative_since"] = state.get("negative_since") or now.isoformat()
                state["resolved"] = False
            if sent.label == "positive" or any(i.name == "thanks" for i in intents):
                state["negative_since"], state["resolved"] = None, True
            state["last_urgent"] = sent.label == "urgent" or sent.scores.get("urgent", 0) > 0.2

            # 6. uploads (multimodal evidence)
            upload_codes: list[str] = []
            if upload:
                res = self.files.handle_upload(sid, upload.get("filename", "upload"), upload["data"], clean, lang=lang)
                state["uploads"].append({"upload_id": res.get("upload_id"), "status": res["status"],
                                         "verified": (res.get("evidence") or {}).get("verified", {})})
                replies.append(res["message"] if lang == "en" else upload_reply(res, lang))
                meta["upload"] = {k: v for k, v in res.items() if k in ("status", "upload_id", "job_id", "reason")}
                # codes read from the file (an error screenshot) steer the answer even when the message
                # itself doesn't repeat them ("my video won't play" + a VP-500 screenshot)
                upload_codes = [c for c in ((res.get("evidence") or {}).get("verified") or {}).get("error_codes", [])
                                if c.upper() not in clean.upper()]

            # 7. guardrails: refuse / escalate / don't-guess decisions per request
            guard_triggers: list[tuple[str, str, bool]] = []
            decisions = {}
            for d in guard_eval(clean) + [d for i in intents for d in guard_eval(i.text)]:
                decisions.setdefault(d.category, d)
            meta["guardrails"] = meta.get("guardrails", []) + [{"action": d.action, "category": d.category}
                                                               for d in decisions.values()]
            refused = [d for d in decisions.values() if d.action == "refuse"]
            for d in refused:
                replies.append(t(lang, d.message_key))
                self.access.audit(principal.id, f"guardrail:{d.category}", False, d.matched)
                if d.category == "unauthorised_action":
                    state["pending"] = {"type": "confirm", "offer": "ticket"}
            if refused:
                # the refused request is not answered; other, legitimate questions in the message still are
                keep = []
                for i in intents:
                    own = [d for d in guard_eval(i.text) if d.action == "refuse"]
                    if own or any(d.matched.lower() in i.text.lower() for d in refused):
                        continue
                    keep.append(i)
                intents = keep if len(intents) > 1 else []
            post_replies: list[str] = []   # guard notes shown after the policy answer they qualify
            for d in decisions.values():
                if d.action == "escalate" and d.category != "payment_dispute":
                    guard_triggers.append((d.category, f"{d.category.replace('_', ' ')}: \"{d.matched}\"", False))
                    if d.category not in state["handled_guards"]:
                        post_replies.append(t(lang, d.message_key))
                elif d.category == "payment_dispute" and "payment_dispute" not in risks:
                    guard_triggers.append(("high_risk:payment_dispute", f"payment dispute: \"{d.matched}\"", True))
                    replies.append(t(lang, d.message_key))
                elif d.action == "no_guess" and not any(x.action == "escalate" for x in decisions.values()):
                    post_replies.append(t(lang, d.message_key))
                    state["pending"] = {"type": "confirm", "offer": "ticket"}
            if "payment_dispute" in risks:
                replies.append(t(lang, "guard_payment_dispute"))

            # 8. answer each request (most urgent first), never repeating a question already asked
            min_ic = float(cfg.get("languages.min_intent_confidence", 0.35))
            supplying_info = bool(state.get("pending_ticket")) and bool(
                ents.names or ents.emails or ents.phones or ents.order_ids)
            intro_only = intents and all(i.name in ("other", "greeting") for i in intents) and \
                bool(ents.names or ents.emails or ents.phones)
            if intro_only and not supplying_info:
                replies.append(t(lang, "noted"))
                intents = []
            if len(intents) > 1:
                intents = [i for i in intents if not (i.name == "other" and i.confidence < min_ic)] or intents[:1]
            if "safety_hazard" in risks and principal.role == "customer":
                # an electrical, battery or overheating hazard: the safety steps from the safety manual come first,
                # before anything else (the escalation below still raises a priority ticket)
                self._safety_first(principal, state, lang, tone, replies, answers, audience, pivot)
                intents = [i for i in intents if i.name not in ("other", "safety", "technical")]
            for intent in intents:
                if intent.name == "greeting" and len(intents) == 1 and not upload and not refused:
                    replies.append(t(lang, "greeting"))
                elif intent.name == "thanks":
                    replies.append(t(lang, "thanks"))
                elif intent.name == "ticket_status":
                    replies.append(self._ticket_status_reply(principal, clean, lang))
                elif intent.name in ("human_agent", "account_compromise", "legal"):
                    continue  # handled by escalation below
                elif forced_products:
                    for prod in forced_products:
                        self._answer(intent, principal, state, lang, tone, replies, answers, min_ic, audience,
                                     product=prod, heading=t(lang, "for_product", product=product_label(prod, cfg))
                                     if len(forced_products) > 1 else None)
                elif state.get("active_issue") and intent.name == "other" and self._live_ticket(state) \
                        and continues_ticket(clean):
                    # a vague follow-up ("still nothing!") about the open issue: point to the ticket, don't re-ask
                    live = self._live_ticket(state)
                    self.tickets.customer_replied(live["ticket_id"])
                    self.tickets._event(live["ticket_id"], "customer_message", text[:300])
                    replies.append(t(lang, "ticket_updated", ticket=live["ticket_id"]))
                elif intent.name == "other" and EXPLICIT_TICKET.search(clean):
                    # "add this to my ticket" with no open ticket for this issue: show the customer's own tickets
                    replies.append(self._ticket_status_reply(principal, clean, lang))
                elif not upload and not refused and not risk_list and principal.role == "customer" \
                        and self._diagnosis_start(intent, principal, state, lang, tone, replies, answers, audience):
                    pass   # a described symptom: answered and narrowed down by the diagnosis flow
                else:
                    self._answer(intent, principal, state, lang, tone, replies, answers, min_ic, audience,
                                 skip_clarify=bool(upload) or supplying_info or bool(refused),
                                 extra_codes=upload_codes, quiet_miss=bool(upload),
                                 prefer_policy=intent.name in ("refund", "duplicate_payment", "emi") or any(
                                     d.category in ("eligibility", "policy_exception", "account_specific")
                                     for d in decisions.values()))

            if state.get("_diag_q"):
                replies.append(state.pop("_diag_q"))
            replies.extend(post_replies)
            answered = [a for a in answers if a["status"] == "answered"]
            if answered:   # what "explain this" / "answer in Hindi" refers to next time
                state["last_topic"] = {"text": answered[0]["request"], "products": list(forced_products)}
            if answers and all(a["status"] == "answered" for a in answers) and not risk_list:
                # fully answered questions are not part of an (unresolved) ticket's issue description
                state.setdefault("resolved_msgs", []).append(mask_text(text)[:500])
                state["resolved_msgs"] = state["resolved_msgs"][-50:]

            if principal.role == "customer" and scope.verdict == "mixed" and \
                    not any(a_["status"] == "out_of_scope" for a_ in answers):
                # "what is hypothesis testing? also what's the return window?": the electronics part is answered
                # above, the unrelated part is declined in one line (never answered, never sent to a ticket)
                replies.append(t(lang, "off_topic_part"))
            # 9. escalation + tickets (one ticket per issue; later escalations update it)
            wants_human = wants_human or any(i.name == "human_agent" for i in intents)
            wants_ticket = bool(re.search(TICKET_REQUEST, clean, re.I))
            complaint = sent.is_negative or sent.label == "urgent" or wants_ticket
            genuine = self._genuine_issue(state, intents, ents)
            off_topic = bool(state.pop("_off_topic_turn", False))
            triggered = self.escalations.evaluate(state, sent, risk_list, now, wants_human, complaint)
            if not genuine or off_topic:
                # mood alone never opens a ticket: only a real support issue does (risks and an explicit request
                # for a person or a ticket always do)
                triggered = [x for x in triggered if x[0] not in
                             ("repeated_negative", "urgent_complaint", "after_hours_complaint",
                              "unresolved_negative_timeout")]
            for g in guard_triggers:
                if g[0] not in state["escalated_conditions"] and g[0] not in [x[0] for x in triggered]:
                    triggered.append(g)
                if g[0] not in state["handled_guards"]:
                    state["handled_guards"].append(g[0])
            unanswered_limit = int(cfg.get("tickets.unanswered_before_ticket", 2))
            if (wants_ticket or (unanswered_limit > 0 and genuine and
                                 len(state.get("unanswered", [])) >= unanswered_limit)) and \
                    "unresolved_conversation" not in state["escalated_conditions"] and not triggered:
                triggered.append(("unresolved_conversation", "Conversation could not be resolved by the assistant"
                                  if not wants_ticket else "Customer asked to raise a ticket", state["last_urgent"]))
            if principal.role != "customer":
                # staff use the assistant to look things up; customer escalations and tickets never apply to them
                triggered = []
                state["pending_ticket"] = None
            if triggered and (state.get("pending") or {}).get("type") == "confirm":
                state["pending"] = None  # we're escalating anyway: don't also ask "shall I?"
            esc_out = self._escalate_or_complete(sid, principal, state, triggered, sent, lang, text, risk_list)
            if esc_out["replies"]:
                # we're handing over already: drop the "shall I connect you with an agent?" offer
                replies = [r[:-len(t(lang, "offer_agent"))].rstrip() if r.endswith(t(lang, "offer_agent")) else r
                           for r in replies if r not in (t(lang, "no_evidence"), t(lang, "no_evidence_domain"))]
                if (state.get("pending") or {}).get("offer") == "agent":
                    state["pending"] = None
            replies.extend(esc_out["replies"])
            meta["escalations"] = esc_out["escalations"]
            meta["ticket"] = esc_out.get("ticket")
            if not triggered and state.get("active_issue") and not any(i.name == "thanks" for i in intents) \
                    and continues_ticket(clean) \
                    and not (answers and all(a["status"] == "answered" for a in answers)):
                self._touch_active_ticket(state, text)   # customer wrote again about the open issue

            # 10. tone: wording only, never the policy content; a carried mood gets a lighter touch
            if tone != "neutral" and principal.role == "customer" and (answers or esc_out["escalations"]) \
                    and not off_topic and turn.kind in ("support", "general") \
                    and not any(i.name == "thanks" for i in intents):
                replies.insert(0, t(lang, "tone_carried" if carried else f"tone_{tone}"))
            if not replies:
                if state.get("last_bot_action") == "clarify_intent":
                    replies.append(t(lang, "no_evidence"))           # asked once already: offer a person instead
                    state["pending"] = {"type": "confirm", "offer": "agent"}
                else:
                    replies.append(t(lang, "clarify_intent"))
                    state["last_bot_action"] = "clarify_intent"
            else:
                state["last_bot_action"] = "replied" if not any(r == t(lang, "clarify_intent") for r in replies) \
                    else "clarify_intent"
            return self._finish(sid, state, text, lang, sent.label, replies, answers, meta, notes, principal)

    # ------------------------------------------------------------ diagnosis, safety, feedback, evidence
    def _tr(self, text: str, lang: str) -> str:
        """Diagnosis questions and cause labels are written in English in the dataset; shown in the reply language."""
        if lang == "en" or self.llm is None or not text:
            return text
        try:
            return translate_with_llm(self.llm, text, lang, [])
        except Exception:  # noqa: BLE001 - LLMUnavailable or a rejected translation: English is still correct
            return text

    def _mask_products(self, text: str) -> str:
        try:
            aliases = self.assistant()._aliases()
        except Exception:  # noqa: BLE001 - no knowledge base yet
            return text
        out = text or ""
        low = out.lower()
        for a in aliases:                       # longest first
            if len(a) >= 3 and a in low:
                out = re.sub(rf"\b{re.escape(a)}\b", "the product", out, flags=re.I)
                low = out.lower()
        return out

    def _relevant_history(self, history: list[dict] | None, question: str, product: str | None) -> list[dict]:
        """Of the last 50 messages, the ones that help the model understand THIS question: the last 6 always (what
        "it" / "that one" refers to), older ones only if they are about the same product or share its topic words.
        An unrelated earlier topic (another product) is left out, so it cannot leak into the answer."""
        if not history:
            return []
        recent = history[-6:]
        older = history[:-6]
        terms = set(re.findall(r"[a-z0-9]{4,}", (question or "").lower()))
        if product:
            terms |= set(re.findall(r"[a-z0-9]{3,}", product_label(product, self.cfg).lower()))
        stop = {"what", "which", "does", "have", "this", "that", "with", "about", "your", "there", "they", "from", "will"}
        terms -= stop
        keep = [m for m in older if terms & set(re.findall(r"[a-z0-9]{3,}", (m.get("text") or "").lower()))]
        return keep[-20:] + recent

    @staticmethod
    def evidence_level(res) -> dict:
        """How well the knowledge base supports an answer: shown under every answer (and returned by the API).

        strong   - best passage relevance >= 0.60 and every sentence verified against its source
        moderate - relevance >= 0.45 and at least 80 % of the answer verified
        limited  - relevance between the threshold (0.30) and 0.45: answered, but read the cited source
        none     - nothing in our documents supports an answer (the assistant declined)
        """
        if res.status != "answered":
            return {"level": "none", "label": "No supporting document found", "score": round(res.retrieval_score, 3),
                    "grounding": 0.0, "sources": 0, "documents": [], "cross_document": False}
        docs = list(dict.fromkeys(c.doc_id for c in res.citations))
        s, g = float(res.retrieval_score), float(res.grounding)
        if s >= 0.60 and g >= 0.999:
            level, label = "strong", "Strong evidence"
        elif s >= 0.45 and g >= 0.8:
            level, label = "moderate", "Moderate evidence"
        else:
            level, label = "limited", "Limited evidence - please check the cited source"
        return {"level": level, "label": label, "score": round(s, 3), "grounding": round(g, 3), "sources": len(docs),
                "documents": docs, "cross_document": len(docs) > 1}

    def _safety_first(self, principal, state, lang, tone, replies, answers, audience, pivot) -> None:
        """Hazard reported (sparks, smoke, swollen battery, overheating, shock): the safety manual's steps first."""
        replies.append(t(lang, "safety_first"))
        before = len(replies)
        self._answer(Intent("safety", 0.95, pivot), principal, state, lang, tone, replies, answers, 0.0, audience,
                     skip_clarify=True, quiet_miss=True,
                     only_docs=["troubleshooting/electrical_safety", "troubleshooting/charging_battery"])
        if len(replies) == before:
            replies.pop()          # nothing retrieved: the escalation message below still goes out
        if (state.get("pending") or {}).get("type") == "confirm":
            state["pending"] = None   # we are escalating anyway

    def _new_issue(self, flow: dict, state: dict) -> dict:
        prod = (state.get("entities") or {}).get("product")
        state["issue"] = {"flow": flow["id"], "symptom": flow["label"], "product": prod,
                          "product_label": product_label(prod, self.cfg) if prod else "",
                          "answers": [], "tried": [], "tried_causes": [], "status": "open",
                          "started": self.clock.now().isoformat()}
        return state["issue"]

    def _diagnosis_start(self, intent, principal, state, lang, tone, replies, answers, audience) -> bool:
        if intent.name not in ("technical", "product_info", "other") or (state.get("pending") or {}).get("type"):
            return False
        from .rag.assistant import PROBLEM, SELECTION
        if SELECTION.search(intent.text) and not re.search(r"\b(my|mine|i have|i bought)\b", intent.text, re.I):
            return False      # choosing a product ("which monitor has 144 Hz?") is not a problem to diagnose
        from .rag.assistant import PRICE_ASK, RATING_ASK
        if (PRICE_ASK.search(intent.text) or RATING_ASK.search(intent.text)) and not PROBLEM.search(intent.text):
            return False      # a price / rating question that happens to contain a symptom-like word ("64GB")
        prod = (state.get("entities") or {}).get("product")
        flow = self.diagnoser.match(intent.text, prod)
        if flow is None:
            groups = (self.diagnoser.groups_of_product(prod) if prod else set()) or self.diagnoser.groups_in_text(intent.text)
            docs = self.diagnoser.docs_for_groups(groups) if PROBLEM.search(intent.text) else []
            if docs:
                # a problem with no matching flow ("my netgear router keeps disconnecting"): answer from the manuals
                # of that product's category, never from another category's guide (e.g. the Bluetooth guide)
                n0 = len(answers)
                self._answer(intent, principal, state, lang, tone, replies, answers, 0.0, audience, only_docs=docs)
                if answers[n0:] and answers[n0]["status"] == "answered":
                    return True
                # nothing in those manuals: fall back to the normal search
                del answers[n0:]
                while replies and replies[-1] in (t(lang, "no_evidence"), t(lang, "no_evidence_domain")):
                    replies.pop()
                if (state.get("pending") or {}).get("offer") == "agent":
                    state["pending"] = None
            return False
        issue = self._new_issue(flow, state)
        step = self.diagnoser.start(flow)
        opt = self.diagnoser.pick(intent.text, step.node)     # "not showing up on my Mac": already answered
        if opt is not None:
            issue["answers"].append(opt["label"])
            nxt = self.diagnoser.step(flow, opt["next"])
            if nxt.kind == "leaf":
                self._answer_leaf(flow, opt["next"], principal, state, lang, tone, replies, answers, audience)
                return True
            step = nxt
        # a general first answer from this problem's guides, then one question to narrow the cause down
        self._answer(intent, principal, state, lang, tone, replies, answers, 0.0, audience,
                     only_docs=self.diagnoser.guides(flow))
        if (state.get("pending") or {}).get("type") in ("choice", "confirm"):
            return True           # the answer itself needs a reply first (which product? / shall I connect you?)
        # asked at the end of the reply, after any other request in the same message has been answered
        state["_diag_q"] = self._tr(self.diagnoser.question_text(step.node), lang)
        state["pending"] = {"type": "diagnose", "flow": flow["id"], "node": step.node_id}
        return True

    def _answer_leaf(self, flow, leaf_id, principal, state, lang, tone, replies, answers, audience,
                     nxt: bool = False) -> None:
        leaf = flow["leaves"][leaf_id]
        issue = state.get("issue") or self._new_issue(flow, state)
        replies.append(t(lang, "diag_next" if nxt else "diag_cause", cause=self._tr(leaf["cause"], lang)))
        n0 = len(answers)
        self._answer(Intent("technical", 0.9, self.diagnoser.leaf_query(flow, leaf)), principal, state, lang, tone,
                     replies, answers, 0.0, audience, skip_clarify=True, only_docs=[leaf["doc"]],
                     sections=leaf.get("sections"))
        if leaf.get("warranty") and answers[n0:] and answers[n0]["status"] == "answered":
            # cross-document: the manual's fix plus what the warranty policy says if the fault remains
            replies.append(t(lang, "diag_warranty"))
            self._answer(Intent("warranty", 0.9, "fault after the return window raise a warranty ticket order ID "
                                "serial number video of the fault"), principal, state, lang, tone, replies, answers,
                         0.0, audience, skip_clarify=True, quiet_miss=True, only_docs=["policies/warranty_policy"],
                         sections=["How to claim", "Not covered"])
            if answers[-1]["status"] != "answered" and replies and replies[-1] == t(lang, "diag_warranty"):
                replies.pop()
        issue["tried"].append(leaf_id)
        issue["tried_causes"].append(leaf["cause"])
        issue["last_sources"] = [c["doc_id"] for a in answers[n0:] for c in a.get("citations", [])]
        if any(a["status"] == "answered" for a in answers[n0:]):
            replies.append(t(lang, "diag_check"))
            state["pending"] = {"type": "diagnose_check", "flow": flow["id"], "leaf": leaf_id}

    def _record_feedback(self, principal, state, solved: bool, note: str = "") -> None:
        issue = state.get("issue") or {}
        self.db.execute("INSERT INTO feedback(ts, customer_id, session_id, solved, flow, cause, sources, question, note) "
                        "VALUES (?,?,?,?,?,?,?,?,?)",
                        (self.clock.now().isoformat(), principal.id, state.get("_sid"), int(bool(solved)),
                         issue.get("flow"), (issue.get("tried_causes") or [None])[-1],
                         ", ".join(issue.get("last_sources", [])), mask_text((state.get("last_topic") or {}).get("text", ""))[:300],
                         mask_text(note)[:300]))
        self.metrics.record("solution_feedback", 1.0 if solved else 0.0)

    def _diagnosis_turn(self, principal, state, clean, pivot, lang, audience, meta) -> dict | None:
        """Handle a reply inside a diagnosis (an option, "yes it worked", "still not working") or a feedback click.
        Returns None when the message is something else, so the normal pipeline answers it."""
        fb = self._feedback.pop(principal.id, None)
        if principal.role != "customer":
            return None
        if detect_risks(clean) or detect_risks(pivot):
            if (state.get("pending") or {}).get("type") in ("diagnose", "diagnose_check"):
                state["pending"] = None      # a hazard is handled by the safety path, not by the diagnosis
            return None
        pending = state.get("pending") or {}
        issue = state.get("issue")
        replies: list[str] = []
        answers: list[dict] = []
        tone = "neutral"
        if pending.get("type") == "diagnose" and fb is None:
            flow = self.diagnoser.flow(pending["flow"])
            node = (flow or {}).get("nodes", {}).get(pending.get("node"))
            if not flow or not node:
                state["pending"] = None
                return None
            opt = self.diagnoser.pick(pivot, node) or self.diagnoser.pick(clean, node)
            new_q = classify(pivot)
            if opt is None and new_q.name not in ("other", "technical", "greeting", "thanks"):
                state["pending"] = None      # "can I get a refund?" instead of an option: answer that question
                return None
            if opt is None:
                if pending.get("reasked") or len(pivot.split()) > 6:
                    state["pending"] = None   # a new question: answer it normally
                    return None
                pending["reasked"] = True
                return {"replies": [t(lang, "diag_pick"), self._tr(self.diagnoser.question_text(node), lang)],
                        "answers": []}
            issue = issue or self._new_issue(flow, state)
            issue["answers"].append(opt["label"])
            meta["diagnosis"] = {"flow": flow["id"], "answer": opt["label"]}
            state["pending"] = None
            step = self.diagnoser.step(flow, opt["next"])
            if step.kind == "ask":
                state["pending"] = {"type": "diagnose", "flow": flow["id"], "node": step.node_id}
                replies.append(self._tr(self.diagnoser.question_text(step.node), lang))
            else:
                self._answer_leaf(flow, opt["next"], principal, state, lang, tone, replies, answers, audience)
            state["last_topic"] = {"text": issue["symptom"], "products": [issue["product"]] if issue.get("product") else []}
            return {"replies": replies, "answers": answers}

        in_check = pending.get("type") == "diagnose_check"
        open_issue = bool(issue and issue.get("status") == "open" and self.diagnoser.flow(issue.get("flow", "")))
        solved = fb
        if solved is None and (in_check or open_issue):
            if in_check and SOLVED.search(pivot or clean):
                solved = True
            elif NOT_SOLVED.search(clean) or NOT_SOLVED.search(pivot):
                solved = False
        if solved is None:
            if in_check:
                state["pending"] = None    # moved on to another question
            return None
        if not in_check and not open_issue and fb is None:
            return None
        if not solved and not in_check and self._live_ticket(state):
            return None                    # already with the team: the ticket path updates it
        self._record_feedback(principal, state, solved, clean)
        meta["feedback"] = {"solved": solved}
        state["pending"] = None
        if solved:
            if issue and issue.get("status") == "open":
                issue["status"] = "solved"
                state["resolved"] = True
                return {"replies": [t(lang, "diag_solved")], "answers": []}
            return {"replies": [t(lang, "feedback_thanks")], "answers": []}
        if open_issue:
            flow = self.diagnoser.flow(issue["flow"])
            nxt = self.diagnoser.next_leaf(flow, issue["tried"])
            if nxt:
                self._answer_leaf(flow, nxt[0], principal, state, lang, tone, replies, answers, audience, nxt=True)
                return {"replies": replies, "answers": answers}
            issue["status"] = "unresolved"
            state["pending"] = {"type": "confirm", "offer": "ticket"}
            return {"replies": [t(lang, "diag_exhausted")], "answers": []}
        state["pending"] = {"type": "confirm", "offer": "agent"}
        return {"replies": [t(lang, "feedback_sorry")], "answers": []}

    def feedback(self, principal: Principal, solved: bool, session_id: str | None = None) -> dict:
        """The "Did this solve it?" buttons: recorded, then answered like the customer's own yes/no."""
        session, _ = self.sessions.resume_or_create(principal.id)
        lang = ((session.get("state") or {}).get("language_history") or ["en"])[-1]
        self._feedback[principal.id] = bool(solved)
        return self.chat(principal, t(lang, "fb_yes" if solved else "fb_no"), session_id=session_id)

    def _update_mood(self, state: dict, sent, has_risk: bool, thanked: bool, now) -> tuple[str, bool]:
        """Persist sentiment across turns: a frustrated customer stays handled with care for a few turns."""
        turns = int(self.cfg.get("sentiment.mood_persistence_turns", 3))
        mood = state.get("mood") or {"label": "neutral", "turns_left": 0}
        carried = False
        if sent.label in ("negative", "frustrated", "sarcastic", "urgent"):
            mood = {"label": sent.label, "confidence": sent.confidence, "turns_left": turns, "since": now.isoformat()}
            effective = sent.label
        elif sent.label == "positive" or thanked:
            mood = {"label": "positive", "confidence": sent.confidence, "turns_left": 0, "since": now.isoformat()}
            effective = "positive"
        elif mood.get("turns_left", 0) > 0 and mood.get("label") not in ("neutral", "positive"):
            effective, carried = mood["label"], True
            mood = dict(mood, turns_left=mood["turns_left"] - 1)
        else:
            mood = {"label": "neutral", "turns_left": 0}
            effective = "neutral"
        state["mood"] = mood
        return tone_for_label(effective, has_risk), carried

    def _live_ticket(self, state: dict) -> dict | None:
        tid = (state.get("active_issue") or {}).get("ticket_id")
        tk = self.tickets.get(tid) if tid else None
        return tk if tk and tk["status"] != "closed" else None

    def _answer(self, intent, principal, state, lang, tone, replies, answers, min_ic, audience="customer",
                skip_clarify=False, product=None, heading=None, prefer_policy=False,
                extra_codes=(), quiet_miss=False, only_docs=None, sections=None) -> None:
        if skip_clarify and intent.name == "other" and not extra_codes:
            return
        if intent.name == "other" and len(intent.text.split()) < 3 and not product and not extra_codes:
            if not skip_clarify:
                replies.append(t(lang, "clarify_intent"))
            return
        assistant = self.assistant()
        product = product or state.get("entities", {}).get("product")
        query = intent.text + ("".join(f" error {c}" for c in extra_codes) if extra_codes else "")
        # the conversation so far (last 50 messages) goes to the model so it understands references; it is context,
        # never evidence - answers are still grounded only in the retrieved sources
        hist = self._relevant_history(self.sessions.history(state["_sid"], 50), intent.text, product) \
            if state.get("_sid") else None
        res = assistant.answer(query, principal, self.clock.now().date(), region=state.get("region"), history=hist,
                               product=product if product and product in assistant.retriever.products else None,
                               tone=tone, language=assistant.retriever.source_language, prefer_policy=prefer_policy,
                               only_docs=only_docs, sections=sections)
        self.metrics.record("retrieval_confidence", res.confidence if res.status == "answered" else 0.0)
        # feedback loop: every question with what was retrieved and what was answered (masked), so a thumbs-down can
        # be traced to its retrieval and fixed in the knowledge base or the retrieval rules (scripts/review_feedback.py)
        hits = ((res.trace or {}).get("retrieval") or {}).get("hits") or []
        self.db.execute("INSERT INTO qa_log(ts, session_id, question, status, retrieved, cited, top_score, evidence, "
                        "generator, answer) VALUES (?,?,?,?,?,?,?,?,?,?)",
                        (self.clock.now().isoformat(), state.get("_sid"), mask_text(intent.text)[:500], res.status,
                         dumps(hits[:5]), ", ".join(c.doc_id for c in res.citations), round(res.retrieval_score, 3),
                         self.evidence_level(res)["level"], res.generator, mask_text(res.answer or "")[:1500]))
        if res.status in ("no_evidence", "not_in_catalog", "unknown_code") and principal.role == "customer":
            # "unanswered questions are your roadmap": what the knowledge base should cover next (masked)
            self.db.execute("INSERT INTO unanswered(ts, status, question, language, top_score, detail) VALUES (?,?,?,?,?,?)",
                            (self.clock.now().isoformat(), res.status, mask_text(intent.text)[:500], lang,
                             round(res.retrieval_score, 3), ", ".join(res.unknown_models or res.unknown_codes)))
        answers.append({"request": intent.text, "intent": intent.name, "intent_confidence": intent.confidence,
                        "status": res.status, "confidence": res.confidence,
                        "citations": [c.__dict__ for c in res.citations], "historical": res.historical,
                        "reference_date": res.reference_date, "unsupported_claims": res.unsupported_claims,
                        "links_removed": res.links_removed, "unknown_codes": res.unknown_codes,
                        "unknown_models": res.unknown_models, "generator": res.generator,
                        "evidence": self.evidence_level(res)})
        if res.status == "answered":
            # grounded in the approved source documents, then produced in the reply language: the approved
            # translation of the same document version, or (with an LLM configured) a checked translation
            translate = None
            if lang != assistant.retriever.source_language and self.llm is not None:
                def translate(text: str, _lang=lang) -> str:
                    try:
                        return translate_with_llm(self.llm, text, _lang, extract_entities(text, self.cfg).protected_spans())
                    except LLMUnavailable:
                        log.warning("translation unavailable; English source text shown with a notice")
                        raise
            body, _localised = render_answer(res, lang, assistant.retriever, audience, heading, self.cfg, translate)
            # all prices are US dollars: the catalogue (Amazon US) and Volt's own fees are both priced in dollars
            replies.append(body)
            plan = self._care_plan_for(intent.text, res, product)
            if plan:
                # cross-document: the warranty does not cover accidental damage, and this product has a separate,
                # paid Volt Care+ plan that does - shown as its own, clearly labelled answer, never mixed in
                replies.append(t(lang, "plan_option"))
                self._answer(Intent("warranty", 0.9, "Volt Care+ eligibility price cover"), principal, state, lang,
                             tone, replies, answers, 0.0, audience, skip_clarify=True, quiet_miss=True,
                             only_docs=[plan])
                if answers[-1]["status"] != "answered" and replies[-1] == t(lang, "plan_option"):
                    replies.pop()
        elif res.status == "clarify_product":
            opts = res.clarify_options
            state["pending"] = {"type": "choice", "question": intent.text, "options": opts,
                                "raw": mask_text(state.get("_current_text", ""))[:500]}
            replies.append(t(lang, "clarify_product", options=", ".join(
                f"{n}) {product_label(o, self.cfg)}" for n, o in enumerate(opts, 1))))
        elif res.status == "refused_injection":
            replies.append(t(lang, "injection"))
        elif res.status == "not_in_catalog":
            replies.append(t(lang, "not_in_catalog", items=", ".join(res.unknown_models)) + " " + t(lang, "offer_agent"))
            state["pending"] = {"type": "confirm", "offer": "agent"}
            state.setdefault("unanswered", []).append(intent.text)
        elif res.status == "unknown_code":
            replies.append(t(lang, "unknown_code", codes=", ".join(res.unknown_codes)))
            state["pending"] = {"type": "confirm", "offer": "agent"}
            state.setdefault("unanswered", []).append(intent.text)
        else:
            if intent.name == "other" and intent.confidence < min_ic and not skip_clarify \
                    and len(intent.text.split()) < 5 and res.retrieval_score < 0.2:
                # too short to search on ("hmm", "the thing"): ask what it is about. A full question that our
                # documents do not cover is declined plainly instead (see below).
                replies.append(t(lang, "clarify_intent"))
            elif quiet_miss:
                pass   # the file itself was answered above; no "couldn't find this" on top of it
            elif self._off_topic(intent, res, state):
                # not about the store, its products or electronics support ("what is hypothesis testing?"): a clear
                # guardrail - no "shall I connect you with an agent?", never counted towards a ticket
                replies.append(t(lang, "off_topic"))
                answers.append({"request": intent.text, "intent": intent.name, "status": "out_of_scope",
                                "answer": "", "citations": [], "confidence": 0.0,
                                "retrieval_score": round(float(getattr(res, "retrieval_score", 0) or 0), 3),
                                "evidence": {"level": "none", "sources": 0}})
                state["_off_topic_turn"] = True
                return
            elif state.get("_scope") == "in_scope" and intent.name in ("other", "product_info", "technical") \
                    and not getattr(res, "unknown_models", None):
                # an electronics question our documents don't cover: say it is in scope but not documented,
                # and offer what we can do - never treated as off-topic, never guessed
                replies.append(t(lang, "no_evidence_domain"))
                state["pending"] = {"type": "confirm", "offer": "agent"}
            else:
                replies.append(t(lang, "no_evidence"))
                state["pending"] = {"type": "confirm", "offer": "agent"}
            state.setdefault("unanswered", []).append(intent.text)

    SUPPORT_INTENTS_ = None   # (kept for reference; see conversation_policy.SUPPORT_INTENTS)
    SUPPORT_INTENTS = {"refund", "payment", "duplicate_payment", "emi", "warranty", "delivery", "technical",
                       "order_status", "account_access", "account_compromise", "safety", "legal", "product_info",
                       "ticket_status", "human_agent"}

    def _off_topic(self, intent, res, state: dict | None = None) -> bool:
        """A question outside the assistant's domain: no support intent, no product or brand of ours, no code, and
        nothing in the knowledge base answered it. Questions about the store itself (opening hours, stock price,
        a showroom) are in-domain and keep their own answer or decline."""
        if classify_scope(intent.text, self._names_a_product(intent.text)).verdict == "out_of_scope":
            return True       # "what is hypothesis testing?" inside a longer message or a support chat
        if intent.name in self.SUPPORT_INTENTS:
            return False
        if state and (state.get("support_topic") or state.get("issue") or state.get("active_issue")
                      or state.get("last_topic")) and not GENERAL_QUESTION.search(intent.text):
            return False      # a follow-up in a real support conversation ("again the same problem") is in scope
        trace = getattr(res, "trace", {}) or {}
        # a product named in this question (not one carried over from earlier turns) keeps it in scope
        if self._names_a_product(intent.text) or trace.get("codes") or getattr(res, "unknown_models", None):
            return False
        words = intent.text.lower()
        if re.search(r"\b(volt|order|store|shop|deliver|refund|return|warrant|product|device|gadget|electronic|"
                     r"speaker|headphone|earbud|laptop|tv|monitor|camera|watch|phone|charger|cable|ssd|drive|router|"
                     r"battery|bluetooth|wi-?fi|app|account|ticket|invoice|price|discount|offer)\w*", words):
            return False
        return float(getattr(res, "retrieval_score", 0) or 0) < float(self.cfg.get("rag.min_relevance", 0.30))

    def _genuine_issue(self, state: dict, intents, ents) -> bool:
        """Tickets are for real support problems: a support intent in this conversation, an order ID, a device
        problem being diagnosed, or an open issue - not frustration about an off-topic question."""
        real = [i for i in intents if i.name in self.SUPPORT_INTENTS - {"product_info", "payment"}
                or (i.name == "payment" and PAYMENT_PROBLEM.search(i.text or ""))]
        if real:
            state["support_topic"] = True
        if ents.order_ids or state.get("issue") or state.get("active_issue"):
            state["support_topic"] = True
        return bool(state.get("support_topic"))

    DAMAGE = re.compile(r"\b(accident\w*|drop(ped)?|fell|crack\w*|broken screen|screen (broke|replacement)|liquid|water damage|"
                        r"spill\w*|physical damage|data (loss|recovery)|drive fail\w*)\b", re.I)

    def _care_plan_for(self, question: str, res, product: str | None) -> str | None:
        """The Volt Care+ plan document to add after a warranty answer about accidental damage, if this product has one."""
        if not self.DAMAGE.search(question or "") or re.search(r"volt[\s-]*care|care ?\+|protection plan", question, re.I):
            return None
        if not any(c.doc_id == "policies/warranty_policy" for c in res.citations):
            return None
        prods = [product] if product else self.assistant().retriever.detect_products(question)
        for c in self.assistant().index.chunks:
            if c.doc_id.startswith("product/volt_care_") and c.metadata.get("product") in prods:
                return c.doc_id
        return None

    def _ticket_status_reply(self, principal: Principal, text: str, lang: str) -> str:
        mine = self.tickets.for_customer(principal.id)
        asked = [m.upper() for m in re.findall(r"\bTKT-\d{8}-[A-Z0-9]{6}\b", text, re.I)]
        if asked:
            own = [x for x in mine if x["ticket_id"] in asked]
            if not own:
                self.access.audit(principal.id, "ticket:read", False, f"asked for {asked[0]}")
                return t(lang, "ticket_not_yours")
            rows = own
        else:
            rows = [x for x in mine if x["status"] not in ("closed",)][:3]
            if not rows:
                return t(lang, "no_tickets")
        return "\n".join(t(lang, "ticket_status", ticket=x["ticket_id"],
                           status=t(lang, f"status_{x['status']}", team=t(lang, f"team_{x['category']}")))
                         for x in rows)

    def _collect_notifications(self, customer_id: str) -> list[str]:
        notes: list[str] = []
        for row in self.db.query("SELECT session_id FROM sessions WHERE customer_id=? ORDER BY created_at", (customer_id,)):
            notes += self.queue.pending_notifications(row["session_id"])
        notes += self.queue.pending_notifications(f"inbox:{customer_id}")   # tickets raised from the form
        return notes

    def notify_customer(self, ticket: dict, key: str, params: dict) -> None:
        """Localised message to the customer who owns ``ticket`` (shown on their next turn / UI poll)."""
        lang = (ticket.get("data") or {}).get("language") or "en"
        sid = ticket.get("session_id") or (f"inbox:{ticket['customer_id']}" if ticket.get("customer_id") else None)
        if sid:
            self.queue.notify(sid, t(lang, key, ticket=ticket["ticket_id"], **params))

    # ------------------------------------------------------ self-service tickets
    TICKET_CATEGORIES = ("billing", "technical", "orders", "security", "safety", "general")

    def _own_ticket(self, principal: Principal, ticket_id: str) -> dict:
        t_ = self.tickets.get(ticket_id)
        if not t_ or t_["customer_id"] != principal.id:
            if t_:
                self.access.audit(principal.id, "ticket:access_other", False, ticket_id)
            raise KeyError("unknown ticket")          # same answer as a ticket that doesn't exist
        return t_

    def _ticket_language(self, principal: Principal, text: str) -> str:
        profile = self.users.get(principal.id) or {}
        if profile.get("language_pref") and profile["language_pref"] != "auto":
            return profile["language_pref"]
        lr = detect_language(text, self.cfg.get("languages.supported", ["en"]))
        lang, _ = response_language(lr.language, lr.confidence, lr.script,
                                    supported=self.cfg.get("languages.supported", ["en"]),
                                    min_conf=float(self.cfg.get("languages.min_language_confidence", 0.45)),
                                    prev=None, prior=profile.get("language"),
                                    hinglish=bool(self.cfg.get("languages.hinglish_replies", True)))
        return lang

    def raise_ticket(self, principal: Principal, form: dict) -> dict:
        """A ticket the customer raises themselves (Help > Raise a ticket). It goes through the same
        structured pipeline as an escalated conversation: extraction, mandatory fields, priority,
        routing, duplicate detection and a masked handoff summary."""
        self.access.require(principal, "tickets:self", "raise ticket")
        subject = " ".join(str(form.get("subject") or "").split())[:120]
        description = str(form.get("description") or "").strip()[:4000]
        order_field = str(form.get("order_id") or "").strip()[:40]
        category = str(form.get("category") or "general")
        lang = self._ticket_language(principal, f"{subject}. {description}")
        errors = {}
        if len(subject) < 4:
            errors["subject"] = t(lang, "tf_subject")
        if len(description.split()) < 5:
            errors["description"] = t(lang, "tf_description")
        if category not in self.TICKET_CATEGORIES:
            errors["category"] = t(lang, "tf_category")
        order_ids = []
        if order_field:
            order_ids = extract_entities(f"order {order_field}", self.cfg).order_ids
            if not order_ids:
                errors["order_id"] = t(lang, "tf_order_format")
        if errors:
            from .security.accounts import ValidationError
            raise ValidationError(errors)
        profile = self.users.get(principal.id) or {}
        text = f"{subject}. {description}"
        if detect_injection(text).is_injection:
            text, _ = sanitize(text)
            self.metrics.incr("injection_blocked", source="ticket_form")
        ents = extract_entities(text, self.cfg)
        sent = self.sentiment.analyze(text, [], 1)
        sid_row = self.db.one("SELECT session_id FROM sessions WHERE customer_id=? ORDER BY last_activity DESC LIMIT 1",
                              (principal.id,))
        draft = TicketDraft(sid_row["session_id"] if sid_row else None, principal.id,
                            customer_name=profile.get("name") or None, email=profile.get("email") or None,
                            phone=profile.get("phone") or None)
        draft.order_ids = order_ids or ents.order_ids
        draft.dates = ents.dates
        draft.amounts = [{"value": a.value, "currency": a.currency, "raw": a.raw} for a in ents.amounts]
        draft.products, draft.product_codes, draft.error_codes = ents.products, ents.product_codes, ents.error_codes
        draft.issue_description = text[:1500]
        draft.sentiment, draft.sentiment_confidence, draft.language = sent.label, sent.confidence, lang
        draft.category_hint, draft.subject, draft.source = category, subject, "customer_form"
        out = self.tickets.create(draft)
        if out["status"] == "rejected":
            from .security.accounts import ValidationError
            raise ValidationError({"issue_description": t(lang, "injection" if out.get("reason") == "prompt_injection"
                                                           else "off_topic")})
        if out["status"] == "needs_info":
            from .security.accounts import ValidationError
            names = {"order_id": "tf_order_required", "customer_name": "tf_name", "contact": "tf_contact",
                     "issue_description": "tf_description"}
            raise ValidationError({f: t(lang, names.get(f, "tf_description")) for f in out["missing"]})
        tid = out["ticket_id"]
        if out["status"] == "duplicate":
            self.tickets.customer_message(tid, text)
            self.access.audit(principal.id, "ticket:raise", True, f"duplicate of {tid}")
            return {"status": "duplicate", "ticket": self.tickets.public(self.tickets.get(tid)),
                    "message": t(lang, "ticket_form_duplicate", ticket=tid)}
        self.access.audit(principal.id, "ticket:raise", True, tid)
        tk = self.tickets.get(tid)
        return {"status": "created", "ticket": self.tickets.public(tk),
                "message": t(lang, "ticket_form_created", ticket=tid, team=t(lang, f"team_{tk['category']}"))}

    def ticket_detail_for_customer(self, principal: Principal, ticket_id: str) -> dict:
        tk = self._own_ticket(principal, ticket_id)
        data = tk["data"]
        lang = data.get("language") or "en"
        return {**self.tickets.public(tk), "team_label": t(lang, f"team_{tk['category']}"),
                "description": mask_text((data.get("issue") or {}).get("description", ""))[:2000],
                "order_ids": (data.get("order") or {}).get("order_ids", []),
                "attachments": [{"status": e.get("status"), "verified": mask_obj(e.get("verified", {}))}
                                for e in data.get("evidence", []) if e.get("upload_id")],
                "timeline": self.tickets.customer_timeline(ticket_id),
                "can_reply": tk["status"] != "closed",
                "actions": [a for a, ok in (("resolve", tk["status"] in TICKET_OPEN), ("reopen", tk["status"] == "resolved"),
                                            ("close", tk["status"] in TICKET_OPEN + ("resolved",))) if ok]}

    def ticket_message_from_customer(self, principal: Principal, ticket_id: str, text: str) -> dict:
        self._own_ticket(principal, ticket_id)
        clean = text if not detect_injection(text).is_injection else sanitize(text)[0]
        self.tickets.customer_message(ticket_id, clean)
        return self.ticket_detail_for_customer(principal, ticket_id)

    def ticket_action_from_customer(self, principal: Principal, ticket_id: str, action: str) -> dict:
        self._own_ticket(principal, ticket_id)
        self.tickets.customer_action(ticket_id, action, principal.id)
        self.access.audit(principal.id, f"ticket:{action}", True, ticket_id)
        return self.ticket_detail_for_customer(principal, ticket_id)

    def attach_to_ticket(self, principal: Principal, ticket_id: str, filename: str, data: bytes, note: str = "") -> dict:
        """Evidence for a ticket: the same safety checks, OCR and comparison as a chat upload,
        compared with what the ticket says. The file is deleted after the retention period."""
        self.access.require(principal, "upload", filename)
        tk = self._own_ticket(principal, ticket_id)
        if tk["status"] == "closed":
            raise ValueError("this ticket is closed; please raise a new ticket")
        lang = tk["data"].get("language") or "en"
        session, _ = self.sessions.resume_or_create(principal.id)
        compare_with = f"{(tk['data'].get('issue') or {}).get('description', '')} {note}"

        def record(result: dict) -> None:
            self.tickets.add_evidence(ticket_id, {"upload_id": result.get("upload_id"), "status": result.get("status"),
                                                  "verified": (result.get("evidence") or {}).get("verified", {})})

        res = self.files.handle_upload(session["session_id"], filename, data, compare_with, lang=lang, on_done=record)
        if res.get("status") != "processing_in_background":
            if res.get("upload_id"):
                record(res)
            else:   # rejected before storage: note it on the ticket, without the file
                self.tickets._event(ticket_id, "attachment", f"file rejected: {res.get('reason')}")
        else:
            self.tickets._event(ticket_id, "attachment", f"file {res.get('upload_id', '')[:8]}: processing_in_background")
        if note.strip():
            self.tickets.customer_message(ticket_id, note)
        return {"upload": {"status": res.get("status"), "job_id": res.get("job_id")},
                "message": res["message"] if lang == "en" else upload_reply(res, lang),
                "ticket": self.ticket_detail_for_customer(principal, ticket_id)}

    @staticmethod
    def _action_allowed(text: str) -> bool:
        """Independent of the LLM and of the routing above: a message that tries to change the assistant's rules,
        or is about another subject entirely, can never create, update or escalate a ticket."""
        # the backend gate is deliberately conservative (it sees raw text in any language): it blocks rule-change
        # attempts and messages that are clearly about an unrelated subject; routing above judges meaning
        from .domain_guard import classify_scope_lexical
        return not detect_injection(text or "").is_injection and \
            classify_scope_lexical(text or "").verdict != "out_of_scope"

    def _touch_active_ticket(self, state: dict, text: str) -> None:
        tid = (state.get("active_issue") or {}).get("ticket_id")
        if tid and self._action_allowed(text):
            self.tickets.customer_replied(tid)

    def _update_entities(self, state: dict, ents, correcting: bool) -> list[tuple[str, str]]:
        known = state.setdefault("entities", {})
        changes = []
        pairs = [("order_id", ents.order_ids[-1] if ents.order_ids else None),
                 ("email", ents.emails[-1] if ents.emails else None),
                 ("phone", ents.phones[-1] if ents.phones else None),
                 ("name", ents.names[-1] if ents.names else None),
                 ("product", ents.products[-1] if ents.products else None)]
        for fld, value in pairs:
            if not value:
                continue
            if known.get(fld) and known[fld] != value and correcting:
                changes.append((fld, value))
            known[fld] = value  # latest stated value wins; corrections are acknowledged explicitly
        return changes

    def _escalate_or_complete(self, sid, principal, state, triggered, sent, lang, text, risk_list=()) -> dict:
        out = {"replies": [], "escalations": []}
        if not self._action_allowed(text) and not risk_list:
            return out        # backend gate: no escalation or ticket from a rule-change attempt or off-topic text
        pending = state.get("pending_ticket")
        if not triggered and not pending:
            return out
        e = extract_entities(text, self.cfg)
        supplied = bool(e.names or e.emails or e.phones or e.order_ids)
        if pending and not triggered and not supplied:
            return out  # already asked for the details; don't repeat the request on every turn
        for cond, _reason, _urgent in triggered:
            state["escalated_conditions"].append(cond)
        conditions = (pending or {}).get("conditions", []) + [{"condition": c, "reason": r, "urgent": u}
                                                               for c, r, u in triggered]
        summary = f"{self.sessions.summarize(sid)} | latest: {text[:200]}"

        # an issue that already has a live ticket gets that ticket updated - one ticket, one message
        active = (state.get("active_issue") or {}).get("ticket_id")
        live = self.tickets.get(active) if active else None
        if live and live["status"] not in ("closed",):
            raised_any = False
            for c in conditions:
                if c.get("escalation_id"):
                    self.db.execute("UPDATE escalations SET ticket_id=? WHERE id=?", (active, c["escalation_id"]))
                    continue
                live, raised = self.tickets.add_to_existing(active, c["condition"], c["reason"],
                                                            [r.type for r in risk_list], sent.label, text)
                raised_any = raised_any or raised
                ev = self.escalations.record(sid, c["condition"], c["reason"], c["urgent"], summary, active)
                out["escalations"].append(ev.to_dict())
            state["pending_ticket"] = None
            out["ticket"] = self._ticket_meta(live, "updated")
            out["replies"].append(t(lang, "ticket_updated_priority" if raised_any else "ticket_updated", ticket=active))
            return out

        resolved = set(state.get("resolved_msgs", []))
        user_msgs = [m["text"] for m in self.sessions.history(sid, 50)
                     if m["role"] == "user" and m["text"] not in resolved] + [text]
        if state.get("issue") and state["issue"].get("status") != "solved":
            user_msgs.append(issue_summary(state["issue"]))   # the diagnosis so far travels with the ticket
        session = self.sessions.get(sid)
        draft = draft_from_conversation(sid, principal.id, user_msgs, state, sent.label, sent.confidence, lang,
                                        session["created_at"], self.cfg)
        if len(draft.issue_description.split()) < 3:
            # the escalation is about something we answered earlier (e.g. "am I eligible?" -> "yes, check it"):
            # describe the issue from the whole conversation instead of asking the customer again
            all_msgs = [m["text"] for m in self.sessions.history(sid, 50) if m["role"] == "user"] + [text]
            draft = draft_from_conversation(sid, principal.id, all_msgs, state, sent.label, sent.confidence, lang,
                                            session["created_at"], self.cfg)
        missing = self.tickets.missing_fields(draft)
        if missing:
            # record the escalation now (reason/condition/summary); the ticket follows once the details arrive
            for c in conditions[len((pending or {}).get("conditions", [])):]:
                ev = self.escalations.record(sid, c["condition"], c["reason"], c["urgent"], summary)
                c["escalation_id"] = ev.id
                out["escalations"].append(ev.to_dict())
            already_asked = bool(pending) and pending.get("missing") == missing and not supplied
            state["pending_ticket"] = {"conditions": conditions, "missing": missing}
            if not already_asked:
                key = "escalation_pending" if any(c["condition"] != "unresolved_conversation" for c in conditions) \
                    else "need_info"
                out["replies"].append(t(lang, key, fields=field_names(lang, missing)))
            return out
        try:
            res = self.tickets.create(draft)
        except Exception:  # noqa: BLE001 - never report a ticket the backend did not save
            log.exception("ticket creation failed")
            try:
                self.access.audit(principal.id if principal else None, "ticket:create", False, "backend error")
            except Exception:  # noqa: BLE001 - the database itself may be the failure
                pass
            out["replies"].append(t(lang, "ticket_failed"))
            return out
        state["pending_ticket"] = None
        if res["status"] == "rejected":      # the ticket service's own validation said no: nothing was saved
            out["replies"].append(t(lang, "injection" if res.get("reason") == "prompt_injection" else "off_topic"))
            return out
        ticket_id = res["ticket_id"]
        if ticket_id not in state["tickets"]:
            state["tickets"].append(ticket_id)
        ticket = res["ticket"]
        state["active_issue"] = {"ticket_id": ticket_id, "category": ticket["category"],
                                 "opened_at": self.clock.now().isoformat()}
        out["ticket"] = self._ticket_meta(ticket, res["status"])
        for c in conditions:
            if c.get("escalation_id"):
                self.db.execute("UPDATE escalations SET ticket_id=? WHERE id=?", (ticket_id, c["escalation_id"]))
                continue
            ev = self.escalations.record(sid, c["condition"], c["reason"], c["urgent"], summary, ticket_id)
            out["escalations"].append(ev.to_dict())
        if res["status"] == "duplicate":
            out["replies"].append(t(lang, "ticket_duplicate", ticket=ticket_id))
            return out
        urgent = any(c["urgent"] for c in conditions) or ticket["priority"] == "P1"
        queue, when = self.escalations.queue_for(urgent, self.clock.now())
        team = t(lang, f"team_{ticket['category']}")
        if queue == "on_call":
            out["replies"].append(t(lang, "escalated_on_call", ticket=ticket_id))
        elif queue == "next_business_day":
            out["replies"].append(t(lang, "escalated_next_day", ticket=ticket_id,
                                    when=datetime.fromisoformat(when).strftime("%a %d %b %H:%M")))
        elif queue == "priority":
            out["replies"].append(t(lang, "escalated_priority", ticket=ticket_id, team=team))
        else:
            out["replies"].append(t(lang, "escalated_standard", ticket=ticket_id, team=team))
        return out

    @staticmethod
    def _ticket_meta(ticket: dict, status: str) -> dict:
        return {"ticket_id": ticket["ticket_id"], "status": status, "priority": ticket["priority"],
                "queue": ticket["queue"], "assigned_to": ticket["assigned_to"], "group_id": ticket["group_id"],
                "team": ticket["category"], "ticket_status": ticket["status"]}

    def _finish(self, sid, state, text, lang, sentiment, replies, answers, meta, notes, principal=None) -> dict:
        seen, ordered = set(), []
        for r in replies:                  # identical lines never appear twice in one reply
            if r and r not in seen:
                seen.add(r)
                ordered.append(r)
        reply = "\n\n".join(ordered)
        state.pop("_current_text", None)   # raw text is never persisted in session state
        if principal is None or principal.role == "customer":
            reply = customer_safe(reply)
            notes = [customer_safe(n) for n in notes]
        self.sessions.add_message(sid, "user", text, lang, sentiment, {"intents": state.get("intents", [])[-3:]})
        self.sessions.add_message(sid, "assistant", reply, lang)
        self.sessions.save(sid, state, lang)
        return {"session_id": sid, "reply": reply, "language": lang, "answers": answers,
                "notifications": notes, "issue": self._issue_view(state), "quick_replies": self._quick_replies(state, lang),
                "awaiting": (state.get("pending") or {}).get("type"),
                **meta}

    @staticmethod
    def _issue_view(state: dict) -> dict | None:
        """The conversation's current problem (multi-turn issue memory), for the chat header and the API."""
        iss = state.get("issue")
        if not iss:
            return None
        return {"product": iss.get("product_label") or "", "symptom": iss.get("symptom"), "status": iss.get("status"),
                "answers": list(iss.get("answers", [])), "causes_checked": list(iss.get("tried_causes", []))}

    def _quick_replies(self, state: dict, lang: str) -> list[str]:
        """Tap-to-answer options for the question just asked (diagnosis options, yes/no)."""
        pend = state.get("pending") or {}
        if pend.get("type") == "diagnose":
            flow = self.diagnoser.flow(pend.get("flow", ""))
            node = (flow or {}).get("nodes", {}).get(pend.get("node"), {})
            return [o["label"] for o in node.get("options", [])]
        if pend.get("type") == "choice":
            return [product_label(o, self.cfg) for o in pend.get("options", [])]
        return []

    # --------------------------------------------------------------- upload
    def upload(self, principal: Principal, filename: str, data: bytes, message: str = "") -> dict:
        self.access.require(principal, "upload", filename)
        return self.chat(principal, message, upload={"filename": filename, "data": data})

    # ------------------------------------------------------------- periodic
    def periodic(self) -> dict:
        """Time-driven rules. Run every ~30 s by the scheduler (or manually with a FakeClock)."""
        report = {"sessions_ended": self.sessions.end_inactive(), "negative_timeouts": 0}
        for row in self.db.query("SELECT session_id, customer_id FROM sessions WHERE status='active'"):
            with self.sessions.lock(row["session_id"]):
                s = self.sessions.get(row["session_id"])
                state = s["state"]
                trig = self.escalations.check_unresolved(state, self.clock.now())
                if not trig:
                    continue
                cond, reason, urgent = trig[0]
                state["escalated_conditions"].append(cond)
                e = self.escalations.record(row["session_id"], cond, reason, urgent,
                                            f"{self.sessions.summarize(row['session_id'])}")
                self.queue.notify(row["session_id"], t(s["language"] or "en", "flagged_to_team"))
                state["pending_ticket"] = state.get("pending_ticket") or {"conditions": []}
                state["pending_ticket"]["conditions"].append({"condition": cond, "reason": reason, "urgent": urgent,
                                                              "escalation_id": e.id})
                self.db.execute("UPDATE sessions SET state=? WHERE session_id=?",
                                (dumps(state), row["session_id"]))
                report["negative_timeouts"] += 1
        report["sla_events"] = self.tickets.check_sla()
        report["uploads_purged"] = self.files.purge_expired()
        report["kb"] = self.kb.tick()
        return report

    def start_background(self) -> threading.Event:
        stop = threading.Event()

        def loop():
            while not stop.is_set():
                try:
                    self.periodic()
                except Exception:
                    log.exception("periodic run failed")
                stop.wait(float(self.cfg.get("knowledge_base.health_check.interval_seconds", 30)))

        threading.Thread(target=loop, name="support-scheduler", daemon=True).start()
        return stop

    def monitoring(self, window_minutes: int = 60) -> dict:
        return self.metrics.summary(window_minutes, self.cfg.get("monitoring", {}))


def mask(text: str) -> str:
    return mask_text(text)
