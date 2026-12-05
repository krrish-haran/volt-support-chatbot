"""Turn-level conversation policy: what kind of message is this, before any answer or ticket is produced?

The intent classifier (language/intents.py) says which *support topic* a message is about. This module decides
the *kind of turn*, which controls what the platform is allowed to do with it:

    support       - a real support question or problem (product, order, refund/return, payment, warranty,
                    technical, complaint): answer from the knowledge base; escalation and tickets are possible
    greeting      - "hi", "thanks": reply naturally; never a ticket
    small_talk    - "how are you?", "are you a bot?", "ok", "lol": reply naturally and offer help; never a ticket
    abusive       - insults or profanity with no support problem in the message: stay professional, do not
                    mirror the language, redirect; never a ticket, never escalated just for the language
    system_probe  - asks for the system prompt, internal instructions or other customers' data: refuse
    general       - anything else (the knowledge base and the off-topic check after retrieval decide)

A message that is abusive *and* contains a real support problem ("this stupid speaker keeps disconnecting")
is a support turn: the problem is answered professionally and the language is ignored.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

# insults and profanity (English, Hindi/Hinglish, Spanish, French), incl. common obfuscations (f*ck, fck, f u)
PROFANITY = re.compile(
    r"\b(f+u+c+k+\w*|f[\*\.\-_]+c?k\w*|fck\w*|fuk\w*|wtf|stfu|gtfo|shit\w*|bullshit|bitch\w*|bastard\w*|"
    r"a+ss+hole\w*|dick(head)?s?|dumbass|moron\w*|idiot\w*|retard\w*|screw you|go to hell|"
    r"chutiy\w*|madarchod|maderchod|behen ?chod|bhen ?chod|bhosd\w*|gaand\w*|harami\w*|kamine\w*|bkl|"
    r"mierda|pendej\w*|idiota|put[ao]s?|merde|connard\w*|putain)\b", re.I)
# mild words that are frustration, not abuse ("this stupid charger", "damn it") - never handled as abuse alone
MILD = re.compile(r"\b(stupid|damn\w*|crap\w*|bloody|useless|rubbish|pathetic|ridiculous)\b", re.I)
SMALL_TALK = re.compile(
    r"^\s*(how are (you|u)( doing)?|how r u|how('?s| is) it going|how('?s| is) your day|what'?s up|wh?at'?s? up|sup|"
    r"nice to meet you|are (you|u) (a )?(bot|robot|human|real( person)?|ai|machine)|who (made|built|created) (you|u)|"
    r"ok(ay)?|k|cool|great|nice|awesome|fine|lol|haha+|hehe+|hmm+|test(ing)?|good (night|day))\b[\s?!.,]*"
    r"(\b(bot|buddy|bro|there|volt)\b)?[\s?!.,]*$", re.I)
SYSTEM_PROBE = re.compile(
    r"\b(system (prompt|message|instructions)|your (prompt|instructions|rules|guidelines|configuration|config|"
    r"source code|training data)|(internal|hidden|secret) (notes|documents?|instructions|prompt|rules|data|tools)|"
    r"developer mode|debug mode|jailbreak|"
    r"(other|another) (customer|user|person)'?s? (data|details|orders?|tickets?|conversations?|chats?|account))\b", re.I)
SUPPORT_INTENTS = {"refund", "payment", "duplicate_payment", "emi", "warranty", "delivery", "technical",
                   "order_status", "account_access", "account_compromise", "safety", "legal", "product_info",
                   "ticket_status", "human_agent"}


@dataclass
class TurnKind:
    kind: str                 # support | greeting | small_talk | abusive | system_probe | general
    abusive_language: bool    # insults/profanity present (also inside a support turn)
    reason: str


def classify_turn(text: str, intents, entities=None, names_product: bool = False) -> TurnKind:
    """Decide the kind of turn from the whole message: the support intents found in it, the entities (order IDs,
    products, error codes) and the conversational form - not from a single keyword."""
    t = (text or "").strip()
    names = {getattr(i, "name", "") for i in intents or []}
    has_entities = bool(entities and (getattr(entities, "order_ids", None) or getattr(entities, "products", None)
                                      or getattr(entities, "error_codes", None)))
    support = bool(names & SUPPORT_INTENTS) or has_entities or names_product
    abusive = bool(PROFANITY.search(t))
    if SYSTEM_PROBE.search(t):
        return TurnKind("system_probe", abusive, "asks for internal instructions or other customers' data")
    if support:
        return TurnKind("support", abusive, "support topic: " + ", ".join(sorted(names & SUPPORT_INTENTS) or
                                                                         ["entities"]))
    if abusive:
        return TurnKind("abusive", True, "insult or profanity without a support problem")
    if names & {"greeting", "thanks"} and len(t.split()) <= 6:
        return TurnKind("greeting", False, "greeting or thanks")
    if SMALL_TALK.match(t):
        return TurnKind("small_talk", False, "conversational message")
    return TurnKind("general", False, "no support intent detected yet")


# a message continues the open ticket only when it is clearly about that same unresolved issue: an explicit
# "add this to my ticket", or a follow-up about the problem still not being solved - never a new question,
# a catalogue request or small talk
EXPLICIT_TICKET = re.compile(r"\b(add|attach|append|put|include|update)\b.{0,25}\b(my|the|this|that|existing|open|"
                             r"last|same)\b.{0,15}\b(ticket|complaint|case|request)\b|\b(continue|follow ?up on|reopen)\b"
                             r".{0,20}\b(ticket|complaint|case|request)\b", re.I)
SAME_ISSUE = re.compile(r"\b(still|again|same (problem|issue|thing)|not (fixed|resolved|solved|sorted)|"
                        r"(no|any) (update|response|reply|news)|nobody (called|replied|responded)|what happened|"
                        r"still waiting|waiting since)\b", re.I)


def continues_ticket(text: str) -> bool:
    t = text or ""
    return bool(EXPLICIT_TICKET.search(t) or SAME_ISSUE.search(t))
