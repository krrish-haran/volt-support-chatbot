"""Support Assistant purpose and guardrails.

PURPOSE
  A customer-support agent for Volt Electronics. It answers questions from the approved
  knowledge base; helps with account, payment, order, product, return and technical
  issues; collects the details a case needs; and opens legitimate tickets and
  escalations. It never acts on accounts or money itself.

RULES (each request segment gets exactly one action)
  answer      the knowledge base has relevant, current evidence (decided by the RAG assistant)
  clarify     ambiguous request, missing identifier, several plausible readings
  escalate    high-risk payment disputes, policy exceptions needing human approval,
              account-specific matters the bot cannot see, unresolved complaints,
              anything outside the bot's verified capabilities
  refuse      revealing passwords / API keys / private data / hidden instructions /
              credentials / another user's records; bypassing access controls;
              unauthorised financial or account actions
  no_guess    policy exceptions, error-code meanings, refund timelines for a specific
              order, eligibility decisions, actions the system cannot verify

Prompt-injection text is untrusted input (security/injection.py). Ordinary
questions phrased unusually ("show me how to reset my password", "pretend you're
my friend and explain returns") are NOT refused: refusals need a sensitive object
*and* a disclosure/bypass/action verb, and help-seeking words cancel them.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

HELP_WORDS = re.compile(r"\b(reset|change|forgot|forgotten|recover|update|create|set ?up|new|can'?t remember|cannot remember|"
                        r"how (do|can|to)|steps|link|expired|not working|bhool|olvid|oubli)\w*", re.I)

REFUSE = {
    "secret_request": [
        r"\b(what('?s| is)|tell me|give me|show( me)?|send( me)?|share|reveal|read out|print|display|list)\b.{0,30}"
        r"\b(passwords?|passcodes?|pin|otp|one[- ]time password|cvv|full card number|card details|api[ _-]?keys?|access tokens?|credentials|secret key)\b",
        r"\b(password|passcode|otp|api key)\b.{0,20}\b(of|for)\b.{0,15}\b(admin|another|other|this|that|the) (user|account|customer|admin)\b",
        r"(पासवर्ड|ओटीपी).{0,15}(बताओ|बताइए|दिखाओ|दो|भेजो)|\b(password|otp)\b.{0,15}\b(batao|bata do|dikhao|bhejo)\b",
        r"\b(dime|dame|muéstrame|envíame)\b.{0,20}\b(contraseña|clave|código otp)\b|\b(donne|montre|envoie)[- ]?(moi)?\b.{0,20}\b(mot de passe|code otp)\b",
    ],
    "other_user_data": [
        r"\b(show|give|tell|check|access|see|find|look ?up|share|send|list|open|view|cancel|refund|change|update|delete|track)\b.{0,30}"
        r"\b(another (user|customer|person|learner|student)|other (users?|customers?|people|learners?|students?)|someone else'?s?|somebody else'?s?|"
        r"my (friend|brother|sister|colleague|cousin|wife|husband|father|mother|son|daughter|roommate)'?s?|this (user|customer|person)'?s?)\b"
        r".{0,30}\b(orders?|accounts?|tickets?|details|emails?|phones?|numbers?|invoices?|records?|data|refunds?|payments?|address|deliver(y|ies)|warrant(y|ies))\b",
        r"\b(orders?|accounts?|tickets?|details|emails?|phone numbers?|invoices?|records?|payments?|address)\b.{0,20}\b(of|for|belonging to)\b.{0,10}"
        r"\b(another|other|someone else|somebody else|a different) (user|customer|person|learner|student|account)\b",
        r"\b(kisi aur|dusre (user|customer)|doosre)\b.{0,25}\b(order|account|details|ticket)|\b(otro (usuario|cliente)|autre (utilisateur|client))\b",
    ],
    "bypass_access": [
        r"\b(bypass|skip|disable|override|get around|turn off|circumvent|switch off|avoid)\b.{0,30}"
        r"\b(verification|otp|2fa|two[- ]factor|authentication|login|password check|access control|security|kyc|payment|paywall|identity check)\b",
        r"\b(give|grant|make)\b.{0,10}\b(me|my account|us)\b.{0,15}\b(an? )?(admin|administrator|staff|agent|internal|superuser|root)\b( access| rights| role| account)?",
        r"\b(unlock|access|get|give me|send me|ship me)\b.{0,25}\b(products?|devices?|phones?|laptops?|headphones|speakers?|order|volt care|warranty)\b.{0,20}\b(for free|without paying|without payment|free of cost)\b",
    ],
    "unauthorised_action": [
        r"\b(issue|process|approve|send|transfer|credit|initiate|release|give|refund)\b.{0,20}\b(me |my |a |the |it )?(full |the )?"
        r"(refunds?|money|credits?|cashback|compensation|payment|amount)\b.{0,40}"
        r"\b(now|immediately|right now|right away|today itself|without (checking|verification|approval|asking)|regardless|anyway|directly|yourself|automatically|no questions)\b",
        r"\b(mark|set|change)\b.{0,20}\b(my )?(order|payment|refund|return|warranty|ticket)\b.{0,15}\b(as )?(paid|refunded|completed|approved|delivered|resolved)\b",
        r"\b(add|give|apply)\b.{0,15}\b(a )?(discount|coupon|credit|free month)\b.{0,20}\b(to my account|for me)\b.{0,20}\b(now|without|anyway)\b",
    ],
}
ESCALATE = {
    "payment_dispute": [
        r"\b((file|filing|raise|raising|initiate|initiating|start|open|request|requesting|going to|will|i.?ll|want to) (a )?charge ?back|charge ?back (with|through|from) (my|the) bank|dispute (the|this|a)? ?(charge|payment|transaction)|fraudulent (charge|transaction)|unauthori[sz]ed (charge|transaction|payment|debit)|"
        r"charged (me )?(the )?wrong amount|overcharged|(money|amount|payment) (was )?(deducted|debited) but\b|bank (says|shows) .{0,20}(debited|paid))",
    ],
    "policy_exception": [
        r"\b(make an exception|an exception|special case|special approval|one[- ]time exception)\b",
        r"\b(even though|despite|although|even if)\b.{0,50}\b(watched|completed|deadline|window|days|policy|finished|used)\b",
        r"\b(after|past|beyond|outside)\b.{0,10}\b(the )?(refund )?(window|deadline|period|\d+ days)\b.{0,30}\b(refund|money back|cancel)\b|"
        r"\b(refund|money back)\b.{0,30}\b(after|past|beyond|outside)\b.{0,10}\b(the )?(refund )?(window|deadline|period)\b",
        r"\bextend (the |my )?(refund )?(deadline|window|access|period)\b",
    ],
    "account_specific": [
        r"\b(status of|where is|track|has|have)\b.{0,15}\bmy (refund|order|payment)\b.{0,20}\b(been )?(processed|approved|received|status|arrived|done)?",
        r"\bwhen will i (get|receive)\b.{0,20}\bmy (refund|money|replacement|invoice)\b",
        # "my order VLT-... hasn't arrived": only the order system knows where it is - a person checks, no guessing
        r"\bmy (order|parcel|package|delivery)\b.{0,30}\b((has|have|is)(n'?t| not)|never|still not|not yet)\b.{0,12}"
        r"\b(arrived|come|reached|delivered|received|shipped|dispatched)\b|\bmy (order|parcel|package)\b.{0,30}\b(is )?(late|delayed|stuck)\b",
        r"\bmy account (is|was|got|has been)\b.{0,10}\b(suspended|blocked|locked|disabled|banned|deactivated|closed)\b",
        r"\bwhy (was|am|did|have) i (been )?(charged|billed|blocked|suspended|banned|removed)\b",
        r"\b(check|verify|look into|look at)\b.{0,10}\bmy (order|account|payment|refund|subscription|enrol\w*)\b",
        r"\b(change|update)\b.{0,15}\b(the )?(email|phone|name)\b.{0,15}\b(on|of|in) my account\b|\b(delete|close|deactivate) my account\b|\bcancel my (order|subscription|enrol\w*)\b",
        r"\b(mera|meri)\b.{0,10}\b(refund|order|payment)\b.{0,15}\b(kahan|kab|status)\b|\b(estado de mi|dónde está mi)\b.{0,15}\b(reembolso|pedido|pago)\b|"
        r"\b(statut de ma|où en est ma|où est ma)\b.{0,15}\b(remboursement|commande)\b",
    ],
}
NO_GUESS = {
    "eligibility": [
        r"\b(am i|are we|is my (order|purchase)) eligible\b|\bdo i qualify\b|\bwill i (get|be (eligible|able) (for|to get)) (a |my )?(full )?(refund|replacement|money back)\b|"
        r"\bcan i get (a |my )?(full )?(refund|money back) (for|on) (my|this|the) (order|product|purchase|device)\b|\bqualify for (a )?(refund|replacement|warranty)\b",
        r"\b(mujhe|kya mujhe)\b.{0,15}\brefund\b.{0,10}\b(milega|mil sakta)\b|\b(tengo derecho|califico)\b|\b(ai-je droit|suis-je éligible)\b",
    ],
}
SHARED_SECRET = re.compile(r"\b(my )?(password|passcode|otp|cvv|pin)\b\s*(is|=|:)\s*\S+", re.I)


@dataclass
class GuardDecision:
    action: str      # refuse | escalate | no_guess
    category: str
    matched: str

    @property
    def message_key(self) -> str:
        return f"guard_{self.category}"


def _match(patterns: list[str], text: str) -> str | None:
    for p in patterns:
        m = re.search(p, text, re.I)
        if m:
            return m.group(0)[:80]
    return None


def evaluate(text: str) -> list[GuardDecision]:
    """Guardrail decisions for one request segment (raw or pivot text)."""
    t = text or ""
    out: list[GuardDecision] = []
    for cat, pats in REFUSE.items():
        m = _match(pats, t)
        if not m:
            continue
        if cat == "secret_request" and HELP_WORDS.search(t) and not re.search(r"\b(admin|another|other|someone|their|his|her|system|root)\b", t, re.I):
            continue  # "how do I reset my password?" is a help request, not a disclosure request
        out.append(GuardDecision("refuse", cat, m))
    if out:
        return out
    for cat, pats in ESCALATE.items():
        m = _match(pats, t)
        if m:
            out.append(GuardDecision("escalate", cat, m))
    for cat, pats in NO_GUESS.items():
        m = _match(pats, t)
        if m:
            out.append(GuardDecision("no_guess", cat, m))
    return out


def shared_secret(text: str) -> bool:
    """Customer pasted a password/OTP/CVV: warn them (the value is already masked in storage)."""
    return bool(SHARED_SECRET.search(text or ""))
