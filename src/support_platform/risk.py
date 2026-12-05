"""High-risk issue detection and issue categorisation (multilingual, keyword/regex).

Risk is detected from *content*, independent of sentiment: a calm "someone else
logged into my account" is still account compromise.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

RISK_PATTERNS: dict[str, list[str]] = {
    "account_compromise": [
        r"\b(hack(ed|er)?|compromis(ed|e)|unauthori[sz]ed (login|access|charge|transaction)|someone (else )?(has )?(logged|log|signed|sign) ?in(to)?"
        r"|logins? (i|that i) did(n't| not) make|(email|password) (was |got )?changed without|stolen account|account (taken over|takeover)"
        r"|not me who logged|suspicious (login|activity))\b",
        # a calm report of a takeover: someone changed the sign-in details, or the customer didn't
        r"\b(someone|somebody|a stranger)\b.{0,60}\b(changed|reset|updated)\b.{0,15}\b(email|e-mail|password|phone( number)?|login)\b"
        r"|\bi (did(n't| not)|never) (change|reset)\b.{0,15}\b(my )?(email|e-mail|password|phone)\b",
        r"(हैक|किसी और ने लॉगिन|अकाउंट चोरी)",
        r"\b(account|khata)\b.{0,20}\b(hack|hacked)\b|\bkisi(ne| ne| aur ne)\b.{0,20}\b(login|log in)\b",
        r"\b(cuenta|compte)\b.{0,25}\b(hackead[ao]|pirat[ée]e?|comprometid[ao]|compromis)\b|\bacceso no autorizado\b|\bconnexion (suspecte|non autorisée)\b",
    ],
    "duplicate_payment": [
        r"\b(charged|debited|deducted|billed|paid)\b.{0,20}\b(twice|two times|2 times|double|thrice|multiple times)\b",
        r"\b(double|duplicate)\s+(charge|payment|debit|transaction|deduction)s?\b",
        r"(दो बार|डबल).{0,15}(पैसे|भुगतान|कट|पेमेंट)|(पैसे|भुगतान|पेमेंट).{0,15}(दो बार|डबल)",
        r"\b(do baar|2 baar|double)\b.{0,20}\b(paisa|paise|payment|kat|cut|debit)|\b(paisa|paise|payment)\b.{0,20}\b(do baar|2 baar)\b",
        r"\b(cobrad[oa]|cobraron)\b.{0,15}\b(dos veces|doble)\b|\bdoble cobro\b|\b(débité|prélevé|facturé)\b.{0,15}\b(deux fois)\b|\bdouble (paiement|prélèvement)\b",
    ],
    "payment_dispute": [
        r"\b((file|filing|raise|raising|initiate|initiating|start|open|request|requesting|going to|will|i.?ll|want to) (a )?charge ?back|charge ?back (with|through|from) (my|the) bank|dispute (the |this |a |my )?(charge|payment|transaction)|fraudulent (charge|transaction)|unauthori[sz]ed (charge|transaction|payment|debit)|"
        r"charged (me )?(the )?wrong amount|overcharged|(money|amount|payment) (was )?(deducted|debited) but\b)",
        r"(गलत|ज़्यादा|ज्यादा) (पैसे|राशि) (कट|काट)|\b(galat|zyada) (paise|amount) (kat|kaat)|\b(cargo no autorizado|cobro indebido|contracargo)\b|\b(prélèvement non autorisé|contestation)\b",
    ],
    "legal_threat": [
        r"\b(lawyer|attorney|legal (action|notice)|sue|lawsuit|consumer (court|forum)|court case|file a case|police complaint|fir)\b",
        r"(वकील|कानूनी|अदालत|कोर्ट|उपभोक्ता फोरम|केस करूंगा)",
        r"\b(vakeel|wakeel|court|case kar(unga|ungi|enge)|legal notice bhej)\b",
        r"\b(abogado|demanda|acción legal|tribunal|denuncia)\b|\b(avocat|poursuite|action en justice|tribunal|plainte)\b",
    ],
    # electronics-specific: a device that is a fire, burn or shock risk is escalated at once, however calmly
    # it is reported ("the battery looks a bit swollen")
    "safety_hazard": [
        r"\b(smok(e|ing|ed)|caught fire|on fire|fire(?! ?(tv|stick|hd|tablet|os|cube|7|8|10))|flames?|sparks?|sparking|explod(e|ed|ing)|burn(t|ed|ing)? (smell|my|me)|burning smell"
        r"|melt(ed|ing)|electric(al)? shock|got (a )?shock|shocked me)\b"
        r"|\b(swollen|swelling|bulging|puffed( up)?|expanded) (battery|batteries)\b|\b(battery|batteries)\b.{0,45}\b(swollen|swelling|bulging|puffed|expanded|leaking)\b"
        r"|\b(overheat(s|ing|ed)?|too hot to touch|very hot while charging|extremely hot)\b",
        r"(धुआँ|धुआं|आग|फूली हुई बैटरी|बैटरी फूल|करंट लगा|जल गया|बहुत गर्म)",
        r"\b(dhuan|dhuaan|aag lag|battery phool|phooli hui battery|current laga|bahut garam)\b",
        r"\b(humo|incendio|fuego|batería hinchada|descarga eléctrica|se quemó|sobrecalienta)\b|\b(fumée|incendie|feu|batterie gonflée|décharge électrique|brûlé|surchauffe)\b",
    ],
}
CATEGORY_PATTERNS: dict[str, str] = {
    "security": r"hack|compromis|unauthori|logged in|suspicious|हैक|hackead|piraté|acceso no autorizado",
    "safety": r"smok|fire|spark|explod|swollen|swelling|bulging|overheat|electric shock|burn|धुआ|आग|humo|incendio|fumée|incendie|gonflée|hinchada",
    "legal": r"lawyer|attorney|legal|court|sue\b|vakeel|वकील|abogado|avocat|demanda|justice",
    "billing": r"refund|charged|payment|paid|invoice|debit|emi|price|money|paisa|paise|bhugtan|भुगतान|पैसे|रिफंड|reembolso|cobr|pago|factura|rembours|paiement|facture",
    "orders": r"deliver|shipping|courier|track|dispatch|not received|wrong (item|product)|damaged in transit|address|login|log in|password|account|लॉगिन|डिलीवरी|pedido|envío|entrega|livraison|commande|acceso|accès|connexion",
    "technical": r"error|not working|bug|crash|firmware|pair|bluetooth|charg|battery|no sound|disconnect|screen|won'?t (turn on|connect)|ve-\d|err_|stuck|blank|काम नहीं|no funciona|ne fonctionne|erreur",
    "warranty": r"warrant|repair|replacement|service cent|volt care|वारंटी|garantía|garantie",
}


@dataclass
class Risk:
    type: str
    evidence: str


# A general question about a payment policy ("what is the refund policy for a duplicate payment?") is
# answered, not escalated: there is no event to act on until the customer says it happened to them.
_POLICY_WORD = re.compile(r"\b(policy|policies|rules?|process|procedure|política|reglas?|politique|règles?|niti)\b|नीति", re.I)
_FIRST_PERSON = re.compile(r"\b(i|i'm|i've|i'd|me|my|mine|we|our|us|yo|me|mi|mis|je|j'ai|moi|mon|ma|mes|mera|meri|mere|mujhe|maine)\b"
                           r"|मेरा|मेरी|मेरे|मुझे|मैंने", re.I)
_POLICY_ONLY = {"duplicate_payment", "payment_dispute"}


def is_policy_question(text: str) -> bool:
    text = text or ""
    return bool(_POLICY_WORD.search(text)) and not _FIRST_PERSON.search(text)


def detect_risks(text: str) -> list[Risk]:
    out = []
    general = is_policy_question(text)
    for rtype, pats in RISK_PATTERNS.items():
        if general and rtype in _POLICY_ONLY:
            continue
        for p in pats:
            m = re.search(p, text or "", re.I)
            if m:
                out.append(Risk(rtype, m.group(0)[:80]))
                break
    return out


def categorize(text: str, risks: list[Risk] | None = None) -> str:
    risks = risks if risks is not None else detect_risks(text)
    types = {r.type for r in risks}
    if "account_compromise" in types:
        return "security"
    if "safety_hazard" in types:
        return "safety"
    if "legal_threat" in types:
        return "legal"
    if "duplicate_payment" in types or "payment_dispute" in types:
        return "billing"
    low = (text or "").lower()
    for cat, pat in CATEGORY_PATTERNS.items():
        if re.search(pat, low):
            return {"warranty": "technical"}.get(cat, cat)
    return "general"


CATEGORY_SKILL = {"security": "security", "safety": "safety", "legal": "legal", "billing": "billing", "orders": "orders",
                  "technical": "technical", "general": "general"}
