"""Normalisation to an English *pivot* query for intent detection and retrieval.

Steps: protect entities (order IDs, codes, names, amounts, emails) with
placeholders -> map Hindi/Hinglish/Spanish/French support vocabulary to English
-> correct spelling of domain terms -> restore protected spans verbatim.
The customer's original text is always kept; the pivot is only used internally.
"""
from __future__ import annotations

import difflib
import re

from ..entities import extract_entities

GLOSSARY: list[tuple[str, str]] = [
    # multi-word terms first, before their parts are mapped ("contra reembolso" is cash on delivery, not a refund)
    # the store's own product names however they are typed: "voltcare", "volt-care plus", "VoltCare+" -> Volt Care+
    (r"\bvolt[\s-]*care(?:\s*(?:\+|plus\b))?", "Volt Care+"),
    # price questions however they are asked; the currency the customer wants is read from the original text
    (r"\bhow much (?:is|are|does|do|for|would)\b", "price how much"), (r"\b(?:in|into) (?:inr|rupees?|rs\.?|indian rupees)\b", " "),
    (r"\b(?:in|into) (?:usd|dollars?)\b", " "),
    (r"कैश ऑन डिलीवरी", "cash on delivery"), (r"\bcontra reembolso|pago contra entrega\b", "cash on delivery"),
    (r"\bpaiement à la livraison|paiement à la réception\b", "cash on delivery"),
    # English synonyms customers use for the store's own terms
    (r"\bmoney back|get my money|refund my money\b", "money back refund"), (r"\bsend (it |this |them )?back\b", "return"),
    (r"उपलब्ध", "available"), (r"\bdisponibles?\b", "available"), (r"\bmilta hai kya|milega kya|available hai kya\b", "is available"),
    # Hindi (Devanagari)
    (r"पैसे वापस|पैसा वापस|रिफंड|धनवापसी", "refund"), (r"भुगतान|पेमेंट", "payment"), (r"दो बार", "twice"),
    (r"वापस करना|वापस करनी|लौटाना|लौटा|रिटर्न", "return"), (r"वारंटी|गारंटी", "warranty"), (r"ऑर्डर", "order"),
    (r"खाता|अकाउंट", "account"), (r"हैक", "hacked"), (r"लॉगिन", "login"), (r"पासवर्ड", "password"),
    (r"डिलीवरी", "delivery"), (r"शिपिंग", "shipping"), (r"ट्रैक", "track"), (r"इनवॉइस|बिल", "invoice"),
    (r"काम नहीं कर रहा|काम नहीं कर रही|चल नहीं रहा", "not working"), (r"नहीं मिला|नहीं मिली", "not received"),
    (r"समय सीमा|समय-सीमा", "window"), (r"कब", "when"), (r"कैसे", "how"), (r"क्या", "what"), (r"ईएमआई|किस्त", "emi installment"),
    (r"समस्या|दिक्कत|परेशानी", "problem"), (r"छूट|डिस्काउंट", "discount"), (r"कीमत|दाम", "price"),
    (r"एजेंट|इंसान से बात", "human agent"), (r"धन्यवाद|शुक्रिया", "thanks"), (r"नमस्ते", "hello"),
    (r"बैटरी", "battery"), (r"चार्ज", "charge"), (r"चार्जिंग", "charging"), (r"ब्लूटूथ", "bluetooth"), (r"पेयर", "pair"),
    (r"स्पीकर", "speaker"), (r"ईयरबड|ईयरफ़ोन|ईयरफोन", "earbuds"), (r"हेडफ़ोन|हेडफोन", "headphones"),
    (r"घड़ी|स्मार्टवॉच", "watch"), (r"मॉनिटर", "monitor"), (r"लैपटॉप", "laptop"), (r"रिपेयर|मरम्मत", "repair"),
    (r"खराब|ख़राब", "defective"), (r"टूटा हुआ|टूटा", "damaged"), (r"बदलना|बदल दो|रिप्लेसमेंट", "replacement"),
    # Hinglish
    (r"\bpaisa wapas|paise wapas|paisa wapis|paise wapis|refund chahiye\b", "refund"), (r"\bbhugtan\b", "payment"),
    (r"\bdo baar|2 baar\b", "twice"), (r"\bkat gaya|kat gaye|kaat liya|cut gaya\b", "charged"),
    (r"\bwapas karna|wapas karni|lautana|return karna|return karni\b", "return"), (r"\bkhata\b", "account"),
    (r"\bnahi mila|nahin mila|nhi mila\b", "not received"),
    (r"\bkaam nahi kar raha|kaam nahi kar rahi|chal nahi raha|chal nahi rahi\b", "not working"), (r"\bkab\b", "when"),
    (r"\bkaise\b", "how"), (r"\bkya\b", "what"), (r"\bkist\b", "installment"), (r"\bdikkat|samasya|pareshani\b", "problem"),
    (r"\bmera|meri|mere\b", "my"), (r"\bmujhe\b", "i"), (r"\bchahiye\b", "need"), (r"\bdhanyavaad|dhanyawad|shukriya\b", "thanks"),
    (r"\bkisi insaan se baat|agent se baat\b", "human agent"), (r"\bkharab|kharaab\b", "defective"), (r"\btoota|tuta|tooti|tuti\b", "damaged"),
    (r"\bbadalna|badal do|badalwana\b", "replacement"), (r"\bghadi\b", "watch"), (r"\bgaram\b", "hot"),
    # Spanish
    (r"\breembolso|devolución del dinero\b", "refund"), (r"\bpago|pagos\b", "payment"), (r"\bdos veces|doble cobro\b", "twice"),
    (r"\bcobrad[oa]s?|cobraron\b", "charged"), (r"\bdevolver|devolución|devoluciones\b", "return"), (r"\bgarantía\b", "warranty"),
    (r"\bpedido\b", "order"), (r"\bcuenta\b", "account"), (r"\bcontraseña\b", "password"), (r"\bno funciona\b", "not working"),
    (r"\bno he recibido|no recibí\b", "not received"), (r"\bcuándo|cuando\b", "when"), (r"\bcómo\b", "how"),
    (r"\bqué|que es\b", "what"), (r"\bplazos|cuotas|meses sin intereses\b", "emi installment"), (r"\benvío|envíos\b", "shipping"),
    (r"\bentrega\b", "delivery"), (r"\bdescuento\b", "discount"), (r"\bprecio\b", "price"), (r"\bhablar con (una persona|un agente)\b", "human agent"),
    (r"\bgracias\b", "thanks"), (r"\bhola\b", "hello"), (r"\bpolítica\b", "policy"), (r"\bfactura\b", "invoice"),
    (r"\bplazo\b", "window"), (r"\bcuál es|cuáles son\b", "what is"), (r"\bbatería\b", "battery"), (r"\bcargar|carga\b", "charge"),
    (r"\bemparejar|emparejamiento\b", "pair"), (r"\baltavoz|altavoces\b", "speaker"), (r"\bauriculares\b", "headphones earbuds"),
    (r"\breloj\b", "watch"), (r"\breparación|reparar\b", "repair"), (r"\bdefectuoso|defectuosa\b", "defective"), (r"\bdañado|dañada\b", "damaged"),
    # French
    (r"\bremboursement|rembourser\b", "refund"), (r"\bpaiement\b", "payment"), (r"\bdeux fois\b", "twice"),
    (r"\bdébité|prélevé|facturé\b", "charged"), (r"\bretourner|retour|retours\b", "return"), (r"\bgarantie\b", "warranty"),
    (r"\bcommande\b", "order"), (r"\bcompte\b", "account"), (r"\bmot de passe\b", "password"),
    (r"\bne fonctionne pas|ne marche pas\b", "not working"), (r"\bpas reçu\b", "not received"), (r"\bquand\b", "when"),
    (r"\bcomment\b", "how"), (r"\bmensualités|paiement en plusieurs fois\b", "emi installment"), (r"\blivraison\b", "delivery"),
    (r"\bexpédition\b", "shipping"), (r"\bréduction|remise\b", "discount"), (r"\bprix\b", "price"),
    (r"\bparler à (un humain|un agent|quelqu'un)\b", "human agent"), (r"\bfacture\b", "invoice"),
    (r"\bmerci\b", "thanks"), (r"\bbonjour\b", "hello"), (r"\bpolitique\b", "policy"),
    (r"\bdélai\b", "window"), (r"\bquel est|quelle est\b", "what is"), (r"\bbatterie\b", "battery"), (r"\bcharger|charge\b", "charge"),
    (r"\bappairer|appairage\b", "pair"), (r"\benceinte|enceintes\b", "speaker"), (r"\bécouteurs|casque\b", "headphones earbuds"),
    (r"\bmontre\b", "watch"), (r"\bréparation|réparer\b", "repair"), (r"\bdéfectueux|défectueuse\b", "defective"), (r"\bendommagé|endommagée\b", "damaged"),
    (r"\bnote moyenne\b", "average rating"), (r"\bnote\b", "rating"), (r"\bavis\b", "reviews"), (r"\bétoiles?\b", "stars"),
    (r"\bplaintes?\b", "complaints"), (r"\bclients?\b", "customers"),
    (r"\bvaloración media|calificación media|puntuación media\b", "average rating"), (r"\bvaloraciones|reseñas|opiniones\b", "reviews"),
    (r"\bestrellas?\b", "stars"), (r"\bquejas?\b", "complaints"),
    (r"औसत रेटिंग", "average rating"), (r"रेटिंग", "rating"), (r"रिव्यू|समीक्षा", "reviews"), (r"शिकायत(?:ें)?", "complaints"),
    (r"\breviews? kya\b", "reviews what"),
    (r"\btélécharger|téléchargement\b", "download"), (r"\bgrisé|grisée\b", "greyed out"), (r"\bbouton\b", "button"),
    (r"\bdescargar|descarga\b", "download"), (r"\bbotón\b", "button"), (r"\bgris|desactivado\b", "greyed out"),
    (r"डाउनलोड", "download"), (r"\bdownload nahi ho raha\b", "download not working"),
    # shopper questions (multilingual): enough vocabulary that FAQ questions asked in Hindi,
    # Hinglish, Spanish or French reach the same FAQ rows as the English question
    (r"असली|ओरिजिनल|जेनुइन", "genuine"), (r"कभी नहीं|कभी भी नहीं", "never"),
    (r"यह प्रोडक्ट|ये प्रोडक्ट|इस प्रोडक्ट", "this product"), (r"प्रोडक्ट|सामान", "product"),
    (r"कितना समय|कितने दिन|कितना टाइम", "how long"), (r"मुफ़्त|मुफ्त|फ्री", "free"),
    (r"के बारे में", "about"), (r"नीति|पॉलिसी", "policy"), (r"विस्तार से", "in detail"),
    (r"कैंसल|रद्द", "cancel"), (r"पता", "address"), (r"सीरियल नंबर", "serial number"),
    (r"किस्तों|किश्त", "emi installment"), (r"समझाइए|समझाओ|बताइए|बताओ", ""), (r"मदद", "help"),
    (r"\basli|original|genuine hai\b", "genuine"), (r"\bkabhi nahi|kabhi bhi nahi|kabhi nhi\b", "never"),
    (r"\bye product|yeh product|is product\b", "this product"), (r"\bsamaan|saman\b", "product"),
    (r"\bkitna samay|kitne din|kitna time|kitne mahine|kitna waqt\b", "how long"),
    (r"\bkitne ka hai|kitna price|kitni price|kitne paise\b", "price"), (r"\bmuft|free mein\b", "free"),
    (r"\bbaare mein|bare me|bare mein|baare me\b", "about"), (r"\bkya hai|kya hain\b", "what is"),
    (r"\bke liye\b", "for"), (r"\bmilega|milegi|milta|milti\b", "get"), (r"\bpata|address\b", "address"),
    (r"\bkab tak\b", "how long when"), (r"\bcancel karna|cancel karni|radd\b", "cancel"),
    (r"\bkisht|kishton|kiston\b", "emi installment"), (r"\bsamjhao|samjhaiye|samjha do|batao|bataiye|bata do\b", ""),
    (r"\bnahi|nahin|nhi\b", "not"), (r"\baur\b", "and"),
    (r"\boriginales|auténticos|genuinos\b", "genuine"), (r"\beste producto\b", "this product"), (r"\bproducto|productos\b", "product"),
    (r"\bcuánto tiempo|cuántos días|cuánto tarda|cuanto tarda|cuánto demora|cuanto demora\b", "how long"),
    (r"\ben llegar|llegar|llega\b", "to arrive"),
    (r"\bhacen envíos|hacen envios|envían|envian|realizan envíos\b", "do you deliver"), (r"\benvíos|envios|envío|envio\b", "shipping"),
    (r"\bfuera de la india|fuera de india|al extranjero\b", "outside india"),
    (r"\blivrez-vous|livrez vous\b", "do you deliver"), (r"\bhors de l'inde|à l'étranger|a l'etranger\b", "outside india"), (r"\bmi cuenta\b", "my account"),
    (r"\bcombien de temps faut-il|met combien de temps\b", "how long"), (r"\bgratis|gratuito\b", "free"), (r"\bcancelar\b", "cancel"),
    (r"\bdirección\b", "address"), (r"\bnúmero de serie\b", "serial number"),
    (r"\bauthentiques|d'origine\b", "genuine"), (r"\bce produit\b", "this product"), (r"\bproduit|produits\b", "product"),
    (r"\bcombien de temps|combien de jours\b", "how long"), (r"\bgratuit|gratuite\b", "free"), (r"\bannuler\b", "cancel"),
    (r"\badresse\b", "address"), (r"\bnuméro de série\b", "serial number"),
    (r"\bnecesito|necesita\b", "need"), (r"\bai-je besoin|faut-il\b", "do i need"),
    # Hinglish function words left over after mapping carry no meaning for retrieval
    (r"\bhai|hain|ka|ke|ko|tak|bhai|yaar|scene|matlab|wala|wali|toh|hota|hoti|raha|rahi\b", ""),
]
def _bounded(p: str) -> str:
    # "\\bfoo|bar\\b" -> "\\b(?:foo|bar)\\b" so every alternative is a whole word ("cours" must not hit "course")
    if p.startswith(r"\b") and p.endswith(r"\b"):
        return r"\b(?:" + p[2:-2] + r")\b"
    return p


_GLOSSARY = [(re.compile(_bounded(p), re.I), en) for p, en in GLOSSARY]
DOMAIN_VOCAB = ["refund", "payment", "warranty", "product", "order", "invoice", "delivery", "password", "account",
                "login", "error", "charged", "twice", "discount", "policy", "cancel", "access", "received", "duplicate",
                "installment", "download", "hacked", "lawyer", "emi", "return", "replacement", "shipping", "battery",
                "bluetooth", "charging", "speaker", "headphones", "earbuds", "monitor", "keyboard", "firmware",
                "laptop", "router", "subscription", "deadline", "window", "price", "waterproof", "compatible", "reviews", "rating", "customers", "complaints", "warranty", "protection", "television", "camera", "router", "tablet", "laptop", "available"]
# Real English words that sit close to a domain word and must never be "corrected" into it:
# "changed" is not "charged", "packed" is not "hacked", "player" is not "lawyer".
REAL_WORDS = frozenset("""
changed change changes changing charge charges charger charted charred chased
backed packed lacked jacked tracked cracked hatched hacker
border boarder older odder orderly
lower tower mower bower cower powder
layer player slayer
police polite polity
protect prospect protects
terror mirror
cancer camper canter
curse cursed coarse discourse source
headline
voice
speak speaks speaking spoke sneaker sneakers
shopping skipping chipping whipping shipped
route routes outer rooter
batter better bitter butter
retain rerun
produce produces

table tables
expel
recited deceived receiver
""".split())
PLACEHOLDER = "⟦{}⟧"


def protect(text: str, cfg=None) -> tuple[str, dict[str, str]]:
    spans = extract_entities(text, cfg).protected_spans()
    mapping: dict[str, str] = {}
    out = text
    for i, s in enumerate(spans):
        if s and s in out:
            ph = PLACEHOLDER.format(i)
            mapping[ph] = s
            out = out.replace(s, ph)
    return out, mapping


def restore(text: str, mapping: dict[str, str]) -> str:
    for ph, s in mapping.items():
        text = text.replace(ph, s)
    return text


def correct_spelling(text: str) -> tuple[str, list[tuple[str, str]]]:
    fixes = []

    def fix(m: re.Match) -> str:
        w = m.group(0)
        lw = w.lower()
        if len(lw) < 4 or lw in DOMAIN_VOCAB or lw in REAL_WORDS:
            return w
        best = difflib.get_close_matches(lw, DOMAIN_VOCAB, n=1, cutoff=0.8)
        if best and best[0] != lw:
            fixes.append((w, best[0]))
            return best[0]
        return w

    return re.sub(r"(?<!⟦)\b[a-zA-Z]{4,}\b", fix, text), fixes


def to_pivot(text: str, cfg=None) -> tuple[str, dict]:
    protected, mapping = protect(text, cfg)
    pivot = protected
    for rx, en in _GLOSSARY:
        pivot = rx.sub(f" {en} ", pivot)
    pivot, fixes = correct_spelling(pivot)
    pivot = re.sub(r"\s+", " ", pivot).strip()
    return restore(pivot, mapping), {"spelling_fixes": fixes, "protected": list(mapping.values())}


# Customers describe policy ideas in their own words; the documents use the policy's word. Expansion adds the
# policy word to the search (the customer's words stay), so "get my money back if I don't like it" finds the
# refund/return policy. Used by retrieval only - answers still quote the documents.
CONCEPTS = [
    (re.compile(r"\b(money back|my money|reimburse\w*|refund me)\b", re.I), "refund"),
    (re.compile(r"\b(don'?t|do not|didn'?t|did not) (like|want|need)\b|\bchanged? my mind\b|\bnot (satisfied|happy) with\b|"
                r"\bsend (it|this|them) back\b|\bgive (it|this|them) back\b", re.I), "return refund policy"),
    (re.compile(r"\b(guarantee|guaranty)\b", re.I), "warranty"),
    (re.compile(r"\b(mega ?pixels?|mp)\b", re.I), "MP resolution"),
    (re.compile(r"\b(battery life|battery last\w*|how long (does|will) (the )?battery)\b", re.I), "battery hours playtime"),
    (re.compile(r"\b(store|shop|showroom|outlet|branch) (in|at|near|address|location)\b|\bshowroom\b|\bvisit (your|a|the) "
                r"(store|shop|showroom)\b|\bmall\b|\bwalk[- ]in\b", re.I), "physical store"),
    (re.compile(r"\b(timings?|working hours|opening hours|office hours|open (on|at|till|until)|what time (do|are) you)\b", re.I),
     "customer support hours"),
    (re.compile(r"\bwhat (all )?can (you|u|the (bot|assistant|chatbot)) do\b|\bwhat do you do\b|\bhow can (you|u) help\b|"
                r"\bwhat (can|do) you help( me)? with\b|\b(your|the bot'?s?|chatbot'?s?) (capabilities|features|abilities)\b|"
                r"\b(capabilities|features)\b.{0,20}\b(bot|assistant|chatbot|you)\b|\bwho are you\b|\bwhat are you\b|"
                r"\bwhat all can you\b|\bhow (do|does) (you|this|the bot) work\b", re.I),
     "what can the Volt assistant help me with"),
    (re.compile(r"\b(voice (message|note|input)|microphone|\bmic\b|upload|attach|send (a |an )?(file|image|pdf|photo|screenshot))\b", re.I),
     "send a voice message or upload a file to the assistant"),
    (re.compile(r"\b(accurate|correct|reliable|trust|hallucinat\w*|make (stuff|things) up)\b.{0,30}\b(answers?|you|bot|assistant)\b|"
                r"\b(are|is) (you|your answers?|the (bot|assistant)) (accurate|correct|reliable)\b", re.I),
     "how does the assistant make sure its answers are correct"),
    (re.compile(r"\b(langs?|languages?|bhasha|idiomas?|langues?)\b|\b(speak|talk|reply|chat) in\b", re.I),
     "which languages can the Volt assistant speak"),
    (re.compile(r"\b(instal+ments?|pay monthly|monthly payments?|plusieurs fois|en cuotas|a plazos|mensualités|"
                r"kishton|kisht)\b", re.I), "EMI instalments"),
]


def expand_concepts(text: str) -> str:
    extra = [word for rx, word in CONCEPTS if rx.search(text or "")]
    return (text or "") + (" " + " ".join(extra) if extra else "")
