"""Language identification for short, noisy, mixed and transliterated messages.

Supported: en, hi (Devanagari *and* romanised "Hinglish"), es, fr - extendable via
config ``languages.supported`` plus a lexicon entry here. Protected entities
(order IDs, codes, emails) are removed first so they don't skew detection.
Output includes per-language shares so mixed-language messages are recognised.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

LEXICON: dict[str, set[str]] = {
    "en": set("""the a an is are was were i my me you your we our it this that what when where why how can could would
        should please help need want order refund payment product warranty not no yes and or but with for from have has
        did do does got get still again hello hi thanks thank problem issue account login video error charged twice money
        received delivery shipping price when will know tell about any there here just also very really today yesterday
        reset link expired expire password email device firmware update download upload page button working work works
        broken fix fixed show shows showing open opened issue issues support team agent human person speak talk call
        my mine me she he they them their if then than because since until after before which who whom whose been being
        am pm week weeks day days month months year years invoice bill receipt discount coupon offer offers available
        speaker speakers headphones earbuds earphones watch smartwatch monitor laptop keyboard mouse router charger battery ssd drive
        cancel cancelled return returned replacement repair access screen app website site loading load slow fast bluetooth pair
        free paid pay paying cost costs how much many long take takes self paced duration hour hours minute minutes""".split()),
    "hi": set("""hai hain tha thi the ho hoga kya kyu kyun kyon kab kaise kaha kahan mera meri mere mujhe mujhko hum humara
        aap aapka aapki tum tera nahi nahin na haan ji kripya krpya karo karna kariye kar raha rahi rahe gaya gayi gaye
        mila mili diya diye liya chahiye chahie abhi tak paisa paise wapas wapis bhai yaar accha achha theek thik bahut
        bohot jaldi turant aur bhi lekin par se ko ka ki ke mein me hua hui hue batao bataiye dikkat samasya baar dobara
        kat kata kaat bolna padega kuch sab koi phir fir""".split()),
    "es": set("""el la los las un una es son está estoy estan mi mis tu su sus que qué por para con sin no sí pero y o
        hola gracias quiero necesito pedido reembolso pago producto reloj cuándo cuando dónde donde cómo como mi
        cuenta problema todavía aún otra vez hoy ayer ayuda favor me han cobrado dos veces funciona producto también
        ofrecen ofrece pagos plazos cuotas tienen tiene hay puedo puede quisiera descargar contraseña correo precio
        garantía envío entrega devolución factura recibo descuento cancelar acceso altavoz auriculares usted ustedes nuestro
        este esta eso cuál cual cuánto cuanto bueno malo gracias señor señora muy más menos desde hasta""".split()),
    "fr": set("""le la les un une est sont je j mon ma mes ton ta vous votre nous notre que qui pour avec sans ne pas
        oui non mais et ou bonjour merci veux besoin commande remboursement paiement produit garantie quand où comment
        compte problème toujours encore aujourd hier aide s il plaît vous ai été débité deux fois fonctionne appareil aussi
        télécharger bouton grisé mot passe courriel prix livraison retour écouteurs enceinte facture reçu remise annuler accès
        proposez proposer peux pouvez puis avez avoir est-ce quel quelle combien bien mal très plus moins depuis jusqu""".split()),
}
DEVANAGARI = re.compile(r"[ऀ-ॿ]")
ENTITY_STRIP = re.compile(r"\b[A-Z]{2,5}-?\d[\w-]*\b|\S+@\S+|\d+")
WORD = re.compile(r"[^\W\d_]+", re.U)


@dataclass
class LanguageResult:
    language: str
    confidence: float
    shares: dict[str, float] = field(default_factory=dict)
    is_mixed: bool = False
    script: str = "latin"
    transliterated: bool = False


def _fuzzy_in(word: str, vocab: set[str]) -> bool:
    if word in vocab:
        return True
    if len(word) >= 5:  # tolerate one typo on longer words (e.g. "refnd", "paisaa")
        for v in vocab:
            if abs(len(v) - len(word)) <= 1 and len(v) >= 4 and _edit1(word, v):
                return True
    return False


def _edit1(a: str, b: str) -> bool:
    if a == b:
        return True
    if abs(len(a) - len(b)) > 1:
        return False
    i = j = diff = 0
    while i < len(a) and j < len(b):
        if a[i] != b[j]:
            diff += 1
            if diff > 1:
                return False
            if len(a) > len(b):
                i += 1
            elif len(b) > len(a):
                j += 1
            else:
                i += 1
                j += 1
        else:
            i += 1
            j += 1
    return diff + (len(a) - i) + (len(b) - j) <= 1


def detect_language(text: str, supported: list[str] | None = None) -> LanguageResult:
    supported = supported or list(LEXICON)
    t = ENTITY_STRIP.sub(" ", text or "")
    deva = len(DEVANAGARI.findall(t))
    words = [w.lower() for w in WORD.findall(t)]
    latin_words = [w for w in words if not DEVANAGARI.search(w)]
    counts = {lang: 0.0 for lang in supported if lang in LEXICON}
    for w in latin_words:
        matched = [lang for lang in counts if _fuzzy_in(w, LEXICON[lang])]
        for lang in matched:
            counts[lang] += 1.0 / len(matched)  # shared words ("me", "no") split their vote
    # orthographic cues: ¿ ¡ ñ are Spanish-only; ç œ ê è à ù are French-leaning
    if "es" in counts:
        counts["es"] += 1.5 * len(re.findall(r"[¿¡ñ]", t))
    if "fr" in counts:
        counts["fr"] += 0.8 * len(re.findall(r"[çœêèàùâî]", t))
    if deva and "hi" in counts:
        deva_words = sum(1 for w in words if DEVANAGARI.search(w))
        counts["hi"] += deva_words * 1.2
    total = sum(counts.values())
    if total == 0:
        return LanguageResult("unknown", 0.0, {}, False, "devanagari" if deva else "latin")
    shares = {k: round(v / total, 3) for k, v in counts.items() if v}
    ranked = sorted(shares.items(), key=lambda x: -x[1])
    lang, share = ranked[0]
    coverage = total / max(1, len(words))  # share of words we recognised at all
    size_factor = min(1.0, len(words) / 4)  # 1-3 word messages are inherently uncertain
    confidence = round(share * (0.5 + 0.5 * min(1.0, coverage * 1.5)) * (0.6 + 0.4 * size_factor), 3)
    mixed = len(ranked) > 1 and ranked[1][1] >= 0.25
    script = "mixed" if deva and latin_words else ("devanagari" if deva else "latin")
    translit = lang == "hi" and not deva
    return LanguageResult(lang, confidence, shares, mixed, script, translit)
