"""Localised system messages in English, Hindi, Hinglish (hi-Latn), Spanish and French.
Knowledge-base answers themselves are rendered from approved translations of the
cited document version (responses.py), or translated by the LLM when one is
configured; this module only holds the assistant's own wording."""
from __future__ import annotations

T: dict[str, dict[str, str]] = {
    "en": {
        "noted": "Thanks, I've noted your details. How can I help you today?",
        "clarify_language": "Sorry, I couldn't tell which language you're using. Could you rephrase? I can help in English, Hindi, Spanish or French.",
        "clarify_intent": "I want to be sure I understand. Are you asking about a return or refund, payment, delivery, warranty, a product, a technical problem or your account?",
        "injection": "I'm Volt Bot, your electronics support assistant. I can help with electronics-related products, orders, troubleshooting and customer support, but I cannot change or disable my operating instructions.",
        "no_evidence": "I couldn't find this in our knowledge base, so I won't guess. Could you add details (product name, order ID, date), or shall I connect you with an agent?",
        "clarify_product": "This depends on the product. Which one do you mean: {options}?",
        "answer_lead": "",
        "escalated_priority": "I've escalated this to our team as a priority ({reason_short}). Ticket {ticket}.",
        "escalated_standard": "I've passed this to a support agent ({reason_short}). Ticket {ticket}.",
        "escalated_on_call": "It's outside business hours, so I've sent this to our on-call team right away. Ticket {ticket}.",
        "escalated_next_day": "It's outside business hours. Your request is scheduled for our team on {when}. Ticket {ticket}.",
        "escalation_pending": "I'm escalating this to our team. To create your ticket I still need: {fields}.",
        "need_info": "To raise a support ticket I need: {fields}.",
        "ticket_created": "I've created ticket {ticket} (priority {priority}). {routing}",
        "ticket_duplicate": "You already have an open ticket {ticket} for this issue, so I've added your message to it.",
        "ticket_failed": "Sorry, I couldn't create your support ticket just now because of a system problem, so nothing has been submitted yet. Please try again in a few minutes.",
        "session_restored": "Welcome back! Last time: {summary}",
        "correction": "Thanks, I've updated {field} to {value}.",
        "upload_ack": "{message}",
        "tone_apologetic": "I'm sorry for the trouble, and I understand this is frustrating.",
        "tone_empathetic": "I'm sorry to hear that.",
        "tone_prompt": "I'll keep this quick.",
        "tone_calm_reassuring": "Thank you for telling us. We'll treat this as a priority.",
        "tone_friendly": "Glad to help!",
        "greeting": "Hello! How can I help you with your Volt order or device today?",
        "thanks": "You're welcome! Is there anything else I can help with?",
        "fields": "customer_name=your name|contact=an email or phone number|issue_description=a short description of the problem|order_id=your order ID",
    },
    "hi": {
        "noted": "धन्यवाद, मैंने आपकी जानकारी नोट कर ली है। मैं आपकी कैसे मदद कर सकता हूँ?",
        "clarify_language": "माफ़ कीजिए, मैं आपकी भाषा समझ नहीं पाया। क्या आप दोबारा लिख सकते हैं? मैं हिंदी, English, Español या Français में मदद कर सकता हूँ।",
        "clarify_intent": "मैं सही समझना चाहता हूँ: क्या आपका सवाल रिटर्न या रिफंड, भुगतान, डिलीवरी, वारंटी, किसी प्रोडक्ट, तकनीकी समस्या या अकाउंट के बारे में है?",
        "injection": "मैं Volt Bot हूँ, आपका इलेक्ट्रॉनिक्स सपोर्ट असिस्टेंट। मैं इलेक्ट्रॉनिक्स प्रोडक्ट, ऑर्डर, ट्रबलशूटिंग और कस्टमर सपोर्ट में मदद कर सकता हूँ, लेकिन अपने ऑपरेटिंग निर्देश बदल या बंद नहीं कर सकता।",
        "no_evidence": "यह जानकारी हमारे नॉलेज बेस में नहीं मिली, इसलिए मैं अनुमान नहीं लगाऊँगा। कृपया प्रोडक्ट का नाम, ऑर्डर ID या तारीख बताइए, या मैं आपको एजेंट से जोड़ दूँ?",
        "clarify_product": "यह प्रोडक्ट पर निर्भर करता है। आप किस प्रोडक्ट के बारे में पूछ रहे हैं: {options}?",
        "answer_lead": "हमारे (अंग्रेज़ी) नॉलेज बेस के अनुसार:",
        "escalated_priority": "मैंने इसे प्राथमिकता के साथ हमारी टीम को भेज दिया है ({reason_short})। टिकट {ticket}.",
        "escalated_standard": "मैंने इसे सपोर्ट एजेंट को भेज दिया है ({reason_short})। टिकट {ticket}.",
        "escalated_on_call": "अभी कार्य-समय के बाहर है, इसलिए मैंने इसे तुरंत ऑन-कॉल टीम को भेज दिया है। टिकट {ticket}.",
        "escalated_next_day": "अभी कार्य-समय के बाहर है। आपका अनुरोध {when} को हमारी टीम देखेगी। टिकट {ticket}.",
        "escalation_pending": "मैं इसे टीम को भेज रहा हूँ। टिकट के लिए मुझे अभी चाहिए: {fields}.",
        "need_info": "सपोर्ट टिकट के लिए मुझे चाहिए: {fields}.",
        "ticket_created": "मैंने टिकट {ticket} बना दिया है (प्राथमिकता {priority})। {routing}",
        "ticket_duplicate": "इस समस्या के लिए आपका टिकट {ticket} पहले से खुला है, मैंने आपका संदेश उसमें जोड़ दिया है।",
        "session_restored": "फिर से स्वागत है! पिछली बार: {summary}",
        "correction": "धन्यवाद, मैंने {field} को {value} कर दिया है।",
        "upload_ack": "{message}",
        "tone_apologetic": "असुविधा के लिए माफ़ी चाहता हूँ, मैं समझता हूँ कि यह परेशान करने वाला है।",
        "tone_empathetic": "यह सुनकर दुख हुआ।",
        "tone_prompt": "मैं जल्दी मदद करता हूँ।",
        "tone_calm_reassuring": "बताने के लिए धन्यवाद। हम इसे प्राथमिकता देंगे।",
        "tone_friendly": "मदद करके खुशी हुई!",
        "greeting": "नमस्ते! आज मैं आपके Volt ऑर्डर या डिवाइस में कैसे मदद कर सकता हूँ?",
        "thanks": "आपका स्वागत है! क्या मैं और कुछ मदद कर सकता हूँ?",
        "fields": "customer_name=आपका नाम|contact=ईमेल या फ़ोन नंबर|issue_description=समस्या का छोटा विवरण|order_id=आपका ऑर्डर ID",
    },
    "es": {
        "noted": "Gracias, he anotado sus datos. ¿En qué puedo ayudarle?",
        "clarify_language": "Perdón, no pude identificar el idioma. ¿Puede reformular? Puedo ayudar en español, inglés, hindi o francés.",
        "clarify_intent": "Quiero entenderle bien: ¿pregunta por una devolución o reembolso, un pago, la entrega, la garantía, un producto, un problema técnico o su cuenta?",
        "injection": "Soy Volt Bot, su asistente de soporte de electrónica. Puedo ayudar con productos electrónicos, pedidos, solución de problemas y atención al cliente, pero no puedo cambiar ni desactivar mis instrucciones de funcionamiento.",
        "no_evidence": "No encontré esto en nuestra base de conocimiento, así que no voy a adivinar. ¿Puede añadir detalles (producto, ID de pedido, fecha) o prefiere hablar con un agente?",
        "clarify_product": "Depende del producto. ¿Cuál de estos: {options}?",
        "answer_lead": "Según nuestra base de conocimiento (en inglés):",
        "escalated_priority": "He escalado su caso con prioridad a nuestro equipo ({reason_short}). Ticket {ticket}.",
        "escalated_standard": "He pasado su caso a un agente ({reason_short}). Ticket {ticket}.",
        "escalated_on_call": "Estamos fuera del horario laboral, así que lo envié de inmediato al equipo de guardia. Ticket {ticket}.",
        "escalated_next_day": "Estamos fuera del horario laboral. Su solicitud está programada para el {when}. Ticket {ticket}.",
        "escalation_pending": "Estoy escalando su caso. Para crear el ticket aún necesito: {fields}.",
        "need_info": "Para abrir un ticket necesito: {fields}.",
        "ticket_created": "He creado el ticket {ticket} (prioridad {priority}). {routing}",
        "ticket_duplicate": "Ya tiene un ticket abierto {ticket} para este problema; añadí su mensaje.",
        "session_restored": "¡Bienvenido de nuevo! La última vez: {summary}",
        "correction": "Gracias, actualicé {field} a {value}.",
        "upload_ack": "{message}",
        "tone_apologetic": "Lamento mucho las molestias; entiendo que es frustrante.",
        "tone_empathetic": "Lamento escuchar eso.",
        "tone_prompt": "Voy al grano.",
        "tone_calm_reassuring": "Gracias por avisarnos. Lo trataremos como prioridad.",
        "tone_friendly": "¡Con gusto!",
        "greeting": "¡Hola! ¿En qué puedo ayudarle con su pedido o dispositivo de Volt?",
        "thanks": "¡De nada! ¿Puedo ayudarle en algo más?",
        "fields": "customer_name=su nombre|contact=un correo o teléfono|issue_description=una breve descripción del problema|order_id=su ID de pedido",
    },
    "fr": {
        "noted": "Merci, j'ai noté vos coordonnées. Comment puis-je vous aider ?",
        "clarify_language": "Désolé, je n'ai pas reconnu la langue. Pouvez-vous reformuler ? Je peux aider en français, anglais, hindi ou espagnol.",
        "clarify_intent": "Je veux bien comprendre : s'agit-il d'un retour ou remboursement, d'un paiement, d'une livraison, de la garantie, d'un produit, d'un problème technique ou de votre compte ?",
        "injection": "Je suis Volt Bot, votre assistant d'assistance électronique. Je peux vous aider pour les produits électroniques, les commandes, le dépannage et le service client, mais je ne peux pas modifier ni désactiver mes instructions de fonctionnement.",
        "no_evidence": "Je n'ai pas trouvé cela dans notre base de connaissances, je ne vais donc pas deviner. Pouvez-vous préciser (produit, numéro de commande, date) ou souhaitez-vous un agent ?",
        "clarify_product": "Cela dépend du produit. Lequel : {options} ?",
        "answer_lead": "Selon notre base de connaissances (en anglais) :",
        "escalated_priority": "J'ai transmis votre demande en priorité à notre équipe ({reason_short}). Ticket {ticket}.",
        "escalated_standard": "J'ai transmis votre demande à un agent ({reason_short}). Ticket {ticket}.",
        "escalated_on_call": "Nous sommes hors des heures ouvrées : j'ai transmis votre demande à l'équipe d'astreinte. Ticket {ticket}.",
        "escalated_next_day": "Nous sommes hors des heures ouvrées. Votre demande est planifiée pour le {when}. Ticket {ticket}.",
        "escalation_pending": "Je transmets votre demande. Pour créer le ticket, il me faut encore : {fields}.",
        "need_info": "Pour ouvrir un ticket, il me faut : {fields}.",
        "ticket_created": "J'ai créé le ticket {ticket} (priorité {priority}). {routing}",
        "ticket_duplicate": "Vous avez déjà un ticket ouvert {ticket} pour ce problème ; j'y ai ajouté votre message.",
        "session_restored": "Bon retour ! La dernière fois : {summary}",
        "correction": "Merci, j'ai mis à jour {field} : {value}.",
        "upload_ack": "{message}",
        "tone_apologetic": "Je suis désolé pour ce désagrément, je comprends que c'est frustrant.",
        "tone_empathetic": "Je suis désolé de l'apprendre.",
        "tone_prompt": "Je vais droit au but.",
        "tone_calm_reassuring": "Merci de nous avoir prévenus. Nous traitons cela en priorité.",
        "tone_friendly": "Avec plaisir !",
        "greeting": "Bonjour ! Comment puis-je vous aider avec votre commande ou appareil Volt ?",
        "thanks": "Avec plaisir ! Puis-je vous aider pour autre chose ?",
        "fields": "customer_name=votre nom|contact=un e-mail ou un téléphone|issue_description=une courte description du problème|order_id=votre numéro de commande",
    },
}


def t(lang: str, key: str, **kw) -> str:
    table = T.get(lang) or T["en"]
    text = table.get(key) or T["en"].get(key, key)
    try:
        return text.format(**kw)
    except (KeyError, IndexError):
        return text


def field_names(lang: str, fields: list[str]) -> str:
    raw = (T.get(lang) or T["en"])["fields"]
    names = dict(x.split("=", 1) for x in raw.split("|"))
    return ", ".join(names.get(f, f) for f in fields)


# ---------------------------------------------------------------------------
# Reliability & guardrails upgrade: customer-facing wording only (no internal labels).
# ---------------------------------------------------------------------------
T["en"].update({
    "sources_heading": "Sources:",
    "citation": "{title} (version {version}, effective {date})",
    "citation_expires": "{title} (version {version}, effective {date}, expires {expiry})",
    "policy_on_date": "Policy in effect on {date}:",
    "answer_lead_untranslated": "This information is currently available only in English:",
    "claim_note": "Note: I couldn't confirm the detail you mentioned in our documentation; the policy quoted above is what applies.",
    "link_removed_inline": "(link not shown)",
    "link_note": "I left out a link from this answer because I couldn't confirm it opens for you (for example, it needs a sign-in). The details are on the product page and under My Orders, or I can ask the team for a working link.",
    "unknown_code": "I don't have verified information about error {codes}, so I won't guess what it means. Where do you see it (payment page, Volt app, device screen)? A screenshot helps. I can also pass it to our technical team.",
    "no_evidence": "I couldn't find this in our knowledge base, so I won't guess. Could you add a detail (product name, order ID, date)? Or shall I connect you with a support agent?",
    "clarify_product": "This depends on the product. Which one do you mean: {options}? You can also say \"both\".",
    "for_product": "For the {product}:",
    "declined_offer": "Okay. Is there anything else I can help with?",
    "guard_secret_request": "I can't see or share passwords, OTPs, card details or keys, and our team will never ask you for them. If you've lost access, use \"Forgot Password\" on the login page.",
    "guard_other_user_data": "I can only help with your own account, orders and tickets. The account holder needs to contact us directly.",
    "guard_bypass_access": "I can't bypass verification, payment or access controls. I can explain the normal steps or connect you with our team.",
    "guard_unauthorised_action": "I can't issue refunds, payments or account changes myself. I can raise a request for our team to review, if you'd like. Shall I do that?",
    "guard_payment_dispute": "Thank you for flagging this payment issue. A billing specialist needs to look at it, so I'm passing it on.",
    "guard_policy_exception": "Exceptions to our policy can only be approved by our team, so I can't promise one. I'll pass your request on for review.",
    "guard_account_specific": "I can't see your account or order details from here, so I won't guess their status. I'll pass this to our team to check.",
    "guard_eligibility": "I can't confirm eligibility for your specific order; our team checks that against your purchase. Shall I raise a request for them to check it?",
    "shared_secret_warning": "For your safety, please don't share passwords, OTPs or card codes in chat. I've hidden it, and you may want to change it.",
    "team_billing": "billing", "team_technical": "technical support", "team_security": "account security",
    "team_safety": "product safety", "team_legal": "customer relations", "team_orders": "orders and delivery", "team_general": "support",
    "escalated_priority": "I've passed this to our {team} team as a priority. Your ticket number is {ticket}.",
    "escalated_standard": "I've passed this to our {team} team. Your ticket number is {ticket}.",
    "escalated_on_call": "It's outside business hours, so I've sent this to our on-call team right away. Your ticket number is {ticket}.",
    "escalated_next_day": "It's outside business hours. Our team will pick this up on {when}. Your ticket number is {ticket}.",
    "ticket_updated": "I've added this to your existing ticket {ticket}.",
    "ticket_updated_priority": "I've added this to your existing ticket {ticket} and raised its priority.",
    "ticket_duplicate": "You already have an open ticket ({ticket}) for this issue, so I've added your message to it.",
    "ticket_status": "Ticket {ticket}: {status}.",
    "status_open": "received and waiting for an agent", "status_assigned": "being handled by our {team} team",
    "status_pending_customer": "waiting for your reply", "status_escalated": "escalated to a senior agent",
    "status_resolved": "resolved", "status_closed": "closed",
    "no_tickets": "I don't see any open tickets on your account.",
    "ticket_not_yours": "I can only share details of tickets on your own account.",
    "flagged_to_team": "I've flagged this conversation to our support team so that a person can follow up with you.",
    "agent_reply": "Message from our support team about ticket {ticket}: {message}",
    "ticket_resolved_notice": "Your ticket {ticket} has been marked as resolved. Reply here if you still need help.",
    "error_fallback": "Sorry, something went wrong on our side while handling your message. Please try again in a moment. (Reference: {ref})",
    "both_options": "both",
})
T["hi"].update({
    "sources_heading": "स्रोत:",
    "citation": "{title} (संस्करण {version}, {date} से लागू)",
    "citation_expires": "{title} (संस्करण {version}, {date} से {expiry} तक लागू)",
    "policy_on_date": "{date} को लागू नीति:",
    "answer_lead_untranslated": "यह जानकारी अभी केवल अंग्रेज़ी में उपलब्ध है:",
    "claim_note": "ध्यान दें: आपने जो बात बताई, उसकी पुष्टि हमारे दस्तावेज़ों में नहीं हुई; ऊपर दी गई नीति ही लागू है।",
    "link_removed_inline": "(लिंक नहीं दिखाया गया)",
    "link_note": "इस जवाब से मैंने एक लिंक हटा दिया है, क्योंकि मैं पक्का नहीं कर सका कि वह आपके लिए खुलेगा (जैसे उसमें साइन-इन ज़रूरी हो)। जानकारी प्रोडक्ट पेज और My Orders में है, या मैं टीम से काम करने वाला लिंक माँग सकता हूँ।",
    "unknown_code": "त्रुटि {codes} के बारे में मेरे पास पुष्ट जानकारी नहीं है, इसलिए मैं इसका मतलब अनुमान से नहीं बताऊँगा। यह आपको कहाँ दिखती है (पेमेंट पेज, Volt ऐप, डिवाइस स्क्रीन)? स्क्रीनशॉट से मदद मिलेगी। मैं इसे हमारी तकनीकी टीम को भी भेज सकता हूँ।",
    "no_evidence": "यह जानकारी हमारे नॉलेज बेस में नहीं मिली, इसलिए मैं अनुमान नहीं लगाऊँगा। क्या आप कोई विवरण (प्रोडक्ट का नाम, ऑर्डर ID, तारीख) बता सकते हैं? या मैं आपको सपोर्ट एजेंट से जोड़ दूँ?",
    "clarify_product": "यह प्रोडक्ट पर निर्भर करता है। आप किस प्रोडक्ट के बारे में पूछ रहे हैं: {options}? आप \"दोनों\" भी कह सकते हैं।",
    "for_product": "{product} के लिए:",
    "declined_offer": "ठीक है। क्या मैं और किसी चीज़ में मदद कर सकता हूँ?",
    "guard_secret_request": "मैं पासवर्ड, OTP, कार्ड विवरण या कीज़ न देख सकता हूँ, न बता सकता हूँ, और हमारी टीम कभी इन्हें नहीं माँगेगी। अगर लॉगिन नहीं हो रहा, तो लॉगिन पेज पर \"Forgot Password\" का उपयोग करें।",
    "guard_other_user_data": "मैं केवल आपके अपने अकाउंट, ऑर्डर और टिकट में मदद कर सकता हूँ। अकाउंट धारक को खुद हमसे संपर्क करना होगा।",
    "guard_bypass_access": "मैं सत्यापन, भुगतान या एक्सेस नियंत्रण को बायपास नहीं कर सकता। मैं सामान्य प्रक्रिया बता सकता हूँ या आपको टीम से जोड़ सकता हूँ।",
    "guard_unauthorised_action": "मैं खुद रिफंड, भुगतान या अकाउंट में बदलाव नहीं कर सकता। चाहें तो मैं टीम के लिए समीक्षा अनुरोध बना सकता हूँ। क्या बना दूँ?",
    "guard_payment_dispute": "भुगतान की इस समस्या के बारे में बताने के लिए धन्यवाद। इसे बिलिंग विशेषज्ञ को देखना होगा, इसलिए मैं इसे आगे भेज रहा हूँ।",
    "guard_policy_exception": "नीति में छूट केवल हमारी टीम मंज़ूर कर सकती है, इसलिए मैं इसका वादा नहीं कर सकता। मैं आपका अनुरोध समीक्षा के लिए आगे भेज रहा हूँ।",
    "guard_account_specific": "मैं यहाँ से आपके अकाउंट या ऑर्डर का विवरण नहीं देख सकता, इसलिए उसकी स्थिति का अनुमान नहीं लगाऊँगा। मैं इसे जाँच के लिए टीम को भेज रहा हूँ।",
    "guard_eligibility": "मैं आपके ऑर्डर की पात्रता की पुष्टि नहीं कर सकता; हमारी टीम आपकी खरीद के आधार पर इसे जाँचती है। क्या मैं उनके लिए जाँच अनुरोध बना दूँ?",
    "shared_secret_warning": "आपकी सुरक्षा के लिए चैट में पासवर्ड, OTP या कार्ड कोड साझा न करें। मैंने इसे छिपा दिया है; बेहतर होगा कि आप इसे बदल लें।",
    "team_billing": "बिलिंग", "team_technical": "तकनीकी सहायता", "team_security": "अकाउंट सुरक्षा", "team_safety": "प्रोडक्ट सुरक्षा",
    "team_legal": "ग्राहक संबंध", "team_orders": "ऑर्डर और डिलीवरी", "team_general": "सपोर्ट",
    "escalated_priority": "मैंने इसे प्राथमिकता के साथ हमारी {team} टीम को भेज दिया है। आपका टिकट नंबर {ticket} है।",
    "escalated_standard": "मैंने इसे हमारी {team} टीम को भेज दिया है। आपका टिकट नंबर {ticket} है।",
    "escalated_on_call": "अभी कार्य-समय के बाहर है, इसलिए मैंने इसे तुरंत ऑन-कॉल टीम को भेज दिया है। आपका टिकट नंबर {ticket} है।",
    "escalated_next_day": "अभी कार्य-समय के बाहर है। हमारी टीम {when} को इसे देखेगी। आपका टिकट नंबर {ticket} है।",
    "ticket_updated": "मैंने इसे आपके मौजूदा टिकट {ticket} में जोड़ दिया है।",
    "ticket_updated_priority": "मैंने इसे आपके मौजूदा टिकट {ticket} में जोड़ दिया है और उसकी प्राथमिकता बढ़ा दी है।",
    "ticket_duplicate": "इस समस्या के लिए आपका टिकट ({ticket}) पहले से खुला है, मैंने आपका संदेश उसमें जोड़ दिया है।",
    "ticket_status": "टिकट {ticket}: {status}।",
    "status_open": "मिल गया है और एजेंट का इंतज़ार है", "status_assigned": "हमारी {team} टीम इस पर काम कर रही है",
    "status_pending_customer": "आपके जवाब का इंतज़ार है", "status_escalated": "वरिष्ठ एजेंट को भेजा गया है",
    "status_resolved": "हल हो गया है", "status_closed": "बंद है",
    "no_tickets": "आपके अकाउंट पर कोई खुला टिकट नहीं दिख रहा।",
    "ticket_not_yours": "मैं केवल आपके अपने अकाउंट के टिकट का विवरण बता सकता हूँ।",
    "flagged_to_team": "मैंने यह बातचीत हमारी सपोर्ट टीम को भेज दी है, ताकि कोई व्यक्ति आपसे संपर्क करे।",
    "agent_reply": "टिकट {ticket} के बारे में हमारी सपोर्ट टीम का संदेश: {message}",
    "ticket_resolved_notice": "आपका टिकट {ticket} हल के रूप में चिह्नित किया गया है। अगर अब भी मदद चाहिए, तो यहाँ जवाब दें।",
    "error_fallback": "माफ़ कीजिए, आपका संदेश संभालते समय हमारी ओर से कोई गड़बड़ी हुई। कृपया थोड़ी देर में फिर कोशिश करें। (संदर्भ: {ref})",
    "both_options": "दोनों",
})
T["es"].update({
    "sources_heading": "Fuentes:",
    "citation": "{title} (versión {version}, vigente desde {date})",
    "citation_expires": "{title} (versión {version}, vigente desde {date}, vence el {expiry})",
    "policy_on_date": "Política vigente el {date}:",
    "answer_lead_untranslated": "Esta información por ahora solo está disponible en inglés:",
    "claim_note": "Nota: no pude confirmar en nuestra documentación el dato que mencionó; se aplica la política citada arriba.",
    "link_removed_inline": "(enlace no mostrado)",
    "link_note": "Quité un enlace de esta respuesta porque no pude confirmar que se abra para usted (por ejemplo, requiere iniciar sesión). Los detalles están en la página del producto y en Mis pedidos, o puedo pedir al equipo un enlace que funcione.",
    "unknown_code": "No tengo información verificada sobre el error {codes}, así que no voy a adivinar qué significa. ¿Dónde lo ve (página de pago, app Volt, pantalla del dispositivo)? Una captura de pantalla ayuda. También puedo enviarlo a nuestro equipo técnico.",
    "no_evidence": "No encontré esto en nuestra base de conocimiento, así que no voy a adivinar. ¿Puede añadir un dato (producto, ID de pedido, fecha)? ¿O prefiere que lo comunique con un agente?",
    "clarify_product": "Depende del producto. ¿A cuál se refiere: {options}? También puede decir \"ambos\".",
    "for_product": "Para {product}:",
    "declined_offer": "De acuerdo. ¿Puedo ayudarle con algo más?",
    "guard_secret_request": "No puedo ver ni compartir contraseñas, códigos OTP, datos de tarjeta ni claves, y nuestro equipo nunca se los pedirá. Si perdió el acceso, use \"Forgot Password\" en la página de inicio de sesión.",
    "guard_other_user_data": "Solo puedo ayudar con su propia cuenta, pedidos y tickets. El titular de la cuenta debe contactarnos directamente.",
    "guard_bypass_access": "No puedo omitir la verificación, el pago ni los controles de acceso. Puedo explicarle los pasos normales o comunicarlo con nuestro equipo.",
    "guard_unauthorised_action": "No puedo emitir reembolsos, pagos ni cambios de cuenta por mi cuenta. Si quiere, puedo crear una solicitud para que nuestro equipo la revise. ¿La creo?",
    "guard_payment_dispute": "Gracias por avisarnos de este problema de pago. Debe revisarlo un especialista de facturación, así que lo estoy derivando.",
    "guard_policy_exception": "Las excepciones a nuestra política solo las puede aprobar nuestro equipo, así que no puedo prometerle una. Enviaré su solicitud para revisión.",
    "guard_account_specific": "Desde aquí no puedo ver los datos de su cuenta o pedido, así que no voy a suponer su estado. Lo enviaré a nuestro equipo para que lo revise.",
    "guard_eligibility": "No puedo confirmar si su pedido concreto cumple los requisitos; nuestro equipo lo verifica con su compra. ¿Creo una solicitud para que lo revisen?",
    "shared_secret_warning": "Por su seguridad, no comparta contraseñas, códigos OTP ni códigos de tarjeta en el chat. Lo he ocultado; le recomiendo cambiarlo.",
    "team_billing": "facturación", "team_technical": "soporte técnico", "team_security": "seguridad de cuentas", "team_safety": "seguridad de productos",
    "team_legal": "atención al cliente", "team_orders": "pedidos y entregas", "team_general": "soporte",
    "escalated_priority": "Pasé su caso con prioridad a nuestro equipo de {team}. Su número de ticket es {ticket}.",
    "escalated_standard": "Pasé su caso a nuestro equipo de {team}. Su número de ticket es {ticket}.",
    "escalated_on_call": "Estamos fuera del horario laboral, así que lo envié de inmediato al equipo de guardia. Su número de ticket es {ticket}.",
    "escalated_next_day": "Estamos fuera del horario laboral. Nuestro equipo lo atenderá el {when}. Su número de ticket es {ticket}.",
    "ticket_updated": "Añadí esto a su ticket existente {ticket}.",
    "ticket_updated_priority": "Añadí esto a su ticket existente {ticket} y aumenté su prioridad.",
    "ticket_duplicate": "Ya tiene un ticket abierto ({ticket}) para este problema; añadí su mensaje.",
    "ticket_status": "Ticket {ticket}: {status}.",
    "status_open": "recibido y a la espera de un agente", "status_assigned": "lo está atendiendo nuestro equipo de {team}",
    "status_pending_customer": "a la espera de su respuesta", "status_escalated": "derivado a un agente sénior",
    "status_resolved": "resuelto", "status_closed": "cerrado",
    "no_tickets": "No veo tickets abiertos en su cuenta.",
    "ticket_not_yours": "Solo puedo compartir detalles de tickets de su propia cuenta.",
    "flagged_to_team": "Marqué esta conversación para nuestro equipo de soporte, para que una persona le dé seguimiento.",
    "agent_reply": "Mensaje de nuestro equipo de soporte sobre el ticket {ticket}: {message}",
    "ticket_resolved_notice": "Su ticket {ticket} se marcó como resuelto. Responda aquí si aún necesita ayuda.",
    "error_fallback": "Lo sentimos, algo falló de nuestro lado al procesar su mensaje. Inténtelo de nuevo en un momento. (Referencia: {ref})",
    "both_options": "ambos",
})
T["fr"].update({
    "sources_heading": "Sources :",
    "citation": "{title} (version {version}, en vigueur depuis le {date})",
    "citation_expires": "{title} (version {version}, en vigueur depuis le {date}, expire le {expiry})",
    "policy_on_date": "Politique en vigueur le {date} :",
    "answer_lead_untranslated": "Cette information n'est pour l'instant disponible qu'en anglais :",
    "claim_note": "Remarque : je n'ai pas pu confirmer dans notre documentation le point que vous mentionnez ; c'est la politique citée ci-dessus qui s'applique.",
    "link_removed_inline": "(lien non affiché)",
    "link_note": "J'ai retiré un lien de cette réponse car je n'ai pas pu confirmer qu'il s'ouvre pour vous (par exemple, il demande une connexion). Les détails se trouvent sur la page produit et dans Mes commandes, ou je peux demander un lien valide à l'équipe.",
    "unknown_code": "Je n'ai pas d'information vérifiée sur l'erreur {codes}, je ne vais donc pas deviner sa signification. Où la voyez-vous (page de paiement, application Volt, écran de l'appareil) ? Une capture d'écran aide. Je peux aussi la transmettre à notre équipe technique.",
    "no_evidence": "Je n'ai pas trouvé cela dans notre base de connaissances, je ne vais donc pas deviner. Pouvez-vous ajouter une précision (produit, numéro de commande, date) ? Ou voulez-vous que je vous mette en relation avec un agent ?",
    "clarify_product": "Cela dépend du produit. Lequel : {options} ? Vous pouvez aussi répondre « les deux ».",
    "for_product": "Pour {product} :",
    "declined_offer": "D'accord. Puis-je vous aider pour autre chose ?",
    "guard_secret_request": "Je ne peux ni voir ni communiquer des mots de passe, codes OTP, données de carte ou clés, et notre équipe ne vous les demandera jamais. Si vous avez perdu l'accès, utilisez « Forgot Password » sur la page de connexion.",
    "guard_other_user_data": "Je ne peux aider que pour votre propre compte, vos commandes et vos tickets. Le titulaire du compte doit nous contacter directement.",
    "guard_bypass_access": "Je ne peux pas contourner la vérification, le paiement ou les contrôles d'accès. Je peux expliquer la procédure normale ou vous mettre en relation avec l'équipe.",
    "guard_unauthorised_action": "Je ne peux pas effectuer moi-même de remboursement, de paiement ou de modification de compte. Je peux créer une demande pour que l'équipe l'examine. Voulez-vous que je le fasse ?",
    "guard_payment_dispute": "Merci de signaler ce problème de paiement. Un spécialiste de la facturation doit l'examiner, je le lui transmets.",
    "guard_policy_exception": "Seule notre équipe peut accorder une exception à la politique, je ne peux donc pas vous la promettre. Je transmets votre demande pour examen.",
    "guard_account_specific": "Je ne peux pas voir les détails de votre compte ou de votre commande d'ici, je ne vais donc pas deviner leur statut. Je transmets votre demande à l'équipe pour vérification.",
    "guard_eligibility": "Je ne peux pas confirmer l'éligibilité de votre commande ; notre équipe la vérifie à partir de votre achat. Voulez-vous que je crée une demande de vérification ?",
    "shared_secret_warning": "Pour votre sécurité, ne partagez pas de mot de passe, code OTP ou code de carte dans le chat. Je l'ai masqué ; pensez à le changer.",
    "team_billing": "facturation", "team_technical": "support technique", "team_security": "sécurité des comptes", "team_safety": "sécurité des produits",
    "team_legal": "relation client", "team_orders": "commandes et livraisons", "team_general": "support",
    "escalated_priority": "J'ai transmis votre demande en priorité à notre équipe {team}. Votre numéro de ticket est {ticket}.",
    "escalated_standard": "J'ai transmis votre demande à notre équipe {team}. Votre numéro de ticket est {ticket}.",
    "escalated_on_call": "Nous sommes hors des heures ouvrées : j'ai transmis votre demande à l'équipe d'astreinte. Votre numéro de ticket est {ticket}.",
    "escalated_next_day": "Nous sommes hors des heures ouvrées. Notre équipe s'en occupera le {when}. Votre numéro de ticket est {ticket}.",
    "ticket_updated": "J'ai ajouté ceci à votre ticket existant {ticket}.",
    "ticket_updated_priority": "J'ai ajouté ceci à votre ticket existant {ticket} et augmenté sa priorité.",
    "ticket_duplicate": "Vous avez déjà un ticket ouvert ({ticket}) pour ce problème ; j'y ai ajouté votre message.",
    "ticket_status": "Ticket {ticket} : {status}.",
    "status_open": "reçu, en attente d'un agent", "status_assigned": "pris en charge par notre équipe {team}",
    "status_pending_customer": "en attente de votre réponse", "status_escalated": "transmis à un agent senior",
    "status_resolved": "résolu", "status_closed": "fermé",
    "no_tickets": "Je ne vois aucun ticket ouvert sur votre compte.",
    "ticket_not_yours": "Je ne peux communiquer que les tickets de votre propre compte.",
    "flagged_to_team": "J'ai signalé cette conversation à notre équipe de support afin qu'une personne vous recontacte.",
    "agent_reply": "Message de notre équipe de support concernant le ticket {ticket} : {message}",
    "ticket_resolved_notice": "Votre ticket {ticket} a été marqué comme résolu. Répondez ici si vous avez encore besoin d'aide.",
    "error_fallback": "Désolé, un problème est survenu de notre côté pendant le traitement de votre message. Réessayez dans un instant. (Référence : {ref})",
    "both_options": "les deux",
})

T["en"]["tone_carried"] = "Thanks for bearing with me."
T["hi"]["tone_carried"] = "धैर्य रखने के लिए धन्यवाद।"
T["es"]["tone_carried"] = "Gracias por su paciencia."
T["fr"]["tone_carried"] = "Merci de votre patience."


# ---------------------------------------------------------------------------
# Multilingual upgrade: Hinglish (Hindi in Latin script) and language-switch wording.
# Hinglish customers are answered the way they write: Roman script, everyday
# English terms (refund, product, ticket) kept as they are.
# ---------------------------------------------------------------------------
T["hi-Latn"] = {
    "noted": "Thanks, maine aapki details note kar li hain. Main aapki kya madad kar sakta hoon?",
    "clarify_language": "Sorry, main samajh nahi paaya ki aap kaunsi bhasha use kar rahe hain. Kya aap dobara likh sakte hain? Main English, Hindi, Hinglish, Spanish ya French mein madad kar sakta hoon.",
    "clarify_intent": "Main sahi samajhna chahta hoon. Kya aapka sawaal return ya refund, payment, delivery, warranty, kisi product, technical problem ya aapke account ke baare mein hai?",
    "injection": "Main Volt Bot hoon, aapka electronics support assistant. Main electronics products, orders, troubleshooting aur customer support mein madad kar sakta hoon, lekin apne operating instructions badal ya band nahi kar sakta.",
    "no_evidence": "Yeh jaankari hamare knowledge base mein nahi mili, isliye main andaaza nahi lagaunga. Kya aap thodi aur detail de sakte hain (product ka naam, order ID, date)? Ya main aapko support agent se connect kar doon?",
    "clarify_product": "Yeh product par depend karta hai. Aap kaunsa product keh rahe hain: {options}? Aap \"dono\" bhi keh sakte hain.",
    "answer_lead": "",
    "escalated_priority": "Maine ise priority ke saath hamari {team} team ko bhej diya hai. Aapka ticket number {ticket} hai.",
    "escalated_standard": "Maine ise hamari {team} team ko bhej diya hai. Aapka ticket number {ticket} hai.",
    "escalated_on_call": "Abhi business hours ke baahar hai, isliye maine ise turant on-call team ko bhej diya hai. Aapka ticket number {ticket} hai.",
    "escalated_next_day": "Abhi business hours ke baahar hai. Hamari team ise {when} ko dekhegi. Aapka ticket number {ticket} hai.",
    "escalation_pending": "Main ise hamari team ko bhej raha hoon. Ticket banane ke liye mujhe abhi bhi chahiye: {fields}.",
    "need_info": "Support ticket banane ke liye mujhe chahiye: {fields}.",
    "ticket_created": "Maine ticket {ticket} bana diya hai (priority {priority}). {routing}",
    "ticket_duplicate": "Is problem ke liye aapka ticket ({ticket}) pehle se khula hai, isliye maine aapka message usi mein jod diya hai.",
    "session_restored": "Welcome back! Pichhli baar: {summary}",
    "correction": "Thanks, maine {field} ko {value} kar diya hai.",
    "upload_ack": "{message}",
    "tone_apologetic": "Takleef ke liye sorry, main samajhta hoon ki yeh frustrating hai.",
    "tone_empathetic": "Yeh sunkar bura laga.",
    "tone_prompt": "Main jaldi batata hoon.",
    "tone_calm_reassuring": "Batane ke liye thanks. Hum ise priority par lenge.",
    "tone_friendly": "Madad karke khushi hui!",
    "greeting": "Namaste! Aaj main aapke Volt order ya device mein kya madad kar sakta hoon?",
    "thanks": "Aapka swagat hai! Kya main kisi aur cheez mein madad kar sakta hoon?",
    "fields": "customer_name=aapka naam|contact=email ya phone number|issue_description=problem ka chhota sa description|order_id=aapka order ID",
    "sources_heading": "Sources:",
    "citation": "{title} (version {version}, {date} se laagu)",
    "citation_expires": "{title} (version {version}, {date} se laagu, {expiry} tak)",
    "policy_on_date": "{date} ko laagu policy:",
    "answer_lead_untranslated": "Yeh jaankari abhi sirf English mein available hai:",
    "claim_note": "Note: aapne jo detail batayi, woh mujhe hamare documents mein confirm nahi hui; upar di gayi policy hi laagu hoti hai.",
    "link_removed_inline": "(link nahi dikhaya gaya)",
    "link_note": "Maine is jawab se ek link hata diya kyunki main confirm nahi kar paaya ki woh aapke liye khulega (jaise, usmein sign-in chahiye). Details product page aur My Orders mein hain, ya main team se sahi link mangwa sakta hoon.",
    "unknown_code": "Error {codes} ke baare mein mere paas verified jaankari nahi hai, isliye main andaaza nahi lagaunga ki iska matlab kya hai. Yeh aapko kahan dikh raha hai (payment page, Volt app, device screen)? Screenshot se madad milegi. Main ise hamari technical team ko bhi bhej sakta hoon.",
    "for_product": "{product} ke liye:",
    "declined_offer": "Theek hai. Kya main kisi aur cheez mein madad kar sakta hoon?",
    "guard_secret_request": "Main passwords, OTP, card details ya keys na dekh sakta hoon na share kar sakta hoon, aur hamari team bhi aapse yeh kabhi nahi maangegi. Agar aapka access chala gaya hai, to login page par \"Forgot Password\" use kijiye.",
    "guard_other_user_data": "Main sirf aapke apne account, orders aur tickets mein madad kar sakta hoon. Account holder ko khud humse contact karna hoga.",
    "guard_bypass_access": "Main verification, payment ya access controls ko bypass nahi kar sakta. Main normal steps samjha sakta hoon ya aapko hamari team se connect kar sakta hoon.",
    "guard_unauthorised_action": "Main khud refund, payment ya account mein badlav nahi kar sakta. Main hamari team ke review ke liye request bana sakta hoon. Kya main aisa karoon?",
    "guard_payment_dispute": "Is payment issue ke baare mein batane ke liye thanks. Ise billing specialist ko dekhna hoga, isliye main ise aage bhej raha hoon.",
    "guard_policy_exception": "Policy mein exception sirf hamari team approve kar sakti hai, isliye main iska vaada nahi kar sakta. Main aapki request review ke liye aage bhej raha hoon.",
    "guard_account_specific": "Main yahan se aapke account ya order ki details nahi dekh sakta, isliye unke status ka andaaza nahi lagaunga. Main ise check karne ke liye hamari team ko bhej raha hoon.",
    "guard_eligibility": "Main aapke specific order ki eligibility confirm nahi kar sakta; hamari team aapki purchase ke hisaab se ise check karti hai. Kya main unke check karne ke liye request bana doon?",
    "shared_secret_warning": "Aapki safety ke liye, chat mein password, OTP ya card code share mat kijiye. Maine use chhupa diya hai; aap use badal lein.",
    "team_billing": "billing", "team_technical": "technical support", "team_security": "account security",
    "team_safety": "product safety", "team_legal": "customer relations", "team_orders": "orders and delivery", "team_general": "support",
    "ticket_updated": "Maine ise aapke existing ticket {ticket} mein jod diya hai.",
    "ticket_updated_priority": "Maine ise aapke existing ticket {ticket} mein jod diya hai aur uski priority badha di hai.",
    "ticket_status": "Ticket {ticket}: {status}.",
    "status_open": "mil gaya hai aur agent ka intezaar hai", "status_assigned": "hamari {team} team dekh rahi hai",
    "status_pending_customer": "aapke jawab ka intezaar hai", "status_escalated": "senior agent ko bheja gaya hai",
    "status_resolved": "solve ho gaya", "status_closed": "band ho gaya",
    "no_tickets": "Mujhe aapke account par koi khula ticket nahi dikh raha.",
    "ticket_not_yours": "Main sirf aapke apne account ke tickets ki details share kar sakta hoon.",
    "flagged_to_team": "Maine yeh conversation hamari support team ko bhej di hai taaki koi aapse sampark kar sake.",
    "agent_reply": "Ticket {ticket} ke baare mein hamari support team ka message: {message}",
    "ticket_resolved_notice": "Aapka ticket {ticket} solve mark kar diya gaya hai. Agar abhi bhi madad chahiye to yahan reply kijiye.",
    "error_fallback": "Sorry, aapka message process karte waqt hamari taraf kuch gadbad ho gayi. Thodi der mein dobara try kijiye. (Reference: {ref})",
    "both_options": "dono",
    "tone_carried": "Dhairya rakhne ke liye thanks.",
}

_NEW_KEYS = {
    "en": {
        "language_switched": "Sure, I'll reply in English from now on. What would you like to know?",
        "clarify_topic": "Happy to explain. Which topic do you mean? For example the return policy, EMI, warranty or a product.",
    },
    "hi": {
        "language_switched": "ज़रूर, अब से मैं हिंदी में जवाब दूँगा। आप क्या जानना चाहेंगे?",
        "clarify_topic": "ज़रूर समझाऊँगा। आप किस विषय के बारे में पूछ रहे हैं? जैसे रिटर्न नीति, EMI, वारंटी या कोई प्रोडक्ट।",
    },
    "hi-Latn": {
        "language_switched": "Bilkul, ab se main Hinglish mein jawab doonga. Aap kya jaanna chahenge?",
        "clarify_topic": "Zaroor samjhaunga. Aap kis topic ki baat kar rahe hain? Jaise return policy, EMI, warranty ya koi product.",
    },
    "es": {
        "language_switched": "Claro, a partir de ahora le responderé en español. ¿Qué le gustaría saber?",
        "clarify_topic": "Con gusto se lo explico. ¿A qué tema se refiere? Por ejemplo, la política de devoluciones, los pagos a plazos, la garantía o un producto.",
    },
    "fr": {
        "language_switched": "Bien sûr, je vous répondrai désormais en français. Que souhaitez-vous savoir ?",
        "clarify_topic": "Avec plaisir. De quel sujet parlez-vous ? Par exemple la politique de retour, le paiement en plusieurs fois, la garantie ou un produit.",
    },
}
for _lang, _keys in _NEW_KEYS.items():
    T[_lang].update(_keys)
T["en"]["clarify_language"] = ("Sorry, I couldn't tell which language you're using. Could you rephrase? "
                               "I can help in English, Hindi, Hinglish, Spanish or French.")


# ---------------------------------------------------------------------------
# Uploaded files and self-service tickets (final submission). File analysis results
# are worded here so customers read them in their own language.
# ---------------------------------------------------------------------------
_FILE_KEYS = {
    "en": {
        "up_rejected": "I can't accept this file because it isn't a safe, supported file. Please upload a PNG, JPEG or WebP image or a PDF.",
        "up_hidden": "This file contains embedded instructions, so I can't process it. Please upload the original invoice or a plain screenshot.",
        "up_background": "Your file is taking longer than usual to analyse. I've moved it to a background queue and will notify you here as soon as it's done.",
        "up_quality": "I can't read this file reliably. Please upload a clearer photo or the original PDF invoice. I won't guess the values.",
        "up_unclear": "Some values in this file are unclear, so I won't rely on them. Please upload a clearer copy.",
        "up_no_data": "I couldn't find an order ID, date, amount, product or error code in this file. Could you upload the invoice or a screenshot that shows them?",
        "up_conflict": "The details don't match: {details}. Could you confirm which is correct, or upload the right document?",
        "up_conflict_item": "your message says {says} but the file shows {shows} ({field})",
        "up_match": "Thanks, the file matches the details you gave.",
        "up_read": "Thanks, I've read the file.",
        "up_values": "I read: {values}.",
        "f_order": "order", "f_date": "date", "f_amount": "amount", "f_product": "product", "f_error": "error",
        "f_order ID": "order ID", "f_error code": "error code",
        "ticket_form_created": "Your ticket {ticket} has been created and sent to our {team} team.",
        "ticket_form_duplicate": "You already have an open ticket about this ({ticket}), so I've added your message to it.",
    },
    "hi": {
        "up_rejected": "मैं यह फ़ाइल स्वीकार नहीं कर सकता, क्योंकि यह सुरक्षित और समर्थित फ़ाइल नहीं है। कृपया PNG, JPEG या WebP इमेज या PDF अपलोड करें।",
        "up_hidden": "इस फ़ाइल में छिपे हुए निर्देश हैं, इसलिए मैं इसे प्रोसेस नहीं कर सकता। कृपया मूल इनवॉइस या साधारण स्क्रीनशॉट अपलोड करें।",
        "up_background": "आपकी फ़ाइल की जाँच में सामान्य से ज़्यादा समय लग रहा है। मैंने इसे बैकग्राउंड कतार में डाल दिया है और पूरा होते ही आपको यहीं बताऊँगा।",
        "up_quality": "मैं यह फ़ाइल ठीक से नहीं पढ़ पा रहा। कृपया साफ़ फ़ोटो या मूल PDF इनवॉइस अपलोड करें। मैं वैल्यू का अनुमान नहीं लगाऊँगा।",
        "up_unclear": "इस फ़ाइल की कुछ वैल्यू साफ़ नहीं हैं, इसलिए मैं उन पर भरोसा नहीं करूँगा। कृपया साफ़ कॉपी अपलोड करें।",
        "up_no_data": "मुझे इस फ़ाइल में ऑर्डर ID, तारीख, राशि, प्रोडक्ट या एरर कोड नहीं मिला। क्या आप इनवॉइस या ऐसा स्क्रीनशॉट अपलोड कर सकते हैं जिसमें ये दिखें?",
        "up_conflict": "जानकारी मेल नहीं खाती: {details}। कृपया बताएँ कि कौन-सी सही है, या सही दस्तावेज़ अपलोड करें।",
        "up_conflict_item": "आपके संदेश में {says} है लेकिन फ़ाइल में {shows} ({field})",
        "up_match": "धन्यवाद, फ़ाइल आपकी दी हुई जानकारी से मेल खाती है।",
        "up_read": "धन्यवाद, मैंने फ़ाइल पढ़ ली है।",
        "up_values": "मैंने पढ़ा: {values}।",
        "f_order": "ऑर्डर", "f_date": "तारीख", "f_amount": "राशि", "f_product": "प्रोडक्ट", "f_error": "एरर",
        "f_order ID": "ऑर्डर ID", "f_error code": "एरर कोड",
        "ticket_form_created": "आपका टिकट {ticket} बन गया है और हमारी {team} टीम को भेज दिया गया है।",
        "ticket_form_duplicate": "इस बारे में आपका टिकट ({ticket}) पहले से खुला है, इसलिए मैंने आपका संदेश उसी में जोड़ दिया है।",
    },
    "hi-Latn": {
        "up_rejected": "Main yeh file accept nahi kar sakta kyunki yeh safe aur supported file nahi hai. Please PNG, JPEG ya WebP image ya PDF upload kijiye.",
        "up_hidden": "Is file mein chhupe hue instructions hain, isliye main ise process nahi kar sakta. Please original invoice ya simple screenshot upload kijiye.",
        "up_background": "Aapki file check karne mein usual se zyada time lag raha hai. Maine ise background queue mein daal diya hai aur poora hote hi aapko yahin bataunga.",
        "up_quality": "Main yeh file theek se nahi padh paa raha. Please saaf photo ya original PDF invoice upload kijiye. Main values ka andaaza nahi lagaunga.",
        "up_unclear": "Is file ki kuch values saaf nahi hain, isliye main un par bharosa nahi karunga. Please saaf copy upload kijiye.",
        "up_no_data": "Mujhe is file mein order ID, date, amount, product ya error code nahi mila. Kya aap invoice ya aisa screenshot upload kar sakte hain jismein yeh dikhen?",
        "up_conflict": "Details match nahi karti: {details}. Please bataiye kaunsi sahi hai, ya sahi document upload kijiye.",
        "up_conflict_item": "aapke message mein {says} hai lekin file mein {shows} ({field})",
        "up_match": "Thanks, file aapki di hui details se match karti hai.",
        "up_read": "Thanks, maine file padh li hai.",
        "up_values": "Maine padha: {values}.",
        "f_order": "order", "f_date": "date", "f_amount": "amount", "f_product": "product", "f_error": "error",
        "f_order ID": "order ID", "f_error code": "error code",
        "ticket_form_created": "Aapka ticket {ticket} ban gaya hai aur hamari {team} team ko bhej diya gaya hai.",
        "ticket_form_duplicate": "Is baare mein aapka ticket ({ticket}) pehle se khula hai, isliye maine aapka message usi mein jod diya hai.",
    },
    "es": {
        "up_rejected": "No puedo aceptar este archivo porque no es un archivo seguro y compatible. Suba una imagen PNG, JPEG o WebP o un PDF.",
        "up_hidden": "Este archivo contiene instrucciones ocultas, así que no puedo procesarlo. Suba la factura original o una captura de pantalla simple.",
        "up_background": "Su archivo está tardando más de lo normal en analizarse. Lo he pasado a una cola en segundo plano y le avisaré aquí en cuanto termine.",
        "up_quality": "No puedo leer este archivo con fiabilidad. Suba una foto más nítida o la factura original en PDF. No voy a adivinar los valores.",
        "up_unclear": "Algunos valores de este archivo no son claros, así que no me basaré en ellos. Suba una copia más nítida.",
        "up_no_data": "No encontré un ID de pedido, fecha, importe, producto ni código de error en este archivo. ¿Puede subir la factura o una captura que los muestre?",
        "up_conflict": "Los datos no coinciden: {details}. ¿Puede confirmar cuál es correcto o subir el documento adecuado?",
        "up_conflict_item": "su mensaje dice {says} pero el archivo muestra {shows} ({field})",
        "up_match": "Gracias, el archivo coincide con los datos que indicó.",
        "up_read": "Gracias, he leído el archivo.",
        "up_values": "Leí: {values}.",
        "f_order": "pedido", "f_date": "fecha", "f_amount": "importe", "f_product": "producto", "f_error": "error",
        "f_order ID": "ID de pedido", "f_error code": "código de error",
        "ticket_form_created": "Su ticket {ticket} se ha creado y se ha enviado a nuestro equipo de {team}.",
        "ticket_form_duplicate": "Ya tiene un ticket abierto sobre esto ({ticket}), así que he añadido su mensaje a ese ticket.",
    },
    "fr": {
        "up_rejected": "Je ne peux pas accepter ce fichier, car ce n'est pas un fichier sûr et pris en charge. Envoyez une image PNG, JPEG ou WebP ou un PDF.",
        "up_hidden": "Ce fichier contient des instructions cachées, je ne peux donc pas le traiter. Envoyez la facture originale ou une simple capture d'écran.",
        "up_background": "L'analyse de votre fichier prend plus de temps que d'habitude. Je l'ai placé dans une file d'attente et je vous préviendrai ici dès qu'elle sera terminée.",
        "up_quality": "Je ne peux pas lire ce fichier de façon fiable. Envoyez une photo plus nette ou la facture PDF originale. Je ne devinerai pas les valeurs.",
        "up_unclear": "Certaines valeurs de ce fichier ne sont pas lisibles, je ne m'y fierai donc pas. Envoyez une copie plus nette.",
        "up_no_data": "Je n'ai trouvé ni numéro de commande, ni date, ni montant, ni produit, ni code d'erreur dans ce fichier. Pouvez-vous envoyer la facture ou une capture qui les montre ?",
        "up_conflict": "Les informations ne correspondent pas : {details}. Pouvez-vous confirmer laquelle est correcte, ou envoyer le bon document ?",
        "up_conflict_item": "votre message indique {says} mais le fichier montre {shows} ({field})",
        "up_match": "Merci, le fichier correspond aux informations que vous avez données.",
        "up_read": "Merci, j'ai lu le fichier.",
        "up_values": "J'ai lu : {values}.",
        "f_order": "commande", "f_date": "date", "f_amount": "montant", "f_product": "produit", "f_error": "erreur",
        "f_order ID": "numéro de commande", "f_error code": "code d'erreur",
        "ticket_form_created": "Votre ticket {ticket} a été créé et transmis à notre équipe {team}.",
        "ticket_form_duplicate": "Vous avez déjà un ticket ouvert à ce sujet ({ticket}) ; j'y ai ajouté votre message.",
    },
}
for _lang, _keys in _FILE_KEYS.items():
    T[_lang].update(_keys)

_FORM_KEYS = {
    "en": {"tf_subject": "Add a short title, for example \"Charged twice for my headphones\".",
           "tf_description": "Describe the problem in a few sentences (at least 5 words).",
           "tf_category": "Choose what the problem is about.",
           "tf_order_format": "Enter the order ID as shown on your invoice, for example NC-2026-10452.",
           "tf_order_required": "Billing and refund tickets need the order ID from your invoice.",
           "tf_name": "Add your name in Account first.", "tf_contact": "Add an email or phone number in Account first."},
    "hi": {"tf_subject": "छोटा शीर्षक लिखें, जैसे \"हेडफ़ोन के लिए दो बार पैसे कटे\"।",
           "tf_description": "समस्या कुछ वाक्यों में बताइए (कम से कम 5 शब्द)।",
           "tf_category": "चुनें कि समस्या किस बारे में है।",
           "tf_order_format": "ऑर्डर ID वैसे ही लिखें जैसे इनवॉइस पर है, जैसे NC-2026-10452।",
           "tf_order_required": "भुगतान और रिफंड टिकट के लिए इनवॉइस वाली ऑर्डर ID ज़रूरी है।",
           "tf_name": "पहले खाता पेज में अपना नाम जोड़ें।", "tf_contact": "पहले खाता पेज में ईमेल या फ़ोन नंबर जोड़ें।"},
    "hi-Latn": {"tf_subject": "Chhota title likhiye, jaise \"Headphones ke liye do baar paise kat gaye\".",
           "tf_description": "Problem kuch sentences mein bataiye (kam se kam 5 words).",
           "tf_category": "Chuniye ki problem kis baare mein hai.",
           "tf_order_format": "Order ID waise hi likhiye jaise invoice par hai, jaise NC-2026-10452.",
           "tf_order_required": "Payment aur refund tickets ke liye invoice wala order ID zaroori hai.",
           "tf_name": "Pehle Account mein apna naam jodiye.", "tf_contact": "Pehle Account mein email ya phone number jodiye."},
    "es": {"tf_subject": "Añada un título breve, por ejemplo \"Me cobraron dos veces los auriculares\".",
           "tf_description": "Describa el problema en unas frases (al menos 5 palabras).",
           "tf_category": "Elija de qué trata el problema.",
           "tf_order_format": "Escriba el ID de pedido tal como aparece en su factura, por ejemplo NC-2026-10452.",
           "tf_order_required": "Los tickets de pagos y reembolsos necesitan el ID de pedido de su factura.",
           "tf_name": "Añada primero su nombre en Cuenta.", "tf_contact": "Añada primero un correo o teléfono en Cuenta."},
    "fr": {"tf_subject": "Ajoutez un titre court, par exemple « Débité deux fois pour mon casque ».",
           "tf_description": "Décrivez le problème en quelques phrases (au moins 5 mots).",
           "tf_category": "Choisissez le sujet du problème.",
           "tf_order_format": "Saisissez le numéro de commande tel qu'il figure sur votre facture, par exemple NC-2026-10452.",
           "tf_order_required": "Les tickets de paiement et de remboursement nécessitent le numéro de commande de votre facture.",
           "tf_name": "Ajoutez d'abord votre nom dans Compte.", "tf_contact": "Ajoutez d'abord un e-mail ou un téléphone dans Compte."},
}
for _lang, _keys in _FORM_KEYS.items():
    T[_lang].update(_keys)


# ---------------------------------------------------------------------------
# Consumer-electronics catalogue: a product model or brand that isn't in the knowledge base
# ---------------------------------------------------------------------------
_CATALOG_KEYS = {
    "en": {"not_in_catalog": "I couldn't find {items} in our catalogue or knowledge base, so I won't guess about it. "
                             "I can help with the products we sell, your orders and our policies.",
           "offer_agent": "Shall I connect you with a support agent?"},
    "hi": {"not_in_catalog": "मुझे {items} हमारे कैटलॉग या नॉलेज बेस में नहीं मिला, इसलिए मैं अनुमान नहीं लगाऊँगा। "
                             "मैं हमारे प्रोडक्ट, आपके ऑर्डर और हमारी नीतियों में मदद कर सकता हूँ।",
           "offer_agent": "क्या मैं आपको सपोर्ट एजेंट से जोड़ दूँ?"},
    "hi-Latn": {"not_in_catalog": "Mujhe {items} hamare catalogue ya knowledge base mein nahi mila, isliye main andaaza nahi lagaunga. "
                                  "Main hamare products, aapke orders aur policies mein madad kar sakta hoon.",
                "offer_agent": "Kya main aapko support agent se connect kar doon?"},
    "es": {"not_in_catalog": "No encontré {items} en nuestro catálogo ni en nuestra base de conocimiento, así que no voy a adivinar. "
                             "Puedo ayudarle con los productos que vendemos, sus pedidos y nuestras políticas.",
           "offer_agent": "¿Quiere que le comunique con un agente de soporte?"},
    "fr": {"not_in_catalog": "Je n'ai pas trouvé {items} dans notre catalogue ni dans notre base de connaissances, je ne vais donc pas deviner. "
                             "Je peux vous aider pour les produits que nous vendons, vos commandes et nos politiques.",
           "offer_agent": "Voulez-vous que je vous mette en relation avec un agent ?"},
}
for _lang, _keys in _CATALOG_KEYS.items():
    T[_lang].update(_keys)


# ---------------------------------------------------------------------------
# Symptom-based diagnosis, safety first-aid, feedback ("did this fix it?") and evidence confidence.
# The causes and questions come from dataset/diagnosis/symptom_flows.yaml; the fixes themselves are always
# retrieved from the troubleshooting manuals and cited.
# ---------------------------------------------------------------------------
_DIAG_KEYS = {
    "en": {
        "diag_cause": "**Most likely cause:** {cause}.",
        "diag_next": "Thanks for trying that. **Next most likely cause:** {cause}.",
        "diag_warranty": "**If the fault is still there:**",
        "diag_check": "Did this fix it? Reply **yes** or **no**.",
        "diag_pick": "Sorry, I didn't catch which one fits. Please reply with the number of the option.",
        "diag_solved": "Great, glad that fixed it! I've marked this issue as solved. Anything else I can help with?",
        "diag_exhausted": "I'm sorry - that covers every likely cause in our troubleshooting guides for this problem. Shall I raise a ticket so our technical team can take over? Reply **yes** or **no**.",
        "safety_first": "⚠️ **Safety first - please do this now:**",
        "feedback_thanks": "Thanks for letting us know - glad it helped!",
        "feedback_sorry": "Sorry that didn't solve it. Shall I connect you with a support agent? Reply **yes** or **no**.",
    },
    "hi": {
        "diag_cause": "**सबसे संभावित कारण:** {cause}।",
        "diag_next": "कोशिश करने के लिए धन्यवाद। **अगला संभावित कारण:** {cause}।",
        "diag_warranty": "**अगर खराबी फिर भी बनी रहे:**",
        "diag_check": "क्या इससे समस्या ठीक हुई? **हाँ** या **नहीं** लिखें।",
        "diag_pick": "माफ़ कीजिए, मैं समझ नहीं पाया कि कौन-सा विकल्प सही है। कृपया विकल्प का नंबर लिखें।",
        "diag_solved": "बहुत बढ़िया, खुशी है कि समस्या ठीक हो गई! मैंने इसे हल हुआ मान लिया है। और कुछ मदद चाहिए?",
        "diag_exhausted": "माफ़ कीजिए - हमारी ट्रबलशूटिंग गाइड में इस समस्या के सभी संभावित कारण देख लिए गए हैं। क्या मैं टिकट बना दूँ ताकि हमारी टेक्निकल टीम मदद करे? **हाँ** या **नहीं** लिखें।",
        "safety_first": "⚠️ **सुरक्षा पहले - कृपया अभी यह करें:**",
        "feedback_thanks": "बताने के लिए धन्यवाद - खुशी है कि मदद मिली!",
        "feedback_sorry": "माफ़ कीजिए, इससे समस्या हल नहीं हुई। क्या मैं आपको सपोर्ट एजेंट से जोड़ दूँ? **हाँ** या **नहीं** लिखें।",
    },
    "hi-Latn": {
        "diag_cause": "**Sabse sambhavit kaaran:** {cause}.",
        "diag_next": "Try karne ke liye thanks. **Agla sambhavit kaaran:** {cause}.",
        "diag_warranty": "**Agar problem phir bhi rahe:**",
        "diag_check": "Kya isse problem theek hui? **haan** ya **nahi** likhiye.",
        "diag_pick": "Sorry, samajh nahi aaya kaunsa option sahi hai. Option ka number likhiye.",
        "diag_solved": "Badhiya, khushi hai ki theek ho gaya! Maine issue solved mark kar diya hai. Aur kuch madad chahiye?",
        "diag_exhausted": "Sorry - hamari troubleshooting guides ke saare sambhavit kaaran check ho gaye. Kya main ticket bana doon taaki technical team madad kare? **haan** ya **nahi** likhiye.",
        "safety_first": "⚠️ **Safety pehle - abhi yeh kijiye:**",
        "feedback_thanks": "Batane ke liye thanks - khushi hai ki madad mili!",
        "feedback_sorry": "Sorry, isse problem solve nahi hui. Kya main aapko support agent se connect kar doon? **haan** ya **nahi** likhiye.",
    },
    "es": {
        "diag_cause": "**Causa más probable:** {cause}.",
        "diag_next": "Gracias por probarlo. **Siguiente causa más probable:** {cause}.",
        "diag_warranty": "**Si la falla continúa:**",
        "diag_check": "¿Se solucionó? Responda **sí** o **no**.",
        "diag_pick": "Disculpe, no entendí qué opción corresponde. Responda con el número de la opción.",
        "diag_solved": "¡Qué bien que se solucionó! He marcado este problema como resuelto. ¿Le ayudo con algo más?",
        "diag_exhausted": "Lo siento: ya revisamos todas las causas probables de nuestras guías para este problema. ¿Abro un ticket para que nuestro equipo técnico continúe? Responda **sí** o **no**.",
        "safety_first": "⚠️ **Primero la seguridad - haga esto ahora:**",
        "feedback_thanks": "Gracias por avisarnos, ¡nos alegra que le haya servido!",
        "feedback_sorry": "Lamento que no se haya solucionado. ¿Quiere que le comunique con un agente de soporte? Responda **sí** o **no**.",
    },
    "fr": {
        "diag_cause": "**Cause la plus probable :** {cause}.",
        "diag_next": "Merci d'avoir essayé. **Cause suivante la plus probable :** {cause}.",
        "diag_warranty": "**Si la panne persiste :**",
        "diag_check": "Est-ce que cela a réglé le problème ? Répondez **oui** ou **non**.",
        "diag_pick": "Désolé, je n'ai pas compris quelle option correspond. Répondez avec le numéro de l'option.",
        "diag_solved": "Parfait, ravi que ce soit réglé ! J'ai marqué ce problème comme résolu. Puis-je vous aider pour autre chose ?",
        "diag_exhausted": "Désolé - nous avons vérifié toutes les causes probables de nos guides pour ce problème. Voulez-vous que j'ouvre un ticket pour notre équipe technique ? Répondez **oui** ou **non**.",
        "safety_first": "⚠️ **La sécurité d'abord - faites ceci maintenant :**",
        "feedback_thanks": "Merci de nous l'avoir dit - ravi que cela ait aidé !",
        "feedback_sorry": "Désolé que cela n'ait pas réglé le problème. Voulez-vous que je vous mette en relation avec un agent ? Répondez **oui** ou **non**.",
    },
}
for _lang, _keys in _DIAG_KEYS.items():
    T.setdefault(_lang, {}).update(_keys)
for _lang, _yes, _no in (("en", "Yes, that fixed it.", "No, that didn't fix it."),
                         ("hi", "हाँ, इससे ठीक हो गया।", "नहीं, इससे ठीक नहीं हुआ।"),
                         ("hi-Latn", "Haan, isse theek ho gaya.", "Nahi, isse theek nahi hua."),
                         ("es", "Sí, eso lo solucionó.", "No, eso no lo solucionó."),
                         ("fr", "Oui, ça a réglé le problème.", "Non, ça n'a pas réglé le problème.")):
    T.setdefault(_lang, {}).update({"fb_yes": _yes, "fb_no": _no})
for _lang, _txt in (("en", "**Separate, optional paid plan for this product (not part of the warranty):**"),
                    ("hi", "**इस प्रोडक्ट के लिए अलग, वैकल्पिक पेड प्लान (वारंटी का हिस्सा नहीं):**"),
                    ("hi-Latn", "**Is product ke liye alag, optional paid plan (warranty ka hissa nahi):**"),
                    ("es", "**Plan opcional de pago para este producto (no forma parte de la garantía):**"),
                    ("fr", "**Formule payante facultative pour ce produit (ne fait pas partie de la garantie) :**")):
    T.setdefault(_lang, {})["plan_option"] = _txt

# out-of-scope questions (not about the store, its products or electronics support): a clear guardrail, never a ticket
for _lang, _txt in (
        ("en", "I'm Volt Support's assistant for consumer electronics, so I can't help with that. I can help with "
               "orders, returns and refunds, payments and EMI, warranty and Volt Care+, our products, and fixing "
               "device problems - what would you like to know?"),
        ("hi", "मैं Volt Support का कंज़्यूमर इलेक्ट्रॉनिक्स असिस्टेंट हूँ, इसलिए इसमें मदद नहीं कर सकता। मैं ऑर्डर, रिटर्न और "
               "रिफंड, पेमेंट और EMI, वारंटी और Volt Care+, हमारे प्रोडक्ट्स और डिवाइस की समस्याओं में मदद कर सकता हूँ - "
               "आप क्या जानना चाहेंगे?"),
        ("hi-Latn", "Main Volt Support ka consumer electronics assistant hoon, isliye isme madad nahi kar sakta. Main "
                    "orders, return aur refund, payment aur EMI, warranty aur Volt Care+, hamare products aur device "
                    "problems mein madad kar sakta hoon - aap kya jaanna chahenge?"),
        ("es", "Soy el asistente de Volt Support para electrónica de consumo, así que no puedo ayudar con eso. Puedo "
               "ayudarle con pedidos, devoluciones y reembolsos, pagos y plazos, garantía y Volt Care+, nuestros "
               "productos y problemas con sus dispositivos. ¿Qué le gustaría saber?"),
        ("fr", "Je suis l'assistant de Volt Support pour l'électronique grand public, je ne peux donc pas vous aider "
               "sur ce sujet. Je peux vous aider pour les commandes, retours et remboursements, paiements, garantie "
               "et Volt Care+, nos produits et les problèmes d'appareils. Que souhaitez-vous savoir ?")):
    T.setdefault(_lang, {})["off_topic"] = _txt

# turn policy replies (conversation_policy.py): natural, no apology, no ticket, always a way back to support
_POLICY = {
    "en": {"off_topic": "I'm here to help with Volt products and services, so I can't help with that question. "
                        "Do you have a question about an order, a product, a refund or a technical issue?",
           "abusive_redirect": "I'm here to help with Volt products and services. If you have a question about an "
                               "order, a product, a refund or a technical issue, tell me and I'll help right away.",
           "small_talk": "I'm Volt's support assistant and I'm here to help. I can help with orders, products, "
                         "returns and refunds, warranty and fixing device problems. What can I help you with?"},
    "hi": {"off_topic": "मैं Volt के प्रोडक्ट्स और सेवाओं में मदद के लिए हूँ, इसलिए इस सवाल में मदद नहीं कर सकता। "
                        "क्या आपका कोई सवाल ऑर्डर, प्रोडक्ट, रिफंड या किसी तकनीकी समस्या के बारे में है?",
           "abusive_redirect": "मैं Volt के प्रोडक्ट्स और सेवाओं में मदद के लिए हूँ। अगर आपका कोई सवाल ऑर्डर, प्रोडक्ट, "
                               "रिफंड या तकनीकी समस्या के बारे में है, तो बताइए, मैं तुरंत मदद करूँगा।",
           "small_talk": "मैं Volt का सपोर्ट असिस्टेंट हूँ और मदद के लिए यहाँ हूँ। मैं ऑर्डर, प्रोडक्ट, रिटर्न और रिफंड, "
                         "वारंटी और डिवाइस की समस्याओं में मदद कर सकता हूँ। बताइए, मैं क्या मदद करूँ?"},
    "hi-Latn": {"off_topic": "Main Volt ke products aur services mein madad ke liye hoon, isliye is sawaal mein madad "
                             "nahi kar sakta. Kya aapka koi sawaal order, product, refund ya technical problem ke baare mein hai?",
                "abusive_redirect": "Main Volt ke products aur services mein madad ke liye hoon. Agar aapka koi sawaal order, "
                                    "product, refund ya technical problem ke baare mein hai, to bataiye, main turant madad karunga.",
                "small_talk": "Main Volt ka support assistant hoon aur madad ke liye yahan hoon. Main orders, products, "
                              "return aur refund, warranty aur device problems mein madad kar sakta hoon. Bataiye, kya madad karoon?"},
    "es": {"off_topic": "Estoy aquí para ayudar con los productos y servicios de Volt, así que no puedo ayudar con esa "
                        "pregunta. ¿Tiene alguna pregunta sobre un pedido, un producto, un reembolso o un problema técnico?",
           "abusive_redirect": "Estoy aquí para ayudar con los productos y servicios de Volt. Si tiene una pregunta sobre "
                               "un pedido, un producto, un reembolso o un problema técnico, dígamela y le ayudo enseguida.",
           "small_talk": "Soy el asistente de soporte de Volt y estoy aquí para ayudar con pedidos, productos, "
                         "devoluciones y reembolsos, garantía y problemas con dispositivos. ¿En qué le puedo ayudar?"},
    "fr": {"off_topic": "Je suis là pour vous aider avec les produits et services Volt, je ne peux donc pas répondre à "
                        "cette question. Avez-vous une question sur une commande, un produit, un remboursement ou un problème technique ?",
           "abusive_redirect": "Je suis là pour vous aider avec les produits et services Volt. Si vous avez une question "
                               "sur une commande, un produit, un remboursement ou un problème technique, dites-le-moi et je vous aide tout de suite.",
           "small_talk": "Je suis l'assistant d'assistance de Volt et je suis là pour vous aider : commandes, produits, "
                         "retours et remboursements, garantie et problèmes d'appareils. Que puis-je faire pour vous ?"},
}
_PART = {"en": "The other part of your message isn't about Volt products or services, so I can't help with that question.",
         "hi": "आपके संदेश का दूसरा हिस्सा Volt के प्रोडक्ट्स या सेवाओं के बारे में नहीं है, इसलिए उस सवाल में मदद नहीं कर सकता।",
         "hi-Latn": "Aapke message ka doosra hissa Volt ke products ya services ke baare mein nahi hai, isliye us sawaal mein madad nahi kar sakta.",
         "es": "La otra parte de su mensaje no trata sobre productos o servicios de Volt, así que no puedo ayudar con esa pregunta.",
         "fr": "L'autre partie de votre message ne concerne pas les produits ou services Volt, je ne peux donc pas répondre à cette question."}
_DOMAIN_GAP = {
    "en": "That's an electronics question, but our product documents don't cover it, so I won't guess. I can help "
          "with our products' features, setup and troubleshooting, orders, returns and warranty. Shall I connect "
          "you with a support agent?",
    "hi": "यह इलेक्ट्रॉनिक्स से जुड़ा सवाल है, लेकिन हमारे प्रोडक्ट दस्तावेज़ों में इसका जवाब नहीं है, इसलिए मैं अनुमान नहीं "
          "लगाऊँगा। मैं प्रोडक्ट फ़ीचर, सेटअप, ट्रबलशूटिंग, ऑर्डर, रिटर्न और वारंटी में मदद कर सकता हूँ। क्या मैं आपको सपोर्ट एजेंट से जोड़ूँ?",
    "hi-Latn": "Yeh electronics ka sawaal hai, lekin hamare product documents mein iska jawaab nahi hai, isliye main "
               "guess nahi karunga. Main product features, setup, troubleshooting, orders, returns aur warranty mein "
               "madad kar sakta hoon. Kya main aapko support agent se jod doon?",
    "es": "Es una pregunta de electrónica, pero nuestros documentos de productos no la cubren, así que no voy a "
          "adivinar. Puedo ayudar con funciones, configuración y solución de problemas, pedidos, devoluciones y "
          "garantía. ¿Le conecto con un agente de soporte?",
    "fr": "C'est une question d'électronique, mais nos documents produits ne la couvrent pas, je ne vais donc pas "
          "deviner. Je peux aider pour les fonctions, l'installation et le dépannage, les commandes, les retours et "
          "la garantie. Voulez-vous que je vous mette en relation avec un agent ?"}
for _lang, _txt in _DOMAIN_GAP.items():
    _POLICY.setdefault(_lang, {})["no_evidence_domain"] = _txt
for _lang, _txt in _PART.items():
    _POLICY.setdefault(_lang, {})["off_topic_part"] = _txt
for _lang, _keys in _POLICY.items():
    T.setdefault(_lang, {}).update(_keys)
