"""Health alert logic for the Pakistan AQI Predictor (Ubaid's part).

An alert is NOT a separate prediction: it is the plain-language
translation of a predicted (or current) US AQI number into the
US EPA AQI category and the health advice for that category.
Categories follow the US EPA AQI scale.

Advice is given in English and in Urdu (Urdu script) for everyone,
with separate lines for asthma patients, children and elderly people.
This is general health information, not a medical diagnosis; the app
shows that note next to every alert.
"""

# (lo, hi, category_en, category_ur, colour, advice_en, advice_ur)
_CATEGORIES = [
    (
        0, 50, "Good", "اچھی",
        "green",
        "Air quality is satisfactory. Outdoor activity is safe for everyone.",
        "ہوا کا معیار تسلی بخش ہے۔ باہر کی سرگرمیاں سب کے لیے محفوظ ہیں۔",
    ),
    (
        51, 100, "Moderate", "معتدل",
        "yellow",
        "Air quality is acceptable. Unusually sensitive people should "
        "consider reducing long outdoor exertion.",
        "ہوا کا معیار قابل قبول ہے۔ غیر معمولی حساس افراد طویل بیرونی مشقت کم کرنے پر غور کریں۔",
    ),
    (
        101, 150, "Unhealthy for Sensitive Groups", "حساس افراد کے لیے غیر صحت مند",
        "orange",
        "Sensitive groups (asthma patients, children, elderly) should "
        "reduce long or heavy outdoor activity. Others can go out but "
        "should take it easy.",
        "حساس افراد (دمہ کے مریض، بچے، بزرگ) طویل یا بھاری بیرونی سرگرمی کم کریں۔ دوسرے باہر جا سکتے ہیں لیکن احتیاط سے۔",
    ),
    (
        151, 200, "Unhealthy", "غیر صحت مند",
        "red",
        "Everyone may feel effects. Sensitive groups should avoid long "
        "outdoor activity. Wear a mask (N95/KN95) outside and keep "
        "windows closed.",
        "ہر شخص متاثر ہو سکتا ہے۔ حساس افراد طویل بیرونی سرگرمی سے گریز کریں۔ باہر ماسک (N95/KN95) پہنیں اور کھڑکیاں بند رکھیں۔",
    ),
    (
        201, 300, "Very Unhealthy", "بہت غیر صحت مند",
        "purple",
        "Health alert: everyone should avoid outdoor activity. Sensitive "
        "groups should stay indoors. Wear a mask if you must go out and "
        "keep inhalers/medicines ready.",
        "صحت کی وارننگ: سب کو بیرونی سرگرمی سے گریز کرنا چاہیے۔ حساس افراد گھر کے اندر رہیں۔ باہر جانا ضروری ہو تو ماسک پہنیں اور ان ہیلر/ادویات تیار رکھیں۔",
    ),
    (
        301, 500, "Hazardous", "خطرناک",
        "maroon",
        "Emergency conditions: everyone should stay indoors, keep windows "
        "sealed, and wear a mask if going out is unavoidable. Seek "
        "medical help for breathing difficulty.",
        "ہنگامی صورت حال: سب گھر کے اندر رہیں، کھڑکیاں بند رکھیں، اور باہر جانا ناگزیر ہو تو ماسک پہنیں۔ سانس میں دشواری پر فوری طبی مدد لیں۔",
    ),
]

_SENSITIVE_ADVICE = {
    "asthma": {
        "en": "Asthma patients: keep your inhaler with you, avoid triggers "
              "such as dust and smoke, and follow your doctor's action plan.",
        "ur": "دمہ کے مریض: ان ہیلر اپنے ساتھ رکھیں، دھول اور دھوئیں جیسی چیزوں سے بچیں، اور اپنے ڈاکٹر کے ہدایت نامے پر عمل کریں۔",
    },
    "children": {
        "en": "Children: avoid outdoor games and exercise when the AQI is "
              "above 100; keep school outdoor activity indoors.",
        "ur": "بچے: جب اے کیو آئی 100 سے زیادہ ہو تو باہر کھیل کود اور ورزش سے گریز کریں؛ اسکول کی بیرونی سرگرمیاں اندر رکھیں۔",
    },
    "elderly": {
        "en": "Elderly people: avoid morning walks in poor air, stay "
              "indoors, and keep medicines within reach.",
        "ur": "بزرگ: خراب ہوا میں صبح کی سیر سے گریز کریں، گھر کے اندر رہیں، اور ادویات اپنے پاس رکھیں۔",
    },
}

DISCLAIMER_EN = ("General health information only, not a medical diagnosis. "
                 "Consult a doctor for personal advice.")
DISCLAIMER_UR = ("یہ صرف عمومی صحت کی معلومات ہیں، طبی تشخیص نہیں۔ "
                 "ذاتی مشورے کے لیے ڈاکٹر سے رجوع کریں۔")


def get_alert(aqi):
    """Return the alert dict for a US AQI value (int or float).

    Returns None for a missing value. For AQI above 500 the top
    (Hazardous) category is returned.
    """
    if aqi is None:
        return None
    aqi = int(round(float(aqi)))
    for lo, hi, category_en, category_ur, colour, advice_en, advice_ur in _CATEGORIES:
        if lo <= aqi <= hi:
            return {
                "aqi": aqi,
                "category_en": category_en,
                "category_ur": category_ur,
                "colour": colour,
                "advice_en": advice_en,
                "advice_ur": advice_ur,
                "sensitive_en": {k: v["en"] for k, v in _SENSITIVE_ADVICE.items()},
                "sensitive_ur": {k: v["ur"] for k, v in _SENSITIVE_ADVICE.items()},
                "disclaimer_en": DISCLAIMER_EN,
                "disclaimer_ur": DISCLAIMER_UR,
            }
    # AQI above 500: use the Hazardous category.
    return get_alert(500)


def alert_text(aqi, language="en"):
    """One short alert line in English ('en') or Urdu ('ur')."""
    alert = get_alert(aqi)
    if alert is None:
        return "AQI not available." if language == "en" else "اے کیو آئی دستیاب نہیں۔"
    if language == "ur":
        return (f"اے کیو آئی {alert['aqi']} ہے، ہوا {alert['category_ur']} ہے۔ "
                f"{alert['advice_ur']}")
    return (f"AQI is {alert['aqi']}, air quality is {alert['category_en']}. "
            f"{alert['advice_en']}")


if __name__ == "__main__":
    for value in [35, 85, 125, 175, 240, 350]:
        alert = get_alert(value)
        print(f"AQI {value}: {alert['category_en']} / {alert['category_ur']}")
        print(f"  EN: {alert['advice_en']}")
        print(f"  UR: {alert['advice_ur']}")
        print(f"  Asthma UR: {alert['sensitive_ur']['asthma']}")
