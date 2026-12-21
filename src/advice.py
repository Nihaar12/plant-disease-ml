"""
advice.py - what the farmer should do after a diagnosis.

Pure text, no machine learning. Three tables:
  * TREATMENT_GUIDE  - general advice for each class (English)
  * CROP_OVERRIDES   - more specific advice for some crop + disease pairs
  * HINDI_OVERRIDES  - the same general advice in Hindi
get_advice() picks the right one.
"""

TREATMENT_GUIDE = {
    "healthy": {
        "summary": "No visible disease symptoms detected on this leaf.",
        "precautions": [
            "Inspect leaves weekly—especially lower foliage and undersides—for early spots or discoloration.",
            "Maintain proper plant spacing for sunlight penetration and airflow.",
            "Use clean, disinfected pruning tools and certified disease-free seeds or saplings.",
        ],
        "measures": [
            "Continue balanced watering at the soil level and avoid wetting leaves late in the evening.",
            "Apply balanced organic compost or recommended NPK fertilization based on soil health.",
            "Keep the field free of weeds that can harbor pests and fungal spores.",
        ],
    },
    "blight": {
        "summary": "Potential blight pattern detected; take prompt steps to protect nearby crops.",
        "precautions": [
            "Avoid overhead sprinkler irrigation; keep foliage as dry as possible.",
            "Do not work in the field when leaves are wet to prevent spreading spores on clothes or tools.",
            "Rotate crops next season (avoid planting the same host family in the same plot).",
        ],
        "measures": [
            "Prune and safely remove heavily infected leaves or plants (burn or bury—do not compost).",
            "Switch to drip or base watering and apply mulch to reduce soil splash onto lower leaves.",
            "Consult your local agricultural extension office or agronomist for approved copper-based or targeted fungicide sprays if spreading.",
        ],
    },
    "leaf_spot": {
        "summary": "Potential leaf spot lesions detected; limit splash and contact spread.",
        "precautions": [
            "Sanitize shears and hands with diluted disinfectant or alcohol between plants.",
            "Clear fallen infected debris from the soil surface immediately after harvest.",
            "Ensure good drainage so water does not pool around plant roots.",
        ],
        "measures": [
            "Remove spotted lower leaves to stop upward progression and improve ventilation.",
            "Avoid excessive nitrogen fertilizer, which produces soft foliage more prone to lesions.",
            "Consider neem oil (for mild early cases) or crop-specific fungicides recommended by a local agronomist.",
        ],
    },
}

CROP_OVERRIDES = {
    ("tomato", "blight"): {
        "summary": "Tomato blight pattern detected (early/late blight risk); act quickly to protect fruit trusses.",
        "precautions": [
            "Stake and prune lower suckers/leaves so foliage stays off wet soil.",
            "Avoid overhead watering—use drip irrigation or base watering early in the morning.",
            "Do not plant tomatoes or potatoes in the same bed next season.",
        ],
        "measures": [
            "Remove heavily spotted or dark-lesioned leaves immediately and bag/burn them off-site.",
            "Apply plastic or straw mulch around the base to block rain-splash spores.",
            "Consult a local KVK/extension agronomist for approved protectant fungicides if lesions spread.",
        ],
    },
    ("potato", "blight"): {
        "summary": "Potato blight pattern detected; protect haulms now to reduce tuber rot risk.",
        "precautions": [
            "Hill soil properly around stems so tubers stay covered and shielded from spores.",
            "Avoid working through dense canopies when leaves are wet from dew or rain.",
        ],
        "measures": [
            "Rogue out severely infected plants and destroy haulm debris away from storage.",
            "Check drainage channels in the ridge-and-furrow layout and verify approved sprays locally.",
        ],
    },
    ("sugarcane", "leaf_spot"): {
        "summary": "Sugarcane leaf spot/rust-like pattern detected; monitor ratoon vigor and trash.",
        "precautions": [
            "Use disease-free seed setts and sanitize cutting knives/implements between clumps.",
            "Maintain balanced trash management and avoid waterlogging in low-lying patches.",
        ],
        "measures": [
            "Remove heavily affected older leaves where feasible and keep bunds weed-free.",
            "Confirm variety-specific nutrition and foliar protection with a sugarcane research/extension officer.",
        ],
    },
}

HINDI_OVERRIDES = {
    "healthy": {
        "summary": "इस पत्ती पर रोग के स्पष्ट लक्षण नहीं दिखे हैं।",
        "precautions": [
            "हर सप्ताह निचली पत्तियों और उनके पीछे के हिस्से की जांच करें।",
            "हवा और धूप के लिए पौधों के बीच उचित दूरी रखें।",
            "साफ, कीटाणुरहित औजार और प्रमाणित बीज/पौध उपयोग करें।",
        ],
        "measures": [
            "जड़ के पास संतुलित सिंचाई करें; शाम को पत्तियों पर पानी न डालें।",
            "मिट्टी के अनुसार संतुलित खाद/कम्पोस्ट दें और खरपतवार हटाएं।",
        ],
    },
    "blight": {
        "summary": "झुलसा (blight) जैसे लक्षण संभावित हैं; पास की फसल बचाने के लिए तुरंत कदम उठाएं।",
        "precautions": [
            "फव्वारा (स्प्रिंकलर) सिंचाई से बचें और पत्तियों को सूखा रखें।",
            "पत्तियां गीली हों तब खेत में काम न करें; अगले मौसम में फसल चक्र अपनाएं।",
        ],
        "measures": [
            "अधिक संक्रमित पत्तियों या पौधों को हटाकर नष्ट करें (कम्पोस्ट न करें)।",
            "ड्रिप/आधार सिंचाई और मल्चिंग अपनाएं; स्थानीय कृषि केंद्र/विशेषज्ञ से दवा की पुष्टि करें।",
        ],
    },
    "leaf_spot": {
        "summary": "पत्ती धब्बा (leaf spot) जैसे लक्षण संभावित हैं; फैलाव रोकें।",
        "precautions": [
            "कटाई के औजारों को हर पौधे के बाद सैनिटाइज़ करें।",
            "गिरे हुए संक्रमित अवशेष हटाएं और जल-निकासी दुरुस्त रखें।",
        ],
        "measures": [
            "निचली दागदार पत्तियां हटाएं और अत्यधिक नाइट्रोजन से बचें।",
            "शुरुआती स्थिति में नीम तेल या विशेषज्ञ द्वारा अनुमोदित उपाय अपनाएं।",
        ],
    },
}


# Used when the predicted class has no entry above (should not normally happen).
FALLBACK_GUIDE = {
    "summary": "Review leaf symptoms with a local agronomy reference.",
    "precautions": [
        "Isolate suspect plants from healthy rows until the issue is confirmed.",
        "Avoid wetting foliage and disinfect tools after touching affected leaves.",
    ],
    "measures": [
        "Capture a closer, well-lit photo of both the upper and lower leaf surfaces.",
        "Share the image with a local agricultural extension worker for accurate diagnosis.",
    ],
}


def get_advice(predicted_class: str, crop: str = "general", lang: str = "en"):
    """
    Returns (advice_to_show, advice_english, advice_hindi).

    English: crop-specific advice if we have it, otherwise the general advice.
    Hindi:   general Hindi advice (falls back to English if missing).
    """
    guide = CROP_OVERRIDES.get((crop, predicted_class)) \
        or TREATMENT_GUIDE.get(predicted_class, FALLBACK_GUIDE)
    advice_en = {key: guide[key] for key in ("summary", "precautions", "measures")}
    advice_hi = HINDI_OVERRIDES.get(predicted_class, advice_en)
    advice_shown = advice_hi if lang == "hi" else advice_en
    return advice_shown, advice_en, advice_hi
