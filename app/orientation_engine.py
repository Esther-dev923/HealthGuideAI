RULES = {
    "Acne": {
        "specialist": "Dermatologist",
        "base_urgency": "Low",
        "symptoms_rules": {
            ("Pain", "Swelling"): {
                "urgency": "Medium",
                "advice": "Possible infected acne. Consult within 48h."
            },
            ("Fever",): {
                "urgency": "High",
                "advice": "Fever with skin condition. Consult immediately."
            },
        },
        "default_advice": "Maintain skincare routine. Schedule dermatology appointment."
    },

    "Eczema": {
        "specialist": "Dermatologist",
        "base_urgency": "Low",
        "symptoms_rules": {
            ("Itching", "Redness"): {
                "urgency": "Medium",
                "advice": "Active eczema flare. Avoid triggers, use prescribed cream."
            },
            ("Fever", "Swelling"): {
                "urgency": "High",
                "advice": "Possible skin infection. Consult immediately."
            },
        },
        "default_advice": "Keep skin moisturized. Avoid irritants."
    },

    "Psoriasis": {
        "specialist": "Dermatologist",
        "base_urgency": "Low",
        "symptoms_rules": {
            ("Itching", "Redness"): {
                "urgency": "Medium",
                "advice": "Psoriasis flare detected. Consider topical treatment."
            },
            ("Pain", "Swelling"): {
                "urgency": "Medium",
                "advice": "Possible psoriatic arthritis. Consult rheumatologist."
            },
            ("Fever",): {
                "urgency": "High",
                "advice": "Erythrodermic psoriasis suspected. Emergency consult."
            },
        },
        "default_advice": "Manage stress and follow prescribed treatment."
    },

    "Melanoma": {
        "specialist": "Oncologist",
        "base_urgency": "High",
        "symptoms_rules": {
            ("Pain",): {
                "urgency": "High",
                "advice": "Painful lesion. Urgent biopsy required."
            },
            ("Swelling", "Redness"): {
                "urgency": "High",
                "advice": "Inflammation around lesion. Immediate consultation."
            },
        },
        "default_advice": "Urgent dermatology consultation required. Do not delay."
    },
}

URGENCY_COLOR = {
    "Low":    "🟢",
    "Medium": "🟡",
    "High":   "🔴",
}

def get_orientation(condition, symptoms):
    """
    condition : str  — ex: "Eczema"
    symptoms  : list — ex: ["Itching", "Redness"]
    """
    if condition not in RULES:
        return {
            "specialist": "General Practitioner",
            "urgency":    "Medium",
            "advice":     "Please consult a doctor for proper diagnosis.",
            "urgency_color": "🟡"
        }

    rule        = RULES[condition]
    specialist  = rule["specialist"]
    urgency     = rule["base_urgency"]
    advice      = rule["default_advice"]

    symptoms_set = set(symptoms)
    for trigger, outcome in rule["symptoms_rules"].items():
        if set(trigger).issubset(symptoms_set):
            urgency = outcome["urgency"]
            advice  = outcome["advice"]
            break

    return {
        "specialist":    specialist,
        "urgency":       urgency,
        "urgency_color": URGENCY_COLOR[urgency],
        "advice":        advice,
    }


if __name__ == "__main__":
    tests = [
        ("Eczema",   ["Itching", "Redness"]),
        ("Melanoma", []),
        ("Acne",     ["Pain", "Fever"]),
        ("Psoriasis",["Itching"]),
    ]

    print("=== TEST MOTEUR D'ORIENTATION ===\n")
    for condition, symptoms in tests:
        result = get_orientation(condition, symptoms)
        print(f"Condition  : {condition}")
        print(f"Symptômes  : {symptoms if symptoms else 'Aucun'}")
        print(f"Spécialiste: {result['specialist']}")
        print(f"Urgence    : {result['urgency_color']} {result['urgency']}")
        print(f"Conseil    : {result['advice']}")
        print("-" * 45)