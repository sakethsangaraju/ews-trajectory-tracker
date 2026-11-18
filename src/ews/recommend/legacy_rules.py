"""Original label-based rules from Final_Code_EWS, kept as a baseline to
compare the SHAP/counterfactual engine against."""


def recommendation_from_label(label, prob_drift=None):
    if label == "Crisis":
        return ("Immediate intervention: schedule meeting, connect with advisor or counselor.",
                "Student is disengaged early. May need academic and emotional support.")
    if label == "Drift":
        if prob_drift is not None and prob_drift >= 0.7:
            return ("Urgent mid-semester check-in; offer time management tips and study group "
                    "options, consider academic coaching.",
                    "Performance started strong but shows significant decline. Prevent further drop.")
        return ("Mid-semester check-in; offer time management tips and study group options.",
                "Performance started strong but declines. Prevent further drop.")
    return ("Congratulate on consistent performance.",
            "Stable performance. Encourage continued success or leadership roles.")
