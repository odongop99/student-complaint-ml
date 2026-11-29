import os
import joblib
import numpy as np
import pandas as pd
import shap
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

app = FastAPI(title="Student Complaint Priority API with SHAP")

MODEL_PATH = "stud_complaints_model.pkl"
PRIORITY_GUIDE_PATH = "Student_Complaints_Priorities.xlsx"


def resolve_dataset_path() -> str:
    """Resolve the complaint dataset path, checking stud_complaints.csv first."""
    candidates = [
        "stud_complaints.csv",
        "stud_complaints.cvs",
        "stud_complaints_dataset.csv",
        "Stud_Complaints_dataset.csv",
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    return "stud_complaints.csv"


DATASET_PATH = resolve_dataset_path()

if os.path.exists(MODEL_PATH):
    model = joblib.load(MODEL_PATH)
else:
    raise FileNotFoundError(
        f"Model file not found at '{MODEL_PATH}'. "
        "Please ensure your saved model file is in the correct directory."
    )

STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "but", "by",
    "for", "from", "had", "has", "have", "he", "her", "hers", "him", "his",
    "i", "if", "in", "into", "is", "it", "its", "me", "my", "of", "off",
    "on", "or", "our", "ours", "out", "over", "she", "so", "than", "that",
    "the", "their", "theirs", "them", "then", "there", "they", "this", "to",
    "too", "up", "very", "was", "we", "were", "what", "when", "where",
    "which", "who", "whom", "why", "will", "with", "you", "your", "yours",
}

NEGATIONS = {
    "not", "no", "never", "neither", "nor", "cannot", "can't",
    "don't", "doesn't", "didn't", "won't", "wouldn't", "shouldn't",
}

PRIORITY_RANK = {"Urgent": 4, "High": 3, "Medium": 2, "Low": 1}
RANK_TO_PRIORITY = {4: "Urgent", 3: "High", 2: "Medium", 1: "Low"}

# Fallback title -> priority map if Excel guide or CSV is not present
FALLBACK_TITLE_PRIORITIES = {
    "tuition charges": "High",
    "fee surcharges": "Medium",
    "refund issues": "High",
    "bursary issues": "High",
    "payment disputes": "High",
    "financial aid": "High",
    "graduation fees": "Medium",
    "financial clearance": "High",
    "fee transparency": "Medium",
    "payment tracking": "Medium",
    "outdated books": "Medium",
    "journal access": "Medium",
    "internet problems": "Medium",
    "digital catalog": "Low",
    "missing papers": "Medium",
    "restrictive rules": "Low",
    "database access": "Medium",
    "book reservations": "Low",
    "research archives": "Low",
    "disability access": "High",
    "administrative delays": "Medium",
    "internet connectivity": "High",
    "id replacement": "Medium",
    "campus accessibility": "High",
    "poor lighting": "High",
    "unanswered emails": "Medium",
    "complaint handling": "Medium",
    "transcript delays": "High",
    "missing records": "High",
    "security response": "Urgent",
    "laboratory equipment": "High",
    "lecturer absence": "High",
    "outdated materials": "Medium",
    "missing handouts": "Medium",
    "overcrowded halls": "Medium",
    "assignment feedback": "Medium",
    "tutorial sessions": "Medium",
    "timetable conflicts": "High",
    "online materials": "Medium",
    "academic support": "Medium",
    "missing marks": "Urgent",
    "lost scripts": "Urgent",
    "delayed results": "High",
    "incorrect marks": "High",
    "excessive fees": "Medium",
    "deferment policies": "Medium",
    "grade appeals": "High",
    "unfair accusations": "High",
    "exam accommodations": "High",
    "result errors": "High",
    "ambulance services": "Urgent",
    "mental health": "Urgent",
    "harassment policy": "Urgent",
    "fire preparedness": "Urgent",
    "hospital referrals": "Urgent",
    "substance support": "Urgent",
    "peer support": "Medium",
    "suicide prevention": "Urgent",
    "health education": "Low",
    "campus safety": "Urgent",
    "discrimination policy": "High",
    "grievance resolution": "High",
    "staff harassment": "Urgent",
    "student rights": "High",
    "leader intimidation": "High",
    "expression restrictions": "Medium",
    "independent ombudsman": "Medium",
    "inclusive policies": "Medium",
    "cultural sensitivity": "Low",
    "unfair treatment": "High",
    "missing names": "High",
    "clearance delays": "High",
    "blocked clearance": "High",
    "duplicate certificates": "Low",
    "records office": "Medium",
    "record discrepancies": "High",
    "certificate delays": "High",
    "incorrect records": "High",
    "records disputes": "High",
}


def load_priority_lookups(
    guide_path: str = PRIORITY_GUIDE_PATH,
    dataset_path: str = DATASET_PATH,
):
    """Load (category, title) and title-only priority lookups from dataset and Excel guide."""
    cat_title_map: dict[tuple[str, str], str] = {}
    title_only_map: dict[str, str] = dict(FALLBACK_TITLE_PRIORITIES)

    if os.path.exists(dataset_path):
        try:
            df_data = pd.read_csv(dataset_path)
            for _, row in df_data.iterrows():
                cat = str(row.get("category", "")).strip().lower()
                title = str(row.get("title", "")).strip().lower()
                prio = str(row.get("priority", "")).strip()
                if prio in PRIORITY_RANK and title:
                    title_only_map[title] = prio
                    if cat:
                        cat_title_map[(cat, title)] = prio
        except Exception:
            pass

    if os.path.exists(guide_path) and guide_path.lower().endswith((".xlsx", ".xls")):
        try:
            df_guide = pd.read_excel(guide_path, sheet_name="Complaints")
            for _, row in df_guide.iterrows():
                cat = str(row.get("Category", "")).strip().lower()
                title = str(row.get("Complaint Title", "")).strip().lower()
                prio = str(row.get("Priority", "")).strip()
                if prio in PRIORITY_RANK and title:
                    title_only_map[title] = prio
                    if cat:
                        cat_title_map[(cat, title)] = prio
        except Exception:
            pass

    return cat_title_map, title_only_map


CAT_TITLE_PRIORITIES, TITLE_ONLY_PRIORITIES = load_priority_lookups()


def parse_titles(title_str: str) -> list[str]:
    """Split comma-separated complaint titles and strip whitespace."""
    return [t.strip() for t in str(title_str or "").split(",") if t.strip()]


def resolve_highest_priority(
    titles: list[str],
    category: str | None = None,
    default: str = "Medium",
) -> tuple[str, list[dict[str, str]]]:
    """
    Resolve the highest-severity priority across multiple titles
    using the rule: Urgent > High > Medium > Low.
    """
    if not titles:
        return default, []

    cat_key = str(category or "").strip().lower()
    highest_rank = PRIORITY_RANK.get(default, 2)
    breakdown: list[dict[str, str]] = []

    for t in titles:
        t_key = t.lower()
        prio = (
            (CAT_TITLE_PRIORITIES.get((cat_key, t_key)) if cat_key else None)
            or TITLE_ONLY_PRIORITIES.get(t_key)
            or default
        )
        if prio not in PRIORITY_RANK:
            prio = default

        rank = PRIORITY_RANK[prio]
        if rank > highest_rank:
            highest_rank = rank

        breakdown.append({"title": t, "priority": prio})

    return RANK_TO_PRIORITY[highest_rank], breakdown


def build_model_input_text(titles: list[str], description: str) -> str:
    """Normalize multi-title phrases cleanly before passing to TF-IDF."""
    title_part = " | ".join(titles)
    desc_part = str(description or "").strip()
    return f"{title_part} {desc_part}".strip()


def _is_informative_term(term: str) -> bool:
    """Return True if a token or n-gram contains useful domain/negation words."""
    normalized = " ".join(str(term or "").strip().lower().split())
    if not normalized:
        return False

    tokens = normalized.split()
    has_negation = any(tok in NEGATIONS for tok in tokens)
    content_tokens = [
        tok for tok in tokens
        if tok not in STOP_WORDS and tok not in NEGATIONS and len(tok) > 1
    ]

    if len(tokens) == 1 and tokens[0] in STOP_WORDS:
        return False
    if not content_tokens and not has_negation:
        return False

    return True


class ComplaintRequest(BaseModel):
    stud_number: str
    title: str
    description: str = ""
    category: str | None = None


def _split_pipeline(pipeline):
    """Extract vectorizer and final estimator from a scikit-learn Pipeline."""
    if not hasattr(pipeline, "named_steps"):
        return None, pipeline

    vectorizer = None
    classifier = None
    for _, step in pipeline.named_steps.items():
        if hasattr(step, "transform") and hasattr(step, "get_feature_names_out"):
            vectorizer = step
        if hasattr(step, "predict"):
            classifier = step
    return vectorizer, classifier


def build_priority_reason(
    predicted_priority: str,
    shap_contributions: dict,
    text: str,
    title_breakdown: list[dict[str, str]],
    highest_title_priority: str,
) -> str:
    """Create a plain-language priority reason using meaningful terms and title context."""
    meaningful_positive = [
        f"'{term}'"
        for term, val in shap_contributions.items()
        if float(val) > 0 and _is_informative_term(str(term))
    ]

    meaningful_any = [
        f"'{term}'"
        for term in shap_contributions.keys()
        if _is_informative_term(str(term))
    ]

    if meaningful_positive:
        terms_text = ", ".join(meaningful_positive[:3])
        base_reason = (
            f"The model made the {predicted_priority} priority prediction "
            f"because of terms like {terms_text} in the complaint."
        )
    elif meaningful_any:
        terms_text = ", ".join(meaningful_any[:3])
        base_reason = (
            f"The model made the {predicted_priority} priority prediction "
            f"in connection with terms like {terms_text} in the complaint."
        )
    elif text.strip():
        base_reason = (
            f"The model made the {predicted_priority} priority prediction "
            f"based on the complaint title and overall wording."
        )
    else:
        base_reason = (
            f"The model made the {predicted_priority} priority prediction "
            f"based on the complaint details."
        )

    if len(title_breakdown) > 1:
        titles_summary = ", ".join(
            f"{item['title']} ({item['priority']})" for item in title_breakdown
        )
        return (
            f"{base_reason} Multiple titles were selected ({titles_summary}), "
            f"with highest guide severity '{highest_title_priority}'."
        )

    return base_reason


def compute_shap_explanation(
    pipeline,
    text: str,
    predicted_priority: str,
    title_breakdown: list[dict[str, str]],
    highest_title_priority: str,
    top_n: int = 6,
):
    """
    Compute SHAP values for the predicted class on active TF-IDF features,
    prioritize informative terms/bigrams, and return contributions + reason.
    """
    vectorizer, classifier = _split_pipeline(pipeline)
    if not text.strip() or vectorizer is None or classifier is None:
        return {}, build_priority_reason(
            predicted_priority, {}, text, title_breakdown, highest_title_priority
        )

    x_tfidf = vectorizer.transform([text])
    x_dense = x_tfidf.toarray()
    active_indices = np.flatnonzero(x_dense[0])

    if active_indices.size == 0:
        return {}, build_priority_reason(
            predicted_priority, {}, text, title_breakdown, highest_title_priority
        )

    feature_names = vectorizer.get_feature_names_out()
    classes = list(getattr(classifier, "classes_", [predicted_priority]))
    pred_idx = classes.index(predicted_priority) if predicted_priority in classes else 0

    shap_values_1d = None

    if hasattr(classifier, "coef_"):
        background = np.zeros((1, x_dense.shape[1]), dtype=float)
        explainer = shap.LinearExplainer(
            (classifier.coef_, getattr(classifier, "intercept_", 0.0)),
            background,
        )
        sv = explainer.shap_values(x_dense)
        if isinstance(sv, list):
            shap_values_1d = np.asarray(sv[pred_idx])[0]
        else:
            arr = np.asarray(sv)
            shap_values_1d = arr[0, :, pred_idx] if arr.ndim == 3 else arr[0]
    elif hasattr(classifier, "feature_log_prob_"):
        log_probs = classifier.feature_log_prob_
        prior = getattr(classifier, "class_log_prior_", np.zeros(len(classes)))
        background = np.zeros((1, x_dense.shape[1]), dtype=float)
        explainer = shap.LinearExplainer((log_probs, prior), background)
        sv = explainer.shap_values(x_dense)
        arr = np.asarray(sv)
        if isinstance(sv, list):
            shap_values_1d = np.asarray(sv[pred_idx])[0]
        elif arr.ndim == 3:
            shap_values_1d = arr[0, :, pred_idx]
        else:
            shap_values_1d = arr[0]

    if shap_values_1d is None:
        return {}, build_priority_reason(
            predicted_priority, {}, text, title_breakdown, highest_title_priority
        )

    sorted_indices = active_indices[np.argsort(shap_values_1d[active_indices])[::-1]]

    informative_indices = [
        int(i) for i in sorted_indices if _is_informative_term(str(feature_names[i]))
    ]
    selected_indices = informative_indices[:top_n]

    if len(selected_indices) < top_n:
        for i in sorted_indices:
            idx_int = int(i)
            if idx_int not in selected_indices:
                selected_indices.append(idx_int)
            if len(selected_indices) >= top_n:
                break

    shap_contributions = {
        str(feature_names[i]): round(float(shap_values_1d[i]), 4)
        for i in selected_indices
    }

    reason = build_priority_reason(
        predicted_priority,
        shap_contributions,
        text,
        title_breakdown,
        highest_title_priority,
    )
    return shap_contributions, reason


@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "dataset_path": DATASET_PATH,
        "dataset_exists": os.path.exists(DATASET_PATH),
        "model_path": MODEL_PATH,
    }


@app.post("/predict")
def predict_priority(data: ComplaintRequest):
    try:
        titles = parse_titles(data.title)
        highest_title_priority, title_breakdown = resolve_highest_priority(
            titles, category=data.category
        )
        text_input = build_model_input_text(titles, data.description)

        predicted_priority = str(model.predict([text_input])[0])
        shap_contributions, priority_reason = compute_shap_explanation(
            model,
            text_input,
            predicted_priority,
            title_breakdown,
            highest_title_priority,
        )

        return {
            "stud_number": data.stud_number,
            "title": data.title,
            "selected_titles": titles,
            "title_count": len(titles),
            "highest_title_priority": highest_title_priority,
            "title_priorities": title_breakdown,
            "description": data.description,
            "priority": predicted_priority,
            "priority_reason": priority_reason,
            "shap": shap_contributions,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
