from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

try:
    import shap
    HAS_SHAP = True
except ImportError:
    shap = None
    HAS_SHAP = False

app = FastAPI(title="Student Complaint Priority API with SHAP")

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "stud_complaints_nb_pipeline.pkl"
LEGACY_MODEL_PATH = BASE_DIR / "stud_complaints_model.pkl"
PRIORITY_GUIDE_PATH = BASE_DIR / "stud_complaints_dataset_balanced.csv"

if MODEL_PATH.exists():
    model = joblib.load(MODEL_PATH)
elif LEGACY_MODEL_PATH.exists():
    model = joblib.load(LEGACY_MODEL_PATH)
else:
    raise FileNotFoundError(
        f"Model file not found at '{MODEL_PATH}'. "
        "Please ensure your saved model file is in the project directory."
    )

STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has",
    "have", "he", "her", "his", "i", "in", "is", "it", "its", "me", "my",
    "of", "on", "or", "our", "she", "that", "the", "their", "them", "there",
    "they", "this", "to", "was", "were", "will", "with", "you", "your",
}

PRIORITY_RANK = {"Urgent": 4, "High": 3, "Medium": 2, "Low": 1}
RANK_TO_PRIORITY = {4: "Urgent", 3: "High", 2: "Medium", 1: "Low"}

# Fallback title -> priority map in case Student_Complaints_Priorities.xlsx is not present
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


def load_priority_lookups(guide_path: Path = PRIORITY_GUIDE_PATH):
    """Load (category, title) and title-only priority lookups from Excel guide."""
    cat_title_map: dict[tuple[str, str], str] = {}
    title_only_map: dict[str, str] = dict(FALLBACK_TITLE_PRIORITIES)

    if guide_path.exists() and guide_path.suffix.lower() in {".xlsx", ".xls"}:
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


def _is_meaningful_term(term: str) -> bool:
    """Exclude pure stop-word tokens/bigrams so explanations focus on topic terms."""
    parts = [p for p in str(term).lower().split() if p]
    if not parts:
        return False
    return any(p not in STOP_WORDS for p in parts)


def build_priority_reason(
    predicted_priority: str,
    shap_contributions: dict,
    text: str,
    title_breakdown: list[dict[str, str]],
    highest_title_priority: str,
) -> str:
    """Create a plain-language priority reason including multi-title context."""
    meaningful_positive = [
        f"'{term}'"
        for term, val in shap_contributions.items()
        if float(val) > 0 and _is_meaningful_term(str(term))
    ]
    meaningful_any = [
        f"'{term}'"
        for term in shap_contributions.keys()
        if _is_meaningful_term(str(term))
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
            f"because of terms like {terms_text} in the complaint."
        )
    elif text.strip():
        base_reason = (
            f"The model made the {predicted_priority} priority prediction "
            f"because of the wording in the complaint."
        )
    else:
        base_reason = (
            f"The model made the {predicted_priority} priority prediction "
            f"because of the complaint details."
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


def _extract_linear_or_nb_weights(classifier, classes: list[str], pred_idx: int):
    """Fallback weight extractor for MultinomialNB and linear classifiers."""
    if hasattr(classifier, "feature_log_prob_"):
        log_probs = np.asarray(classifier.feature_log_prob_, dtype=float)
        if log_probs.ndim == 2 and pred_idx < log_probs.shape[0]:
            if log_probs.shape[0] > 1:
                other_mask = [i for i in range(log_probs.shape[0]) if i != pred_idx]
                return log_probs[pred_idx] - log_probs[other_mask].mean(axis=0)
            return log_probs[pred_idx]

    if hasattr(classifier, "coef_"):
        coef = np.asarray(classifier.coef_, dtype=float)
        if coef.ndim == 1:
            return coef if pred_idx == 1 else -coef
        if coef.shape[0] == 1 and len(classes) == 2:
            return coef[0] if pred_idx == 1 else -coef[0]
        if pred_idx < coef.shape[0]:
            return coef[pred_idx]

    return None


def compute_shap_explanation(
    pipeline,
    text: str,
    predicted_priority: str,
    title_breakdown: list[dict[str, str]],
    highest_title_priority: str,
    top_n: int = 6,
):
    """
    Compute SHAP values for the predicted class on active TF-IDF features
    and return both structured token contributions and a plain-English reason.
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

    contributions_1d = None

    if HAS_SHAP and (hasattr(classifier, "coef_") or hasattr(classifier, "feature_log_prob_")):
        try:
            background = np.zeros((1, x_dense.shape[1]), dtype=float)
            if hasattr(classifier, "coef_"):
                explainer = shap.LinearExplainer(
                    (np.asarray(classifier.coef_, dtype=float), getattr(classifier, "intercept_", 0.0)),
                    background,
                )
                sv = explainer.shap_values(x_dense)
                if isinstance(sv, list):
                    contributions_1d = np.asarray(sv[pred_idx], dtype=float)[0]
                else:
                    arr = np.asarray(sv, dtype=float)
                    contributions_1d = arr[0, :, pred_idx] if arr.ndim == 3 else arr[0]
            else:
                log_probs = np.asarray(classifier.feature_log_prob_, dtype=float)
                prior = np.asarray(
                    getattr(classifier, "class_log_prior_", np.zeros(len(classes))),
                    dtype=float,
                )
                explainer = shap.LinearExplainer((log_probs, prior), background)
                sv = explainer.shap_values(x_dense)
                arr = np.asarray(sv, dtype=float)
                if isinstance(sv, list):
                    contributions_1d = np.asarray(sv[pred_idx], dtype=float)[0]
                elif arr.ndim == 3:
                    contributions_1d = arr[0, :, pred_idx]
                else:
                    contributions_1d = arr[0]
        except Exception:
            contributions_1d = None

    if contributions_1d is None:
        weights = _extract_linear_or_nb_weights(classifier, classes, pred_idx)
        if weights is not None:
            contributions_1d = x_dense[0] * weights

    if contributions_1d is None:
        return {}, build_priority_reason(
            predicted_priority, {}, text, title_breakdown, highest_title_priority
        )

    contributions_1d = np.asarray(contributions_1d, dtype=float).reshape(-1)
    ranked_indices = active_indices[
        np.argsort(contributions_1d[active_indices])[::-1][:top_n]
    ]

    shap_contributions = {
        str(feature_names[i]): round(float(contributions_1d[i]), 4)
        for i in ranked_indices
    }

    reason = build_priority_reason(
        predicted_priority,
        shap_contributions,
        text,
        title_breakdown,
        highest_title_priority,
    )
    return shap_contributions, reason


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
