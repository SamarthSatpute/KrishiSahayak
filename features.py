"""KrishiSahayak - Crop Advisory and Scheme Eligibility logic.

This module holds the logic for the two extra user-facing features:

  * Feature A - Crop Advisory Assistant
  * Feature B - Government Scheme Eligibility Checker

Both features REUSE the existing RAG pipeline in ``rag.py`` (the same embedding
model, ChromaDB collection, Ollama call and source-citation helpers). Nothing is
duplicated here, and there is no second collection or second LLM pipeline.

The web frontend calls these functions through the FastAPI adapter in
``backend/api.py``. Keeping the logic here (and free of any web-framework
import) means it can be tested without a running server, exactly like the rest
of the project.
"""

from __future__ import annotations

import json

import index_documents as idx
import rag

# ---------------------------------------------------------------------------
# Feature A - Crop Advisory Assistant
# ---------------------------------------------------------------------------

CROP_OPTIONS = ["कापूस", "सोयाबीन", "ऊस", "कांदा"]

GROWTH_STAGES = [
    "पेरणीपूर्वी",
    "पेरणी",
    "वाढीचा काळ",
    "फुलोरा / प्रजनन अवस्था",
    "कापणी",
    "माहीत नाही",
]

NOT_SURE = "माहीत नाही"

# Any of these answers means "the farmer is not sure"; the growth stage is then
# left out of the question instead of being guessed.
NOT_SURE_VALUES = {
    "",
    "not sure",
    "unsure",
    "unknown",
    "माहीत नाही",
    "माहित नाही",
    "नाही माहीत",
    "ठाऊक नाही",
}

# Shown in the UI as demonstrations only. Their answers are NOT hard-coded; they
# are answered by the normal RAG pipeline like any other question.
CROP_EXAMPLE_QUESTIONS = [
    "या पिकासाठी पेरणीची योग्य वेळ कोणती?",
    "प्रति हेक्टर किती बीज वापरावे?",
    "पाणी देण्यापूर्वी कोणती काळजी घ्यावी?",
    "पेरणीनंतर कोणत्या गोष्टी तपासाव्यात?",
]


def build_crop_advisory_question(crop: str, growth_stage: str, problem: str) -> str:
    """Build a focused RAG question from the crop, growth stage and problem.

    The crop and growth stage are added as context so retrieval is focused on
    the right part of the documents. An empty problem is rejected so the farmer
    does not accidentally send a context-only question, and a "not sure" growth
    stage is simply omitted.
    """
    problem = (problem or "").strip()
    if not problem:
        raise ValueError("कृपया तुमचा प्रश्न किंवा समस्या थोडक्यात लिहा.")

    parts = [f"पीक: {crop}."]
    if growth_stage and growth_stage.strip().lower() not in NOT_SURE_VALUES:
        parts.append(f"वाढीची अवस्था: {growth_stage}.")
    parts.append(problem)
    return " ".join(parts)


def advise_crop(
    crop: str,
    growth_stage: str,
    problem: str,
    *,
    collection=None,
    model=None,
    **rag_kwargs,
) -> dict:
    """Answer a crop question by calling the existing RAG pipeline.

    Returns exactly the dictionary that :func:`rag.answer_question` returns
    (``question``, ``answer``, ``sources``, ``insufficient_evidence``).
    """
    question = build_crop_advisory_question(crop, growth_stage, problem)
    return rag.answer_question(question, collection=collection, model=model, **rag_kwargs)


# ---------------------------------------------------------------------------
# Feature B - Government Scheme Eligibility Checker
# ---------------------------------------------------------------------------

# The schemes/topics the farmer can pick from in the eligibility tab. These are
# short Marathi descriptions of the real documents in the index; they are only
# used to retrieve the right pages. The checker never invents an official
# scheme name.
SCHEME_OPTIONS = [
    "कापूस व सोयाबीन उत्पादक शेतकऱ्यांसाठी कृती योजना व अनुदान",
    "ऊस उत्पादक शेतकऱ्यांसाठी एफ.आर.पी. व अतिरिक्त ऊस दर",
    "कांदा उत्पादक शेतकऱ्यांसाठी धोरण व उपाययोजना",
    "फळबाग व फुलशेती विकास योजना",
    "राष्ट्रीय अन्न सुरक्षा अभियान",
    "इतर (योजनेचे नाव लिहा)",
]

OTHER_SCHEME = "इतर (योजनेचे नाव लिहा)"

FARMER_CATEGORIES = ["अल्प व अत्यल्प भूधारक", "इतर", "माहीत नाही"]

# Answers that mean "the farmer did not tell us". They are dropped instead of
# being compared, so an unknown value is never treated as satisfied.
_EMPTY_ANSWER_VALUES = {
    "",
    "not sure",
    "unknown",
    "n/a",
    "na",
    "-",
    "prefer not to say",
    "माहीत नाही",
    "माहित नाही",
    "नाही माहीत",
    "ठाऊक नाही",
}

# The eligibility prompt is in Marathi (like the RAG prompt). The JSON keys and
# the status values stay in English because they are a machine-readable schema.
ELIGIBILITY_SYSTEM_PROMPT = (
    "तुम्ही 'कृषिसहायक' आहात. शासकीय योजनेच्या पात्रता अटींशी शेतकऱ्याची माहिती जुळते का "
    "हे समजून सांगण्यास तुम्ही मदत करता.\n"
    "खालील नियम काटेकोरपणे पाळा:\n"
    "1. फक्त दिलेल्या क्रमांकित स्रोत मजकुराचाच वापर करा. बाहेरील माहिती वापरू नका.\n"
    "2. स्रोत मजकुरात स्पष्टपणे लिहिलेल्या पात्रता अटींचाच विचार करा. अटी, रकमा, तारखा व "
    "शर्ती स्वतःहून तयार करू नका.\n"
    "3. प्रत्येक स्पष्ट अटीची तुलना अर्जदाराच्या दिलेल्या माहितीशी करा. अर्जदाराने माहिती "
    "दिली नसल्यास ती पूर्ण झाली आहे असे मानू नका.\n"
    "4. प्रत्येक अटीला नक्की एक स्थिती द्या: 'satisfied', 'not_satisfied' किंवा "
    "'unverified'. स्रोतात अट स्पष्ट नसेल किंवा अर्जदाराचे उत्तर नसेल तर 'unverified' वापरा.\n"
    "5. शेतकरी अधिकृतपणे पात्र, मंजूर, निवडलेला किंवा कोणताही लाभ हमीने मिळणारा आहे असे "
    "कधीही सांगू नका.\n"
    "6. प्रत्येक अटीसाठी तिला आधार देणारे स्रोत क्रमांक द्या (उदा. [1]). फक्त स्रोत "
    "मजकुरात दिसणारे क्रमांक वापरा.\n"
    "7. स्रोत मजकुरात एकही पात्रता अट नसल्यास रिकामी 'criteria' यादी परत करा.\n"
    "फक्त खालील आकाराचा JSON ऑब्जेक्ट परत करा (कंसातील मजकूर मराठीत लिहा):\n"
    '{"criteria": [{"criterion": "text", "status": "satisfied", '
    '"explanation": "short reason", "sources": [1]}], '
    '"note": "optional short note"}'
)

NO_SCHEME_DOCUMENTS_MESSAGE = (
    "पात्रता तपासण्यासाठी पुरेशी माहिती नाही. माहितीकोशात (knowledge base) संबंधित योजनेचे "
    "दस्तऐवज आढळले नाहीत. कृपया अधिकृत योजना दस्तऐवज जोडून पुन्हा अनुक्रमित (index) करा "
    "(README पहा)."
)

NO_CRITERIA_MESSAGE = (
    "पात्रता तपासण्यासाठी पुरेशी माहिती नाही. मिळालेल्या दस्तऐवजांमध्ये या योजनेच्या स्पष्ट "
    "पात्रता अटी दिलेल्या नाहीत. कृपया अधिकृत योजना दस्तऐवज जोडून पुन्हा अनुक्रमित करा."
)

UNREADABLE_ASSESSMENT_MESSAGE = (
    "पात्रता तपासण्यासाठी पुरेशी माहिती नाही. स्वयंचलित तपासणीचे उत्तर विश्वासार्हपणे वाचता "
    "आले नाही, म्हणून कोणताही निकाल दाखवला जात नाही."
)

FICTIONAL_MARKERS = ("fictional", "for testing only", "sample document")


def build_answers(
    state: str = "",
    district: str = "",
    landholding: str = "",
    category: str = "Not sure",
    other: str = "",
) -> dict:
    """Collect the questionnaire fields into a dictionary of known answers.

    Blank fields and "not sure"/unknown style answers are dropped, so the
    checker only compares facts the farmer actually provided.
    """
    raw = {
        "State": state,
        "District": district,
        "Landholding": landholding,
        "Farmer category": category,
        "Other details": other,
    }
    answers: dict = {}
    for key, value in raw.items():
        text = str(value).strip()
        if text.lower() in _EMPTY_ANSWER_VALUES:
            continue
        answers[key] = text
    return answers


def build_eligibility_query(scheme_name: str) -> str:
    """Build the Marathi retrieval query used to find a scheme's criteria."""
    return (
        f"{scheme_name} पात्रता अटी कोण अर्ज करू शकतो जमीन धारण शेतकरी वर्ग "
        "आवश्यक कागदपत्रे अटी शर्ती"
    )


def build_eligibility_user_message(scheme_name: str, answers: dict, retrieved: list[dict]) -> str:
    """Build the user message: scheme, applicant facts and numbered context."""
    if answers:
        answer_lines = "\n".join(f"- {key}: {value}" for key, value in answers.items())
    else:
        answer_lines = "- (अर्जदाराची कोणतीही माहिती दिली नाही)"

    return (
        f"तपासावयाची योजना: {scheme_name}\n\n"
        "अर्जदाराची माहिती (फक्त हीच माहिती माहीत आहे; याशिवाय काहीही गृहीत धरू नका):\n"
        f"{answer_lines}\n\n"
        "स्रोत मजकूर:\n\n"
        f"{rag.build_context(retrieved)}\n\n"
        "वरील स्रोत मजकुरातील प्रत्येक स्पष्ट पात्रता अट तपासा आणि JSON ऑब्जेक्ट परत करा."
    )


def parse_json_object(text: str) -> dict | None:
    """Parse a JSON object from the model reply, tolerating code fences.

    Returns ``None`` when no usable object can be read, so the caller can report
    "insufficient information" instead of guessing.
    """
    if not text or not isinstance(text, str):
        return None

    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`").strip()
        if cleaned.lower().startswith("json"):
            cleaned = cleaned[4:].strip()

    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start == -1 or end == -1 or end <= start:
            return None
        try:
            data = json.loads(cleaned[start : end + 1])
        except json.JSONDecodeError:
            return None

    return data if isinstance(data, dict) else None


def sources_from_numbers(numbers, retrieved: list[dict]) -> list[dict]:
    """Map the model's source numbers to REAL retrieved metadata.

    Numbers that do not match a retrieved chunk are ignored, so citations can
    never point at a source that was not retrieved. Reuses ``rag.build_sources``.
    """
    chosen: list[dict] = []
    seen: set[int] = set()
    for number in numbers or []:
        if isinstance(number, str) and number.strip().isdigit():
            number = int(number.strip())
        if isinstance(number, int) and 1 <= number <= len(retrieved) and number not in seen:
            seen.add(number)
            chosen.append(retrieved[number - 1])
    return rag.build_sources(chosen)


def is_fictional_text(text: str) -> bool:
    """Return True when a chunk looks like a clearly-labelled fictional sample."""
    lowered = (text or "").lower()
    return any(marker in lowered for marker in FICTIONAL_MARKERS)


def any_fictional_sources(retrieved: list[dict]) -> bool:
    """Return True when any retrieved chunk is a fictional sample document."""
    return any(is_fictional_text(item.get("text", "")) for item in retrieved)


def _empty_result(
    scheme_name: str,
    answers: dict,
    message: str,
    retrieved: list[dict],
) -> dict:
    """Build an "insufficient information" eligibility result."""
    return {
        "scheme": scheme_name,
        "answers": dict(answers),
        "satisfied": [],
        "not_satisfied": [],
        "unverified": [],
        "insufficient_information": True,
        "message": message,
        "retrieved_sources": rag.build_sources(retrieved) if retrieved else [],
        "fictional_sources": any_fictional_sources(retrieved) if retrieved else False,
        "preliminary": True,
    }


def build_eligibility_result(
    scheme_name: str,
    answers: dict,
    retrieved: list[dict],
    data: dict,
) -> dict:
    """Turn the model's per-criterion JSON into the structured result.

    Every criterion must be supported by at least one REAL retrieved source.
    Criteria with no valid citation are dropped entirely, so an invented rule
    can never be presented to the farmer.
    """
    buckets: dict[str, list[dict]] = {
        "satisfied": [],
        "not_satisfied": [],
        "unverified": [],
    }

    criteria = data.get("criteria") if isinstance(data, dict) else None
    for raw_item in criteria or []:
        if not isinstance(raw_item, dict):
            continue

        criterion = str(raw_item.get("criterion", "")).strip()
        if not criterion:
            continue

        sources = sources_from_numbers(raw_item.get("sources"), retrieved)
        if not sources:
            # No real source backs this criterion: do not show it at all.
            continue

        status = raw_item.get("status")
        if status not in buckets:
            status = "unverified"

        buckets[status].append(
            {
                "criterion": criterion,
                "explanation": str(raw_item.get("explanation", "")).strip(),
                "sources": sources,
            }
        )

    total = sum(len(items) for items in buckets.values())
    if total == 0:
        return _empty_result(scheme_name, answers, NO_CRITERIA_MESSAGE, retrieved)

    note = data.get("note", "") if isinstance(data, dict) else ""
    return {
        "scheme": scheme_name,
        "answers": dict(answers),
        "satisfied": buckets["satisfied"],
        "not_satisfied": buckets["not_satisfied"],
        "unverified": buckets["unverified"],
        "insufficient_information": False,
        "message": str(note).strip(),
        "retrieved_sources": rag.build_sources(retrieved),
        "fictional_sources": any_fictional_sources(retrieved),
        "preliminary": True,
    }


def assess_eligibility(
    scheme_name: str,
    answers: dict,
    *,
    collection=None,
    model=None,
    top_k: int = rag.DEFAULT_TOP_K,
    chroma_dir=idx.DEFAULT_CHROMA_DIR,
    embedding_model: str | None = None,
    ollama_model: str | None = None,
    timeout: float = rag.DEFAULT_OLLAMA_TIMEOUT,
) -> dict:
    """Check a scheme's eligibility criteria against the farmer's answers.

    Steps:
      1. retrieve the scheme's documents with the existing RAG retrieval,
      2. ask the SAME Ollama model (via ``rag.ask_ollama``) for a
         criterion-by-criterion comparison in JSON,
      3. validate every criterion against the real retrieved sources.

    Never returns an official eligibility verdict. When there is no genuine
    evidence, an "insufficient information" result is returned and no rules are
    invented.
    """
    retrieved = rag.retrieve(
        build_eligibility_query(scheme_name),
        top_k=top_k,
        collection=collection,
        model=model,
        chroma_dir=chroma_dir,
        embedding_model=embedding_model,
    )
    if not retrieved:
        return _empty_result(scheme_name, answers, NO_SCHEME_DOCUMENTS_MESSAGE, retrieved)

    raw_reply = rag.ask_ollama(
        ELIGIBILITY_SYSTEM_PROMPT,
        build_eligibility_user_message(scheme_name, answers, retrieved),
        model_name=ollama_model,
        timeout=timeout,
        json_mode=True,
    )

    data = parse_json_object(raw_reply)
    if data is None:
        return _empty_result(scheme_name, answers, UNREADABLE_ASSESSMENT_MESSAGE, retrieved)

    return build_eligibility_result(scheme_name, answers, retrieved, data)
