// कृषिसहायक frontend — talks to the FastAPI backend on the SAME origin.
//
// The API is served under /api by backend/api.py, and this page is served from
// the same server, so a relative URL is enough (no CORS, no hard-coded host).
// All displayed text comes from the server; this file never invents answers,
// sources, document counts or eligibility outcomes, and it only ever writes
// server/user text with textContent (never innerHTML).

const API_URL = "/api";

// Option lists and limits are loaded from GET /api/options so they are never
// duplicated here. The default is only used until that call returns.
let OPTIONS = null;
let maxQuestionLength = 1000;

// ---------------------------------------------------------------------------
// Element handles
// ---------------------------------------------------------------------------

const questionInput = document.getElementById("question-input");
const questionForm = document.getElementById("question-form");
const answerPanel = document.getElementById("answer-panel");
const answerStatus = document.getElementById("answer-status");
const answerText = document.getElementById("answer-text");
const sources = document.getElementById("sources");
const askSubmitButton = questionForm.querySelector("button[type=submit]");

const cropForm = document.getElementById("crop-form");
const cropSelect = document.getElementById("crop-select");
const stageSelect = document.getElementById("stage-select");
const cropProblem = document.getElementById("crop-problem");
const cropResult = document.getElementById("crop-result");
const cropSubmitButton = cropForm.querySelector("button[type=submit]");

const eligibilityForm = document.getElementById("eligibility-form");
const schemeSelect = document.getElementById("scheme-select");
const customSchemeField = document.getElementById("custom-scheme-field");
const customSchemeInput = document.getElementById("custom-scheme");
const categorySelect = document.getElementById("category-select");
const eligibilityResult = document.getElementById("eligibility-result");
const eligibilitySubmitButton = eligibilityForm.querySelector("button[type=submit]");

const documentCountEl = document.getElementById("document-count");
const documentDetailEl = document.getElementById("document-detail");

const STATUS_LABELS = {
  satisfied: "बहुधा पूर्ण",
  not_satisfied: "बहुधा पूर्ण नाही",
  unverified: "तपासता आले नाही",
};

const BUCKET_TITLES = {
  satisfied: "बहुधा पूर्ण होणाऱ्या अटी",
  not_satisfied: "बहुधा पूर्ण न होणाऱ्या अटी",
  unverified: "तपासता न आलेल्या अटी",
};

// ---------------------------------------------------------------------------
// Navigation
// ---------------------------------------------------------------------------

const views = {
  question: document.getElementById("question-view"),
  crop: document.getElementById("crop-view"),
  eligibility: document.getElementById("eligibility-view"),
  examples: document.getElementById("examples-view"),
  about: document.getElementById("about-view"),
};

function showView(name) {
  Object.keys(views).forEach((key) => {
    const view = views[key];
    if (view) view.classList.toggle("hidden", key !== name);
  });
  document.querySelectorAll(".nav-item").forEach((button) => {
    button.classList.toggle("active", button.dataset.view === name);
  });
  if (name === "question" && questionInput) questionInput.focus({ preventScroll: true });
}

document.querySelectorAll("[data-view]").forEach((button) => {
  button.addEventListener("click", () => showView(button.dataset.view));
});

function chooseQuestion(question, submit = true) {
  questionInput.value = question;
  showView("question");
  questionInput.focus();
  if (submit) {
    questionForm.requestSubmit();
  } else {
    questionInput.scrollIntoView({ behavior: "smooth", block: "center" });
  }
}

document.querySelectorAll("[data-question]").forEach((button) => {
  button.addEventListener("click", () => chooseQuestion(button.dataset.question));
});

// ---------------------------------------------------------------------------
// Small DOM helpers (textContent only)
// ---------------------------------------------------------------------------

function fillSelect(select, values) {
  if (!select) return;
  select.replaceChildren();
  (values || []).forEach((value) => {
    const option = document.createElement("option");
    option.value = value;
    option.textContent = value;
    select.appendChild(option);
  });
}

function paragraph(className, text) {
  const element = document.createElement("p");
  element.className = className;
  element.textContent = text;
  return element;
}

function setBusy(button, busy, label) {
  if (!button) return;
  button.disabled = busy;
  button.textContent = label;
}

function renderSources(container, sourceList) {
  if (!container) return;
  container.replaceChildren();
  if (!Array.isArray(sourceList) || sourceList.length === 0) return;

  const heading = document.createElement("h4");
  heading.textContent = "संदर्भ दस्तऐवज";
  container.appendChild(heading);

  sourceList.forEach((source) => {
    const chip = document.createElement("span");
    chip.className = "source-chip";
    const filename = source.filename || source.document || "दस्तऐवज";
    const page = source.page;
    chip.textContent =
      page === null || page === undefined ? String(filename) : `${filename} • पान ${page}`;
    container.appendChild(chip);
  });
}

// ---------------------------------------------------------------------------
// API calls
// ---------------------------------------------------------------------------

async function apiFetch(path, options = {}) {
  let response;
  try {
    response = await fetch(`${API_URL}${path}`, options);
  } catch (networkError) {
    const error = new Error(
      "सर्व्हरशी संपर्क होऊ शकला नाही. कृपया backend (FastAPI) सुरू आहे का ते तपासा."
    );
    error.status = 0;
    throw error;
  }

  let payload = null;
  try {
    payload = await response.json();
  } catch (parseError) {
    payload = null;
  }

  if (!response.ok) {
    const detail = payload && (payload.detail || payload.message);
    const message =
      typeof detail === "string" && detail.trim()
        ? detail
        : `सर्व्हर त्रुटी (HTTP ${response.status}). कृपया पुन्हा प्रयत्न करा.`;
    const error = new Error(message);
    error.status = response.status;
    throw error;
  }
  return payload;
}

function postJson(path, body) {
  return apiFetch(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
}

function errorText(error) {
  return (error && error.message) || "काहीतरी चूक झाली. कृपया पुन्हा प्रयत्न करा.";
}

// ---------------------------------------------------------------------------
// Question answering
// ---------------------------------------------------------------------------

function resetAnswerPanel() {
  answerPanel.classList.remove("hidden");
  answerPanel.classList.remove("insufficient");
  answerStatus.textContent = "उत्तर तयार होत आहे…";
  answerText.textContent = "";
  sources.replaceChildren();
}

questionForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  const question = questionInput.value.trim();
  if (!question) {
    questionInput.focus();
    return;
  }
  if (question.length > maxQuestionLength) {
    resetAnswerPanel();
    answerPanel.classList.add("insufficient");
    answerStatus.textContent = "प्रश्न खूप मोठा आहे";
    answerText.textContent = `कृपया प्रश्न ${maxQuestionLength} अक्षरांपेक्षा लहान ठेवा.`;
    return;
  }

  resetAnswerPanel();
  setBusy(askSubmitButton, true, "कृपया थांबा…");
  answerPanel.scrollIntoView({ behavior: "smooth", block: "start" });

  try {
    const result = await postJson("/ask", { question });
    if (result.insufficient_evidence) {
      answerPanel.classList.add("insufficient");
      answerStatus.textContent = "पुरेशी माहिती आढळली नाही";
    } else {
      answerStatus.textContent = "उत्तर";
    }
    answerText.textContent = result.answer || "उत्तर उपलब्ध नाही.";
    renderSources(sources, result.sources);
  } catch (error) {
    answerPanel.classList.add("insufficient");
    answerStatus.textContent = "त्रुटी";
    answerText.textContent = errorText(error);
    sources.replaceChildren();
  } finally {
    setBusy(askSubmitButton, false, "प्रश्न पाठवा");
  }
});

// ---------------------------------------------------------------------------
// Crop advisory
// ---------------------------------------------------------------------------

function renderSimpleResult(container, result) {
  container.replaceChildren();
  if (result.insufficient_evidence) {
    container.classList.add("insufficient");
    container.appendChild(paragraph("answer-status", "पुरेशी माहिती आढळली नाही"));
  } else {
    container.classList.remove("insufficient");
    container.appendChild(paragraph("answer-status", "उत्तर"));
  }

  const text = document.createElement("div");
  text.className = "answer-text";
  text.textContent = result.answer || "उत्तर उपलब्ध नाही.";
  container.appendChild(text);

  const sourcesBox = document.createElement("div");
  sourcesBox.className = "sources";
  container.appendChild(sourcesBox);
  renderSources(sourcesBox, result.sources);
}

cropForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (!OPTIONS) return;

  const problem = cropProblem.value.trim();
  if (!problem) {
    cropProblem.focus();
    return;
  }

  cropResult.classList.remove("hidden");
  cropResult.replaceChildren(paragraph("answer-status", "सल्ला तयार होत आहे…"));
  setBusy(cropSubmitButton, true, "कृपया थांबा…");

  try {
    const result = await postJson("/crop-advisory", {
      crop: cropSelect.value,
      growth_stage: stageSelect.value,
      problem,
    });
    renderSimpleResult(cropResult, result);
  } catch (error) {
    cropResult.replaceChildren();
    cropResult.classList.add("insufficient");
    cropResult.appendChild(paragraph("answer-text", errorText(error)));
  } finally {
    setBusy(cropSubmitButton, false, "सल्ला मिळवा");
  }
});

// ---------------------------------------------------------------------------
// Scheme eligibility
// ---------------------------------------------------------------------------

function renderCriterion(key, item) {
  const card = document.createElement("div");
  card.className = "criterion";

  const badge = document.createElement("span");
  badge.className = `status-badge status-${key}`;
  badge.textContent = STATUS_LABELS[key] || key;

  const title = document.createElement("h5");
  title.textContent = item.criterion || "";

  card.appendChild(badge);
  card.appendChild(title);

  if (item.explanation) {
    card.appendChild(paragraph("criterion-explanation", item.explanation));
  }
  if (Array.isArray(item.sources) && item.sources.length) {
    const box = document.createElement("div");
    box.className = "sources";
    renderSources(box, item.sources);
    card.appendChild(box);
  }
  return card;
}

function renderEligibility(container, result) {
  container.replaceChildren();
  container.classList.remove("insufficient");

  container.appendChild(
    paragraph(
      "result-note",
      "ही प्राथमिक माहिती तपासणी आहे, ही अधिकृत पात्रता निश्चिती नाही. ही मंजुरी किंवा कोणत्याही लाभाची हमी नाही. कृपया अधिकृत योजना दस्तऐवज किंवा कार्यालयाकडून खात्री करा."
    )
  );

  if (result.fictional_sources) {
    container.appendChild(
      paragraph(
        "result-note",
        "या तपासणीसाठी वापरलेले दस्तऐवज काल्पनिक नमुने आहेत. हा निकाल फक्त दाखवण्यासाठी आहे, खरी पात्रता माहिती नाही."
      )
    );
  }

  if (result.insufficient_information) {
    container.classList.add("insufficient");
    container.appendChild(
      paragraph("answer-text", result.message || "पुरेशी माहिती आढळली नाही.")
    );
    const sourcesBox = document.createElement("div");
    sourcesBox.className = "sources";
    container.appendChild(sourcesBox);
    renderSources(sourcesBox, result.retrieved_sources);
    return;
  }

  ["satisfied", "not_satisfied", "unverified"].forEach((key) => {
    const items = Array.isArray(result[key]) ? result[key] : [];
    const section = document.createElement("div");
    section.className = "bucket";

    const heading = document.createElement("h4");
    heading.textContent = BUCKET_TITLES[key];
    section.appendChild(heading);

    if (!items.length) {
      section.appendChild(paragraph("result-meta", "या श्रेणीत सध्या काही अटी नाहीत."));
    } else {
      items.forEach((item) => section.appendChild(renderCriterion(key, item)));
    }
    container.appendChild(section);
  });

  container.appendChild(
    paragraph("result-meta", "स्रोत अनुक्रमित दस्तऐवजांमधून घेतले आहेत, भाषा मॉडेलकडून नाही.")
  );
}

function syncCustomScheme() {
  if (!OPTIONS) return;
  const isOther = schemeSelect.value === OPTIONS.other_scheme;
  customSchemeField.classList.toggle("hidden", !isOther);
  if (!isOther) customSchemeInput.value = "";
}

function showEligibilityError(message) {
  eligibilityResult.classList.remove("hidden");
  eligibilityResult.classList.add("insufficient");
  eligibilityResult.replaceChildren(paragraph("answer-text", message));
}

eligibilityForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (!OPTIONS) return;

  let scheme = schemeSelect.value;
  if (scheme === OPTIONS.other_scheme) scheme = customSchemeInput.value.trim();
  if (!scheme) {
    showEligibilityError("कृपया योजनेचे नाव द्या.");
    return;
  }

  const body = {
    scheme,
    state: document.getElementById("state-input").value,
    district: document.getElementById("district-input").value,
    landholding: document.getElementById("landholding-input").value,
    category: categorySelect.value,
    other: document.getElementById("eligibility-other").value,
  };

  eligibilityResult.classList.remove("hidden");
  eligibilityResult.replaceChildren(paragraph("answer-status", "योजनेची माहिती तपासत आहे…"));
  setBusy(eligibilitySubmitButton, true, "कृपया थांबा…");

  try {
    const result = await postJson("/eligibility", body);
    renderEligibility(eligibilityResult, result);
  } catch (error) {
    showEligibilityError(errorText(error));
  } finally {
    setBusy(eligibilitySubmitButton, false, "माहिती तपासा");
  }
});

// ---------------------------------------------------------------------------
// Startup: load real options and library/Ollama status
// ---------------------------------------------------------------------------

async function loadOptions() {
  OPTIONS = await apiFetch("/options");
  fillSelect(cropSelect, OPTIONS.crops);
  fillSelect(stageSelect, OPTIONS.growth_stages);
  fillSelect(schemeSelect, OPTIONS.schemes);
  fillSelect(categorySelect, OPTIONS.farmer_categories);
  if (Number.isInteger(OPTIONS.max_question_length)) {
    maxQuestionLength = OPTIONS.max_question_length;
  }
  schemeSelect.addEventListener("change", syncCustomScheme);
  syncCustomScheme();
}

async function loadHealth() {
  try {
    const health = await apiFetch("/health");
    const library = health.library || {};
    if (library.documents !== null && library.documents !== undefined) {
      documentCountEl.textContent = `${library.documents} शासकीय PDF दस्तऐवज`;
    }
    const details = [];
    if (library.chunks !== null && library.chunks !== undefined) {
      details.push(`${library.chunks} मजकूर भाग`);
    }
    if (library.pages !== null && library.pages !== undefined) {
      details.push(`${library.pages} पाने`);
    }
    if (health.ollama && health.ollama.reachable === false) {
      details.push("भाषा मॉडेल उपलब्ध नाही");
    }
    documentDetailEl.textContent = details.join(" | ");
  } catch (error) {
    documentDetailEl.textContent = "माहिती उपलब्ध नाही";
  }
}

async function startup() {
  try {
    await loadOptions();
  } catch (error) {
    documentDetailEl.textContent = errorText(error);
    [askSubmitButton, cropSubmitButton, eligibilitySubmitButton].forEach((button) => {
      if (button) button.disabled = true;
    });
  }
  loadHealth();
  showView("question");
}

startup();
