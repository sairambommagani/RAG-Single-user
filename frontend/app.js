const API_BASE = "http://localhost:8000";

const form = document.getElementById("query-form");
const statusEl = document.getElementById("status");
const resultsEl = document.getElementById("results");
const bestAnswerText = document.getElementById("best-answer-text");
const candidatesEl = document.getElementById("candidates");
const submitBtn = document.getElementById("submit-btn");

function setStatus(message, isError = false) {
  statusEl.hidden = false;
  statusEl.textContent = message;
  statusEl.className = "status" + (isError ? " status--error" : "");
}

function clearStatus() {
  statusEl.hidden = true;
}

function metricClass(value) {
  return value >= 0.6 ? "metric__value--high" : "metric__value--low";
}

function renderResults(data) {
  bestAnswerText.textContent = data.best_answer;

  candidatesEl.innerHTML = "";
  data.qa_pairs.forEach((qa) => {
    const isBest = qa.answer === data.best_answer;
    const card = document.createElement("div");
    card.className = "candidate" + (isBest ? " candidate--best" : "");

    const faithfulness = qa.faithfulness ?? 0;
    const relevance = qa.relevance_score ?? 0;

    card.innerHTML = `
      <p class="candidate__question">${qa.question}</p>
      <p class="candidate__answer">${qa.answer}</p>
      <div class="candidate__meta">
        <span class="metric">Faithfulness <span class="metric__value ${metricClass(faithfulness)}">${faithfulness.toFixed(3)}</span></span>
        <span class="metric">Relevance <span class="metric__value">${relevance.toFixed(3)}</span></span>
        ${isBest ? '<span class="metric">&#9733; Selected</span>' : ""}
      </div>
    `;
    candidatesEl.appendChild(card);
  });

  resultsEl.hidden = false;
}

form.addEventListener("submit", async (e) => {
  e.preventDefault();
  const userId = document.getElementById("user-id").value.trim();
  const question = document.getElementById("question").value.trim();
  if (!userId || !question) return;

  submitBtn.disabled = true;
  resultsEl.hidden = true;
  setStatus("Running multi-query retrieval… this can take a few seconds.");

  try {
    const res = await fetch(`${API_BASE}/query`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ user_id: userId, question: question }),
    });

    if (!res.ok) {
      const errBody = await res.json().catch(() => ({}));
      throw new Error(errBody.detail || `Request failed (${res.status})`);
    }

    const data = await res.json();
    clearStatus();
    renderResults(data);
  } catch (err) {
    setStatus(`Error: ${err.message}`, true);
  } finally {
    submitBtn.disabled = false;
  }
});
