document.addEventListener("DOMContentLoaded", () => {
  const form = document.getElementById("prediction-form");
  const predictBtn = document.getElementById("predict-btn");
  const errorBox = document.getElementById("form-error");

  const numericFields = [
    "prior_grade",
    "attendance_rate",
    "assignment_completion",
    "study_hours_per_week",
    "sleep_hours_per_night",
    "extracurricular_hours",
  ];

  const categoricalFields = [
    "tutoring_support",
    "study_environment",
    "internet_access",
  ];

  // Sample presets for instant live demonstration
  const PRESETS = {
    strong: {
      prior_grade: 86,
      attendance_rate: 94,
      assignment_completion: 92,
      study_hours_per_week: 16,
      sleep_hours_per_night: 7.5,
      extracurricular_hours: 4,
      tutoring_support: "Peer Tutoring",
      study_environment: "Quiet",
      internet_access: "Yes",
    },
    borderline: {
      prior_grade: 63,
      attendance_rate: 76,
      assignment_completion: 70,
      study_hours_per_week: 8,
      sleep_hours_per_night: 6.4,
      extracurricular_hours: 6,
      tutoring_support: "No Tutoring",
      study_environment: "Moderate",
      internet_access: "Yes",
    },
    at_risk: {
      prior_grade: 49,
      attendance_rate: 56,
      assignment_completion: 48,
      study_hours_per_week: 3.5,
      sleep_hours_per_night: 5.2,
      extracurricular_hours: 11,
      tutoring_support: "No Tutoring",
      study_environment: "Noisy",
      internet_access: "No",
    },
  };

  // Sync range sliders <-> number inputs <-> value chips
  numericFields.forEach((field) => {
    const rangeEl = document.getElementById(`${field}_range`);
    const numberEl = document.getElementById(field);
    const chipEl = document.getElementById(`val-${field}`);

    if (!rangeEl || !numberEl || !chipEl) return;

    rangeEl.addEventListener("input", () => {
      numberEl.value = rangeEl.value;
      chipEl.textContent = rangeEl.value;
    });

    numberEl.addEventListener("input", () => {
      chipEl.textContent = numberEl.value || "--";
      if (numberEl.value !== "") {
        rangeEl.value = numberEl.value;
      }
    });
  });

  // Preset buttons
  document.querySelectorAll(".preset-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const preset = PRESETS[btn.dataset.preset];
      if (!preset) return;

      numericFields.forEach((field) => {
        const numberEl = document.getElementById(field);
        const rangeEl = document.getElementById(`${field}_range`);
        const chipEl = document.getElementById(`val-${field}`);
        if (numberEl) numberEl.value = preset[field];
        if (rangeEl) rangeEl.value = preset[field];
        if (chipEl) chipEl.textContent = preset[field];
      });

      categoricalFields.forEach((field) => {
        const selectEl = document.getElementById(field);
        if (selectEl) selectEl.value = preset[field];
      });

      runPrediction();
    });
  });

  async function runPrediction() {
    errorBox.hidden = true;
    predictBtn.disabled = true;
    predictBtn.textContent = "Predicting...";

    const payload = {};
    numericFields.forEach((field) => {
      payload[field] = document.getElementById(field).value;
    });
    categoricalFields.forEach((field) => {
      payload[field] = document.getElementById(field).value;
    });

    try {
      const response = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });

      if (response.status === 401) {
        window.location.href = "/login";
        return;
      }

      const data = await response.json();
      if (!response.ok) {
        throw new Error(data.error || "Prediction request failed.");
      }

      renderPrediction(data);
    } catch (err) {
      errorBox.textContent = err.message;
      errorBox.hidden = false;
    } finally {
      predictBtn.disabled = false;
      predictBtn.textContent = "Predict Performance";
    }
  }

  function renderPrediction(data) {
    const badge = document.getElementById("outcome-badge");
    badge.textContent = data.outcome;
    badge.classList.remove("badge-pass", "badge-fail");
    badge.classList.add(data.outcome === "Pass" ? "badge-pass" : "badge-fail");

    document.getElementById("confidence-value").textContent = `${data.confidence}%`;
    document.getElementById("confidence-band").textContent = data.confidence_band;
    document.getElementById("estimated-grade").textContent = `${data.estimated_grade} / 100`;
    document.getElementById("letter-grade").textContent = `Estimated Letter Grade: ${data.letter_grade}`;

    document.getElementById("pass-prob-text").textContent = `${data.pass_probability}%`;
    document.getElementById("fail-prob-text").textContent = `${data.fail_probability}%`;
    document.getElementById("pass-prob-bar").style.width = `${data.pass_probability}%`;

    const quoteBox = document.getElementById("quote-box");
    const quoteText = document.getElementById("motivational-quote");
    if (quoteBox && quoteText && data.motivational_quote) {
      quoteText.textContent = data.motivational_quote;
      quoteBox.classList.remove("quote-celebratory", "quote-encouraging", "quote-supportive");
      quoteBox.classList.add(`quote-${data.quote_tone || "encouraging"}`);
    }

    const insightsList = document.getElementById("insights-list");
    insightsList.innerHTML = "";
    data.insights.forEach((tip) => {
      const li = document.createElement("li");
      li.textContent = tip;
      insightsList.appendChild(li);
    });
  }

  form.addEventListener("submit", (event) => {
    event.preventDefault();
    runPrediction();
  });

  // Trigger initial prediction on page load so the card is immediately populated
  runPrediction();
});
