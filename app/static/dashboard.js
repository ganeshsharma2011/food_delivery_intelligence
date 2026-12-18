"use strict";

const $ = (selector) => document.querySelector(selector);
const all = (selector) => [...document.querySelectorAll(selector)];
const views = all(".view");
const menu = $("#menu");
const sidebar = $(".sidebar");

function element(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
}

function showView() {
  const active = views.find((view) => view.id === location.hash.slice(1)) || views[0];
  for (const view of views) view.hidden = view !== active;
  for (const link of all("#navigation a")) {
    if (link.hash === "#" + active.id) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
  sidebar.classList.remove("open");
  menu.setAttribute("aria-expanded", "false");
}

addEventListener("hashchange", () => {
  showView();
  $("#main").focus({preventScroll: true});
  window.scrollTo(0, 0);
});
$(".skip").addEventListener("click", (event) => {
  event.preventDefault();
  $("#main").focus();
});
menu.addEventListener("click", () => {
  menu.setAttribute("aria-expanded", String(sidebar.classList.toggle("open")));
});
showView();

async function request(path, payload) {
  const options = payload === undefined ? {} : {
    method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(payload)
  };
  let response;
  try {
    response = await fetch(path, options);
  } catch {
    throw new Error("The API could not be reached. Check that the local server is running.");
  }
  const result = await response.json().catch(() => null);
  if (response.status === 422) {
    const fields = new Set((Array.isArray(result?.detail) ? result.detail : [])
      .flatMap((error) => error.loc || []).filter((field) => field !== "body"));
    const details = [...fields].map((field) => field.replaceAll("_", " ")).join(", ");
    throw new Error(details ? `Check the following fields: ${details}.` : "Check the required fields and try again.");
  }
  if (!response.ok || !result) throw new Error("The API could not complete this request. Try again.");
  return result;
}

async function health() {
  const status = $("#health");
  const result = await request("/health").catch(() => null);
  const online = result?.status === "ok";
  status.dataset.state = online ? "online" : "offline";
  const label = online ? "API online" : "API unavailable";
  if (status.textContent !== label) status.textContent = label;
}
health();
setInterval(health, 30000);

request("/info").then((info) => {
  $("#model-info").replaceChildren(...[
    ["Delivery ETA", info.eta], ["Cancellation risk", info.cancel_risk]
  ].map(([name, model]) => {
    const row = element("div", undefined, "model-line");
    row.append(element("h3", name), element("small", model ? `${model.model_name} · v${model.model_version}` : "Unavailable"));
    return row;
  }));
}).catch(() => { $("#model-info").textContent = "Model metadata unavailable."; });

const fields = [
  {name: "restaurant_id", label: "Restaurant ID", type: "number", min: 1, step: "1"},
  {name: "order_ts", label: "Order timestamp", maxLength: 19, hint: "YYYY-MM-DD HH:MM[:SS] or DD/MM/YYYY HH:MM[:SS]"},
  {name: "city", label: "City", maxLength: 80, suggestions: ["Bengaluru", "Delhi", "Hyderabad", "Mumbai", "Pune"]},
  {name: "items", label: "Number of items", type: "number", min: 1, step: "1"},
  {name: "order_value_inr", label: "Order value (INR)", type: "number", min: 0, step: "any"},
  {name: "distance_km", label: "Delivery distance (km)", type: "number", min: 0, step: "any"},
  {name: "rider_load", label: "Rider load (assigned orders)", type: "number", min: 0, step: "any"},
  {name: "weather", label: "Weather", options: [["clear", "Clear"], ["rain", "Rain"], ["heavy_rain", "Heavy rain"]]},
  {name: "payment_mode", label: "Payment mode", maxLength: 40, suggestions: ["card", "cod", "upi", "wallet"]},
  {name: "promo_used", label: "Promotion used", options: [["0", "No"], ["1", "Yes"]], numeric: true}
];
const example = {
  restaurant_id: 185, order_ts: "2026-02-11 13:47:00", city: "Pune", items: 4,
  order_value_inr: 805, distance_km: 6.95, rider_load: 3, weather: "clear", payment_mode: "upi", promo_used: 0
};
const endpoints = {eta: "/predict/eta", cancellation: "/predict/cancel-risk"};
const orderForms = {};
const fmt = (value, digits = 2) => Number.isFinite(value) ? value.toFixed(digits) : "Unavailable";
const percent = (value) => Number.isFinite(value) ? `${fmt(value * 100)}%` : "Unavailable";

function orderField(field, kind) {
  const id = `${kind}-${field.name}`;
  const wrapper = element("div");
  const label = element("label", field.label);
  label.htmlFor = id;
  const input = element(field.options ? "select" : "input");
  input.id = id;
  input.name = field.name;
  input.required = true;
  if (field.options) {
    input.append(new Option("Choose an option", ""), ...field.options.map(([value, name]) => new Option(name, value)));
  } else {
    input.type = "text";
    if (field.maxLength) input.maxLength = field.maxLength;
  }
  wrapper.append(label, field.type === "number" ? numberControl(input, field) : input);
  if (field.suggestions) {
    const list = element("datalist");
    list.id = id + "-options";
    input.setAttribute("list", list.id);
    list.append(...field.suggestions.map((value) => new Option(value)));
    wrapper.append(list);
  }
  if (field.hint) {
    const hint = element("p", field.hint, "hint");
    hint.id = id + "-hint";
    input.setAttribute("aria-describedby", hint.id);
    wrapper.append(hint);
  }
  return wrapper;
}

function numberControl(input, field) {
  const control = element("div", undefined, "number-control");
  const integer = field.step === "1";
  input.inputMode = integer ? "numeric" : "decimal";
  input.pattern = integer ? "[0-9]+" : "[0-9]*[.]?[0-9]+";
  input.title = integer ? `Enter a whole number of at least ${field.min}` :
    "Enter a non-negative number, using a period for decimals";
  control.append(input);

  function adjust(direction) {
    const value = input.value && input.validity.patternMismatch === false ? Number(input.value) : field.min;
    input.value = String(Math.max(field.min, value + direction));
  }

  input.addEventListener("keydown", (event) => {
    if (event.key !== "ArrowUp" && event.key !== "ArrowDown") return;
    event.preventDefault();
    adjust(event.key === "ArrowUp" ? 1 : -1);
  });
  for (const [direction, symbol, action] of [[-1, "▼", "Decrease"], [1, "▲", "Increase"]]) {
    const button = element("button", symbol);
    button.type = "button";
    button.setAttribute("aria-label", `${action} ${field.label}`);
    button.addEventListener("click", () => adjust(direction));
    control.append(button);
  }
  return control;
}

function setOrder(form, values) {
  for (const field of fields) form.elements[field.name].value = values[field.name] ?? "";
}

for (const container of all("[data-order]")) {
  const kind = container.dataset.order;
  const other = kind === "eta" ? "cancellation" : "eta";
  const form = element("form");
  form.id = kind + "-form";
  orderForms[kind] = form;
  const grid = element("div", undefined, "form-grid");
  grid.append(...fields.map((field) => orderField(field, kind)));
  const actions = element("div", undefined, "actions");
  const submit = element("button", kind === "eta" ? "Calculate ETA" : "Assess risk", "primary");
  submit.type = "submit";
  const fill = element("button", "Load example", "secondary");
  fill.type = "button";
  fill.addEventListener("click", () => setOrder(form, example));
  const copy = element("button", kind === "eta" ? "Reuse risk inputs" : "Reuse ETA inputs", "secondary");
  copy.type = "button";
  copy.addEventListener("click", () => setOrder(form, Object.fromEntries(new FormData(orderForms[other]))));
  actions.append(submit, fill, copy);
  const result = $("#" + kind + "-result");
  form.append(grid, actions);
  container.append(element("h2", "Order details"), form);
  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    const payload = Object.fromEntries(new FormData(form));
    for (const field of fields) {
      if (field.type === "number" || field.numeric) payload[field.name] = Number(payload[field.name]);
      if (field.type === "number" && (!Number.isFinite(payload[field.name]) || payload[field.name] < field.min)) {
        result.classList.add("error");
        result.textContent = `${field.label} must be at least ${field.min}.`;
        form.elements[field.name].focus();
        return;
      }
    }
    submit.disabled = true;
    result.classList.remove("error");
    result.textContent = "Calculating…";
    try {
      const response = await request(endpoints[kind], payload);
      const value = kind === "eta" ? `${fmt(response.eta_minutes)} min` : percent(response.cancel_probability);
      const details = kind === "eta" ? "Estimated delivery time" :
        `Operational flag: ${response.flag === 1 ? "Flagged" : "Clear"}\nSaved threshold: ${percent(response.threshold)}`;
      result.replaceChildren(element("strong", value), document.createTextNode(`${details}\nModel version: ${response.model_version}`));
    } catch (error) {
      result.classList.add("error");
      result.textContent = error.message;
    } finally {
      submit.disabled = false;
    }
  });
}

const supportForm = $("#support-form");
const question = $("#question");
const chat = $("#chat");
for (const button of all("[data-question]")) button.addEventListener("click", () => {
  question.value = button.dataset.question;
  question.focus();
});

function bubble(label, text, kind) {
  const entry = element("div", undefined, "bubble " + kind);
  entry.append(element("strong", label), document.createTextNode(text));
  chat.append(entry);
  chat.scrollTop = chat.scrollHeight;
  return entry;
}

supportForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  const text = question.value.trim();
  const status = $("#support-status");
  if (!text) {
    status.textContent = "Enter a question.";
    question.focus();
    return;
  }
  const submit = $("#support-form button[type=submit]");
  submit.disabled = true;
  status.textContent = "Checking policy…";
  bubble("You", text, "user");
  question.value = "";
  try {
    const answer = await request("/support/ask", {question: text});
    const entry = bubble(answer.refused ? "Refused" : "Policy answer", answer.answer, "assistant");
    entry.append(
      element("small", `Sources: ${answer.sources.join(", ") || "None"}`),
      element("small", `Input: ${answer.input_guard} · Similarity: ${answer.threshold_guard} · Output: ${answer.output_guard}`)
    );
    chat.scrollTop = chat.scrollHeight;
    status.textContent = "";
  } catch (error) {
    status.textContent = error.message;
    if (!question.value) question.value = text;
  } finally {
    submit.disabled = false;
  }
});

function card(title, ...content) {
  const panel = element("div", undefined, "card");
  panel.append(element("h2", title), ...content);
  return panel;
}

function renderTable(data, title) {
  if (!data) return element("p", "Unavailable");
  const wrap = element("div", undefined, "table-wrap");
  wrap.tabIndex = 0;
  wrap.setAttribute("role", "region");
  wrap.setAttribute("aria-label", title);
  const table = element("table");
  const header = table.createTHead().insertRow();
  for (const name of data.columns) {
    const cell = element("th", name);
    cell.scope = "col";
    header.append(cell);
  }
  const body = table.createTBody();
  for (const row of data.rows) {
    const line = body.insertRow();
    for (const value of row) line.append(element("td", value));
  }
  wrap.append(table);
  return wrap;
}

function chart(rows, nameIndex, valueIndex, max, format) {
  const block = element("div", undefined, "chart");
  for (const row of rows || []) {
    const value = Number(row[valueIndex]);
    const line = element("div");
    const label = element("div", undefined, "bar-label");
    label.append(element("span", row[nameIndex]), element("strong", format(value)));
    const bar = element("progress");
    bar.max = max;
    bar.value = value;
    bar.setAttribute("aria-label", `${row[nameIndex]}: ${format(value)}`);
    line.append(label, bar);
    block.append(line);
  }
  return block;
}

function pair(...cards) {
  const group = element("div", undefined, "two");
  group.append(...cards);
  return group;
}

function renderOverview(data) {
  const {eta, cancellation} = data;
  const improvement = Number.isFinite(eta.improvement) ? `${fmt(eta.improvement)}% lower RMSE than baseline` : "Baseline comparison unavailable";
  const metrics = [
    ["ETA RMSE", Number.isFinite(eta.rmse) ? `${fmt(eta.rmse, 3)} min` : "Unavailable", improvement],
    ["ETA MAE", Number.isFinite(eta.mae) ? `${fmt(eta.mae, 3)} min` : "Unavailable", `Test R² · ${fmt(eta.r2, 6)}`],
    ["Cancellation AP", fmt(cancellation.ap, 6), `Test ROC-AUC · ${fmt(cancellation.roc_auc, 4)}`],
    ["Cancellation cutoff", fmt(cancellation.threshold), "Saved operational threshold"]
  ];
  $("#metrics").replaceChildren(...metrics.map(([title, value, note]) => {
    const panel = card(title, element("div", value, "value"), element("p", note));
    panel.classList.add("metric");
    return panel;
  }));
}

function renderCustomers(data) {
  const size = data.segments?.rows.reduce((sum, row) => sum + Number(row[1]), 0);
  const segments = card("Customer segments", chart(data.segments?.rows, 0, 1, size, (value) => value.toLocaleString()), renderTable(data.segments, "Segment profiles"));
  const pca = card("PCA explained variance", chart(data.pca?.rows, 0, 1, 1, percent), renderTable(data.pca, "PCA variance"));
  const recommendations = card("Recommendation evaluation", renderTable(data.rmse, "Recommendation RMSE"));
  for (const [index, sample] of data.recommendations.entries()) {
    const details = element("details");
    details.append(element("summary", `Synthetic user ${index + 1} · Top five`), renderTable(sample, `Synthetic user ${index + 1}`));
    recommendations.append(details);
  }
  $("#customer-results").replaceChildren(
    segments, pair(pca, recommendations),
    pair(card("Anomaly detector comparison", renderTable(data.anomalies, "Anomaly detectors")),
      card("Isolation Forest sensitivity", renderTable(data.sensitivity, "Contamination sensitivity")))
  );
}

function renderOperations(data) {
  const ratio = Number(data.fairness[1]?.rows.find((row) => row[0] === "Selection ratio")?.[1]);
  const warning = Number.isFinite(ratio) && ratio < .80 ?
    `Selection ratio ${fmt(ratio, 3)} is below the 0.80 investigation threshold. Small city cohorts add uncertainty. Collect more labeled outcomes and compare group estimates before changing the policy.` :
    "Review selection rates alongside city sample sizes.";
  $("#operations-results").replaceChildren(
    pair(card("Release gates", renderTable(data.gates, "Release gates")),
      card("Historical 200-request simulation", renderTable(data.simulation, "Simulation measurements"))),
    card("Input drift", element("h3", "Training vs held-out test"), renderTable(data.drift[0], "Unshifted drift"),
      element("h3", "Training vs shifted test"), renderTable(data.drift[1], "Shifted drift"),
      element("h3", "Weather categories"), renderTable(data.drift[2], "Weather counts")),
    card("City fairness", element("p", warning, "notice"), renderTable(data.fairness[0], "City fairness metrics"),
      renderTable(data.fairness[1], "Fairness measures")),
    card("Human oversight", renderTable(data.oversight, "Human oversight bands"),
      element("p", "Estimated classification costs exclude messaging and call costs. Staff should confirm intent before taking action.")),
    card("Limitations and packaging", element("p", data.limitations || "Model limitations unavailable."),
      element("p", data.packaging || "Packaging verification unavailable."))
  );
}

for (const id of ["#metrics", "#customer-results", "#operations-results"]) {
  $(id).textContent = "Loading recorded evaluation results…";
}
request("/dashboard/data").then((data) => {
  renderOverview(data);
  renderCustomers(data.customer);
  renderOperations(data.operations);
}).catch(() => {
  for (const id of ["#metrics", "#customer-results", "#operations-results"]) {
    $(id).textContent = "Recorded evaluation results are unavailable.";
  }
});
