const $ = id => document.getElementById(id);
const colors = ["#087d69", "#6961b7", "#879aa7", "#af633c", "#4875ac"];
const percent = value => (100 * value).toLocaleString("ru", {maximumFractionDigits: 1}) + "%";
const pageSize = 5;
let offset = 0;
let token = "";
let afterLogin = null;

function add(parent, tag, text = "") {
  const item = document.createElement(tag);
  item.textContent = text;
  parent.append(item);
  return item;
}

function notify(text, error = false) {
  $("notice").textContent = text;
  $("notice").hidden = !text;
  $("notice").classList.toggle("error", error);
}

async function run(action) {
  notify("");
  try {
    await action();
  } catch (error) {
    notify(error.message, true);
  }
}

async function api(url, method = "GET", data) {
  const headers = {"Content-Type": "application/json"};
  if (token) headers.Authorization = "Bearer " + token;
  const response = await fetch(url, {method, headers, body: JSON.stringify(data)});
  if (response.status === 204) return;
  if (response.status === 401) {
    token = "";
    $("account").textContent = "Войти";
    throw Error(url === "/auth/login" ? "Проверьте логин и пароль." : "Войдите ещё раз.");
  }
  const body = await response.json();
  if (response.status === 422) throw Error(body.detail[0].msg);
  if (!response.ok) throw Error(body.detail || "Ошибка сервера");
  return body;
}

function signIn(action) {
  if (token) return action();
  afterLogin = action;
  $("login-error").textContent = "";
  $("dialog").showModal();
}

$("account").onclick = () => {
  if (!token) return signIn(null);
  token = "";
  $("account").textContent = "Войти";
  notify("Вы вышли из аккаунта.");
};
$("close").onclick = () => $("dialog").close();
$("dialog").onclose = () => { $("password").value = ""; };
$("login").onsubmit = async event => {
  event.preventDefault();
  try {
    const body = {username: $("username").value, password: $("password").value};
    token = (await api("/auth/login", "POST", body)).access_token;
    $("account").textContent = "Выйти";
    $("dialog").close();
    if (afterLogin) run(afterLogin);
  } catch (error) {
    $("login-error").textContent = error.message;
  }
};

function changed() {
  $("output").hidden = true;
  $("pending").hidden = false;
  $("interval").textContent = "";
  notify("");
}

function addRow(answer = "", before = 0, after = 0) {
  const row = add($("counts"), "div");
  row.className = "row";
  row.innerHTML = '<input aria-label="Ответ" maxlength="100" required>' +
    '<input aria-label="До" type="number" min="0" max="1000" required>' +
    '<input aria-label="После" type="number" min="0" max="1000" required>' +
    '<button type="button" aria-label="Удалить ответ">×</button>';
  row.children[0].value = answer;
  row.children[1].value = before;
  row.children[2].value = after;
  row.lastChild.onclick = () => { row.remove(); changed(); };
}

function readForm() {
  const before = Object.create(null);
  const after = Object.create(null);
  for (const row of $("counts").children) {
    const [answer, left, right] = row.children;
    const key = answer.value.trim();
    if (!key || key in before) throw Error("У каждого ответа должно быть своё название.");
    before[key] = left.valueAsNumber;
    after[key] = right.valueAsNumber;
  }
  const sum = counts => Object.values(counts).reduce((a, b) => a + b, 0);
  if (!sum(before) || sum(before) !== sum(after) || sum(before) > 1000)
    throw Error("В обоих столбцах должно быть одинаковое число продолжений от 1 до 1 000.");
  const start = $("start").valueAsNumber;
  return {
    name: $("name").value, model: $("model").value, correct_answer: $("correct").value.trim(),
    window_start: start, window_end: start + 30,
    distribution_before: before, distribution_after: after,
  };
}

function answers(data) {
  const keys = [...Object.keys(data.distribution_before), ...Object.keys(data.distribution_after)];
  const names = [...new Set(keys)];
  return names.sort((a, b) => Number(b === data.correct_answer) - Number(a === data.correct_answer));
}

function display(data, metrics) {
  const left = data.distribution_before, right = data.distribution_after;
  const names = answers(data);
  const color = i => colors[i] || "hsl(" + (i * 137 % 360) + " 42% 42%)";
  $("chart").replaceChildren();
  $("legend").replaceChildren();
  $("interval").textContent = "[" + data.window_start + ", " + data.window_end + ")";
  for (const [label, counts] of [["До", left], ["После", right]]) {
    const total = Object.values(counts).reduce((a, b) => a + b, 0);
    const caption = add($("chart"), "div");
    caption.className = "line";
    add(caption, "span", label);
    add(caption, "span", "n = " + total);
    const bar = add($("chart"), "div");
    bar.className = "stack";
    names.forEach((name, i) => {
      if (!Object.hasOwn(counts, name) || !counts[name]) return;
      const share = counts[name] / total;
      const part = add(bar, "span", share >= 0.13 ? percent(share) : "");
      part.title = name + " · " + percent(share);
      part.style.flex = counts[name];
      part.style.background = color(i);
    });
  }
  names.forEach((name, i) => {
    const label = add($("legend"), "span");
    add(label, "i").style.background = color(i);
    label.append(name + (name === data.correct_answer ? " · верный" : ""));
  });
  $("accuracy").textContent = percent(metrics.accuracy_before) + " → " + percent(metrics.accuracy_after);
  $("delta").textContent = (metrics.accuracy_delta > 0 ? "+" : "") +
    (metrics.accuracy_delta * 100).toLocaleString("ru", {maximumFractionDigits: 1}) + " п. п.";
  $("delta").classList.toggle("down", metrics.accuracy_delta < 0);
  const fmt = number => number.toLocaleString("ru", {maximumFractionDigits: 3});
  $("tv").textContent = fmt(metrics.total_variation);
  $("kl").textContent = fmt(metrics.kl_nats);
  $("entropy").textContent = fmt(metrics.entropy_before) + " → " + fmt(metrics.entropy_after);
  $("pvalue").textContent = metrics.p_value < 0.001 ? "< 0,001" : fmt(metrics.p_value);
  $("output").hidden = false;
  $("pending").hidden = true;
}

async function load(data) {
  $("name").value = data.name;
  $("model").value = data.model;
  $("start").value = data.window_start;
  $("correct").value = data.correct_answer;
  $("counts").replaceChildren();
  const before = data.distribution_before, after = data.distribution_after;
  for (const key of answers(data)) {
    addRow(key, Object.hasOwn(before, key) ? before[key] : 0, Object.hasOwn(after, key) ? after[key] : 0);
  }
  display(data, data.metrics || await api("/analysis/compare", "POST", data));
}

$("experiment").oninput = changed;
$("add").onclick = () => { addRow(); changed(); };
$("example").onclick = () => run(async () => load(await api("/analysis/example")));
$("experiment").onsubmit = event => {
  event.preventDefault();
  run(async () => {
    const data = readForm();
    if (event.submitter === $("save")) {
      return signIn(async () => {
        const saved = await api("/experiments", "POST", data);
        display(saved, saved.metrics);
        notify("Запись №" + saved.id + " сохранена в истории.");
      });
    }
    display(data, await api("/analysis/compare", "POST", data));
  });
};

async function historyPage() {
  const query = new URLSearchParams({limit: pageSize + 1, offset});
  const filter = $("model-filter").value.trim();
  if (filter) query.set("model", filter);
  const records = await api("/experiments?" + query);
  $("back").disabled = offset === 0;
  $("next").disabled = records.length <= pageSize;
  $("records").replaceChildren();
  if (!records.length) add($("records"), "p", "Записей нет.");
  for (const item of records.slice(0, pageSize)) {
    const row = add($("records"), "div");
    row.className = "record";
    const details = add(row, "div", item.name);
    add(details, "small", item.model + " · [" + item.window_start + ", " + item.window_end + ") · TV " +
      item.metrics.total_variation.toFixed(3));
    add(row, "button", "Открыть").onclick = () => run(async () => { show("analysis"); await load(item); });
    if (item.is_demo) continue;
    const remove = add(row, "button", "Удалить");
    remove.className = "danger";
    remove.onclick = () => run(() => signIn(async () => {
      if (!confirm("Удалить запись №" + item.id + "?")) return;
      await api("/experiments/" + item.id, "DELETE");
      if (records.length === 1 && offset) offset -= pageSize;
      await historyPage();
    }));
  }
}

async function results() {
  const data = await api("/benchmarks");
  $("pilot-note").textContent = data.pilot_windows + " окно, " + data.pilot_forks + " развилок";
  $("top-note").textContent = data.trunks + " транков, " + data.picks + " выборов";
  $("pilot").replaceChildren();
  $("top").replaceChildren();
  for (const result of data.pilot) {
    const row = add($("pilot"), "tr");
    add(row, "td", result.method);
    add(row, "td", percent(result.fraction_for_full_recall));
  }
  for (const result of data.top_three) {
    const row = add($("top"), "tr");
    add(row, "td", result.method);
    add(row, "td", result.hits);
    add(row, "td", result.trunks_hit);
  }
}

function show(tab) {
  for (const panel of document.querySelectorAll("section")) panel.hidden = panel.id !== tab;
  for (const button of document.querySelectorAll("nav button"))
    button.classList.toggle("active", button.dataset.tab === tab);
  if (tab === "results") return results();
  if (tab === "history") { offset = 0; return historyPage(); }
}

document.querySelectorAll("nav button").forEach(button => {
  button.onclick = () => run(() => show(button.dataset.tab));
});
$("filter").onsubmit = event => { event.preventDefault(); offset = 0; run(historyPage); };
$("back").onclick = () => { offset -= pageSize; run(historyPage); };
$("next").onclick = () => { offset += pageSize; run(historyPage); };
$("example").click();
