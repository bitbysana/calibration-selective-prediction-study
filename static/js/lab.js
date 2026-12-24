import { element, percent, requestJSON } from "./dom.js";

const form = document.getElementById("lab");
const image = document.getElementById("lab-image");
const verdict = document.getElementById("verdict");
const { severity } = form.elements;
let latest = 0;
let current = null;

function explain({ classes, correct, decision }) {
  const guess = classes[0].label;
  const outcome = correct ? "right" : "wrong";

  return decision === "defer"
    ? ["A person should look", `The closest match is ${guess}, which would be ${outcome}.`]
    : [`It answers: ${guess}`, `That is ${outcome}. The picture shows: ${current.truth}.`];
}

function show() {
  const level = current.levels[severity.value];
  const [title, text] = explain(level);

  image.src = level.image;
  image.alt = `Test picture of class ${current.truth} at severity ${severity.value}`;
  verdict.className = `verdict ${level.decision}`;
  verdict.querySelector("h2").textContent = title;
  verdict.querySelector("p").textContent = text;
  document.getElementById("severity-value").textContent = `${severity.value} of 5`;
  document.getElementById("lab-truth").textContent = `Test picture ${current.index}, labelled ${current.truth}`;
  document.getElementById("guesses").replaceChildren(
    ...level.classes.map(({ label, probability }) =>
      element(
        "li",
        {},
        element("span", {}, label),
        element("b", {}, percent(probability)),
        element("i", { style: `--share: ${probability}` }),
      ),
    ),
  );
}

async function load(index) {
  const request = ++latest;
  const query = new URLSearchParams({ shift: form.elements.shift.value });
  if (index !== undefined) query.set("index", index);

  try {
    const data = await requestJSON(`${form.getAttribute("action")}?${query}`);
    if (request !== latest) return;
    current = data;
    show();
  } catch (error) {
    if (request !== latest) return;
    verdict.className = "verdict";
    verdict.querySelector("h2").textContent = "Something went wrong";
    verdict.querySelector("p").textContent = error.message;
  }
}

severity.addEventListener("input", () => current && show());
form.addEventListener("change", ({ target }) => target.name === "shift" && load(current?.index));
form.addEventListener("submit", (event) => {
  event.preventDefault();
  load();
});
load();
