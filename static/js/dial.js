import { percent, readData } from "./dom.js";
import { onResize, reliabilityChart } from "./charts.js";

const START = 1;

const { accuracy, best, edges, sweep } = readData("dial-data");
const root = document.getElementById("dial");
const slider = document.getElementById("temperature");
const chart = document.getElementById("reliability");
const output = (name) => root.querySelector(`[data-output=${name}]`);

const nearest = (temperature) =>
  sweep.reduce(
    (closest, point, index) =>
      Math.abs(point.temperature - temperature) < Math.abs(sweep[closest].temperature - temperature)
        ? index
        : closest,
    0,
  );

function draw(width = chart.clientWidth) {
  const { temperature, bins } = sweep[slider.value];

  reliabilityChart(chart, {
    width,
    bins: { ...edges, ...bins },
    title: `Reliability at temperature ${temperature}`,
    color: temperature === START ? "var(--softmax)" : "var(--temperature)",
  });
}

function update() {
  const { temperature, confidence, ece } = sweep[slider.value];
  const isFitted = Number(slider.value) === nearest(best);

  output("temperature").textContent = temperature.toFixed(2);
  output("confidence").textContent = percent(confidence);
  output("accuracy").textContent = percent(accuracy);
  output("ece").textContent = percent(ece);
  slider.setAttribute(
    "aria-valuetext",
    `${temperature}${isFitted ? ", the fitted value" : ""}, calibration error ${percent(ece)}`,
  );
  draw();
}

slider.max = sweep.length - 1;
slider.value = nearest(START);
slider.addEventListener("input", update);
root.addEventListener("click", ({ target }) => {
  if (!target.dataset.temperature) return;
  slider.value = nearest(Number(target.dataset.temperature));
  update();
});
onResize(chart, draw);
update();
