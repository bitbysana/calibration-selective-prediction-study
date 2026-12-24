import { readData } from "./dom.js";
import { onResize, reliabilityChart } from "./charts.js";

const { methods } = readData("chart-data");

for (const container of document.querySelectorAll(".reliability")) {
  const { method } = container.dataset;

  onResize(container, (width) =>
    reliabilityChart(container, {
      width,
      color: `var(--${method})`,
      title: "Reliability on the test set",
      bins: methods[method].reliability,
    }),
  );
}
