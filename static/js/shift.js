import { percent, readData } from "./dom.js";
import { lineChart, onResize, percentTicks } from "./charts.js";

const { curves, rows } = readData("chart-data");
const severity = document.getElementById("severity");
const severityValue = document.getElementById("severity-value");
const everyRow = Object.values(rows).flat();
const wholePercent = (value) => percent(value, 0);
const bySeverity = (shift, read) => rows[shift].map((row) => ({ x: row.severity, y: read(row) }));

const series = {
  ece: (shift) => [
    { label: "Uncalibrated", color: "var(--softmax)", points: bySeverity(shift, (row) => row.ece_softmax) },
    { label: "Temperature scaling", color: "var(--temperature)", points: bySeverity(shift, (row) => row.ece_temperature) },
  ],
  confidence: (shift) => [
    { label: "Accuracy", color: "var(--accuracy)", points: bySeverity(shift, (row) => row.accuracy) },
    { label: "Confidence, uncalibrated", color: "var(--softmax)", points: bySeverity(shift, (row) => row.confidence_softmax) },
    { label: "Confidence, scaled", color: "var(--temperature)", points: bySeverity(shift, (row) => row.confidence_temperature) },
  ],
  deferred: (shift) => [
    { label: "Wrong", color: "var(--accuracy)", points: bySeverity(shift, (row) => 1 - row.accuracy) },
    { label: "Passed to a person", color: "var(--temperature)", points: bySeverity(shift, (row) => row.deferred) },
  ],
  risk: (shift) =>
    [
      { label: "Clean", color: "var(--accuracy)", curve: curves[shift][0] },
      { label: `Severity ${severity.value}`, color: "var(--temperature)", curve: curves[shift][severity.value] },
    ].map(({ curve, ...item }) => ({
      ...item,
      points: curve.coverage.map((coverage, index) => ({ x: coverage, y: curve.risk[index] })),
    })),
};

const peakOf = (read) => percentTicks(Math.max(...everyRow.map(read)));
const quarters = [0, 0.25, 0.5, 0.75, 1];
const severityAxis = { xLabel: "Severity", xTicks: [0, 1, 2, 3, 4, 5], xFormat: String };

const axes = {
  ece: { ...severityAxis, yTicks: peakOf((row) => Math.max(row.ece_softmax, row.ece_temperature)) },
  confidence: { ...severityAxis, yTicks: quarters },
  deferred: { ...severityAxis, yTicks: peakOf((row) => Math.max(1 - row.accuracy, row.deferred)) },
  risk: {
    xTicks: quarters,
    xFormat: wholePercent,
    xLabel: "Images answered",
    yTicks: percentTicks(Math.max(...Object.values(curves).flat().flatMap(({ risk }) => risk))),
  },
};

const titles = {
  risk: "Error rate as more images are answered",
  confidence: "Accuracy and confidence by severity",
  ece: "Calibration error by severity",
  deferred: "Mistakes and images passed on by severity",
};

function draw(container, width) {
  const { chart, shift } = container.dataset;

  lineChart(container, {
    width,
    height: 300,
    yLabel: "",
    format: wholePercent,
    title: titles[chart],
    series: series[chart](shift),
    valueFormat: (value) => percent(value),
    ...axes[chart],
  });
}

const charts = [...document.querySelectorAll("[data-chart]")];
charts.forEach((container) => onResize(container, (width) => draw(container, width)));

const showSeverity = () => (severityValue.textContent = `${severity.value} of 5`);
severity.addEventListener("input", () => {
  showSeverity();
  charts
    .filter(({ dataset }) => dataset.chart === "risk")
    .forEach((container) => draw(container, container.clientWidth));
});
showSeverity();
