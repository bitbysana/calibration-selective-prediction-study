import { element, percent } from "./dom.js";

const MARGIN = { top: 26, right: 14, bottom: 44, left: 46 };
const MAX_DOTS = 12;
const NAMESPACE = "http://www.w3.org/2000/svg";

const tooltip = element("div", { class: "tooltip", hidden: "" });
document.body.append(tooltip);

export function shape(tag, attributes = {}, text = "") {
  const node = document.createElementNS(NAMESPACE, tag);

  for (const [name, value] of Object.entries(attributes)) {
    node.setAttribute(name, value);
  }

  node.textContent = text;
  return node;
}

export function describe(node, text) {
  const move = (event) => {
    const { width, height } = tooltip.getBoundingClientRect();
    const x = Math.min(Math.max(8, event.clientX - width / 2), innerWidth - width - 8);
    const y = event.clientY - height - 14;
    tooltip.style.transform = `translate(${x}px, ${y < 8 ? event.clientY + 18 : y}px)`;
  };

  node.addEventListener("pointerenter", (event) => {
    tooltip.textContent = text;
    tooltip.hidden = false;
    move(event);
  });
  node.addEventListener("pointermove", move);
  node.addEventListener("pointerleave", () => (tooltip.hidden = true));
}

function tickAnchor(index, count, edgeLabels) {
  if (!edgeLabels) return "middle";
  return index === 0 ? "start" : index === count - 1 ? "end" : "middle";
}

export function onResize(container, draw) {
  let width = 0;

  new ResizeObserver(([entry]) => {
    const next = Math.round(entry.contentRect.width);
    if (!next || next === width) return;
    width = next;
    draw(width);
  }).observe(container);
}

export function frame({
  title,
  width,
  xTicks,
  yTicks,
  xDomain,
  yDomain,
  xLabel,
  yLabel,
  format,
  xFormat,
  edgeLabels,
  height = 360,
}) {
  const svg = shape("svg", { viewBox: `0 0 ${width} ${height}`, role: "img", "aria-label": title });
  const innerWidth = width - MARGIN.left - MARGIN.right;
  const innerHeight = height - MARGIN.top - MARGIN.bottom;
  const x = (value) => MARGIN.left + ((value - xDomain[0]) / (xDomain[1] - xDomain[0])) * innerWidth;
  const y = (value) => MARGIN.top + innerHeight - ((value - yDomain[0]) / (yDomain[1] - yDomain[0])) * innerHeight;

  for (const tick of yTicks) {
    svg.append(
      shape("line", { class: "grid", x1: MARGIN.left, x2: width - MARGIN.right, y1: y(tick), y2: y(tick) }),
      shape("text", { x: MARGIN.left - 8, y: y(tick) + 4, "text-anchor": "end" }, format(tick)),
    );
  }

  xTicks.forEach((tick, index) => {
    const anchor = tickAnchor(index, xTicks.length, edgeLabels);
    const label = (xFormat ?? format)(tick);
    svg.append(shape("text", { x: x(tick), y: height - MARGIN.bottom + 18, "text-anchor": anchor }, label));
  });

  svg.append(
    shape("text", { x: MARGIN.left + innerWidth / 2, y: height - 6, "text-anchor": "middle" }, xLabel),
    shape("text", { x: 0, y: 11 }, yLabel),
  );

  return { svg, x, y, bottom: MARGIN.top + innerHeight, top: MARGIN.top, right: width - MARGIN.right };
}

export function percentTicks(peak, count = 5) {
  const step = [0.01, 0.02, 0.05, 0.1, 0.2, 0.25].find((size) => size * count >= peak) ?? 0.25;
  const steps = Math.max(1, Math.ceil(peak / step));

  return Array.from({ length: steps + 1 }, (_, index) => index * step);
}

export function numbers(headers, rows) {
  const cells = (tag, values) =>
    element("tr", {}, ...values.map((value, index) => element(tag, index ? { class: "number" } : {}, value)));

  return element(
    "details",
    { class: "numbers" },
    element("summary", {}, "Show the numbers"),
    element(
      "div",
      { class: "table" },
      element(
        "table",
        {},
        element("thead", {}, cells("th", headers)),
        element("tbody", {}, ...rows.map((row) => cells("td", row))),
      ),
    ),
  );
}

export function legend(items) {
  return element(
    "ul",
    { class: "legend" },
    ...items.map(({ label, color, opacity = 1 }) =>
      element(
        "li",
        {},
        element("i", { class: "key", style: `--key: ${color}; opacity: ${opacity}` }),
        label,
      ),
    ),
  );
}

export function reliabilityChart(container, { title, bins, color, width }) {
  const ticks = [0, 0.25, 0.5, 0.75, 1];
  const wholePercent = (value) => percent(value, 0);
  const { svg, x, y } = frame({
    title,
    width,
    xTicks: ticks,
    yTicks: ticks,
    xDomain: [0, 1],
    yDomain: [0, 1],
    format: wholePercent,
    xLabel: "How sure the model was",
    yLabel: "How often it was right",
  });
  const rows = [];

  bins.count.forEach((count, index) => {
    if (!count) return;

    const left = x(bins.lower[index]) + 1;
    const barWidth = x(bins.upper[index]) - left - 1;
    const accuracy = bins.accuracy[index];
    const confidence = bins.confidence[index];
    const top = y(Math.max(accuracy, confidence));
    const bottom = y(Math.min(accuracy, confidence));
    const mark = shape("g");

    mark.append(
      shape("rect", { x: left, width: barWidth, y: top, height: Math.max(bottom - top, 0), fill: color, opacity: 0.25 }),
      shape("rect", { x: left, width: barWidth, y: y(accuracy), height: y(0) - y(accuracy), fill: color, rx: 3 }),
      shape("rect", { class: "hit", x: left - 1, width: barWidth + 2, y: y(1), height: y(0) - y(1) }),
    );
    describe(
      mark,
      `Confidence ${percent(confidence)}\nRight ${percent(accuracy)} of the time\n${count.toLocaleString()} images`,
    );
    svg.append(mark);
    rows.push([
      `${wholePercent(bins.lower[index])} to ${wholePercent(bins.upper[index])}`,
      count.toLocaleString(),
      percent(confidence),
      percent(accuracy),
    ]);
  });

  svg.append(shape("line", { class: "reference", x1: x(0), y1: y(0), x2: x(1), y2: y(1) }));
  container.replaceChildren(
    svg,
    legend([
      { label: "Right", color },
      { label: "Gap between confidence and accuracy", color, opacity: 0.25 },
    ]),
    numbers(["Confidence", "Images", "Mean confidence", "Accuracy"], rows),
  );
}

export function lineChart(container, { title, series, width, xTicks, yTicks, valueFormat, ...options }) {
  const { svg, x, y, top, bottom } = frame({
    title,
    width,
    xTicks,
    yTicks,
    xDomain: [xTicks[0], xTicks[xTicks.length - 1]],
    yDomain: [yTicks[0], yTicks[yTicks.length - 1]],
    ...options,
  });
  const { xLabel, format: tickFormat, xFormat = tickFormat } = options;
  const format = valueFormat ?? tickFormat;
  const positions = [...new Set(series.flatMap(({ points }) => points.map((point) => point.x)))].sort((a, b) => a - b);
  const valueAt = ({ points }, position) => points.find((point) => point.x === position)?.y;

  for (const { color, points } of series) {
    const path = points.map((point) => `${x(point.x)},${y(point.y)}`).join(" ");
    svg.append(shape("polyline", { class: "line", points: path, stroke: color }));

    if (points.length > MAX_DOTS) continue;
    points.forEach((point) =>
      svg.append(shape("circle", { class: "dot", cx: x(point.x), cy: y(point.y), r: 4.5, fill: color })),
    );
  }

  positions.forEach((position, index) => {
    const from = index ? (x(positions[index - 1]) + x(position)) / 2 : x(position) - 16;
    const to = index < positions.length - 1 ? (x(position) + x(positions[index + 1])) / 2 : x(position) + 16;
    const hit = shape("rect", { class: "hit", x: from, width: to - from, y: top, height: bottom - top });
    const values = series
      .filter((item) => valueAt(item, position) !== undefined)
      .map((item) => `${item.label}: ${format(valueAt(item, position))}`);

    describe(hit, [`${xLabel}: ${xFormat(position)}`, ...values].join("\n"));
    svg.append(hit);
  });

  container.replaceChildren(
    svg,
    ...(series.length > 1 ? [legend(series)] : []),
    numbers(
      [xLabel, ...series.map(({ label }) => label)],
      positions.map((position) => [
        xFormat(position),
        ...series.map((item) => {
          const value = valueAt(item, position);
          return value === undefined ? "–" : format(value);
        }),
      ]),
    ),
  );
}
