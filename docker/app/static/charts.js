import {clamp, clock, css, hideTip, short, showTip, svg} from "./util.js";

const LEFT = 48, RIGHT = 10;

function ticks(low, high, about = 3) {
  const raw = (high - low) / about, power = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 5, 10].map(m => m * power).find(s => s >= raw);
  const found = [];
  for (let v = Math.ceil(low / step - 1e-9) * step; v <= high + step * 1e-6; v += step) found.push(v + 0);   // + 0 turns -0 into 0
  return found;
}

const nearest = (values, at) => {
  let low = 0, high = values.length - 1;
  while (low < high) {
    const middle = (low + high) >> 1;
    if (values[middle] < at) low = middle + 1; else high = middle;
  }
  return low > 0 && at - values[low - 1] < values[low] - at ? low - 1 : low;
};

/** Line chart with optional shaded spans. */
export function lineChart(box, {lines, xMax, yRange, spans = [], formatX, height = 110}) {
  const width = box.clientWidth, bottom = height - 20;
  let [low, high] = yRange;
  if (high <= low) { low -= 1; high += 1; }
  const x = v => LEFT + v / (xMax || 1) * (width - LEFT - RIGHT);
  const y = v => bottom - (v - low) / (high - low) * (bottom - 8);
  const root = svg("svg", {height, viewBox: `0 0 ${width} ${height}`});
  for (const [from, to] of spans)
    root.append(svg("rect", {x: x(from), y: 8, width: Math.max(2, x(to) - x(from)), height: bottom - 8,
                             fill: "var(--mark)", opacity: .16}),
                svg("rect", {x: x(from), y: bottom - 3, width: Math.max(2, x(to) - x(from)), height: 3,
                             fill: "var(--mark)"}));
  for (const value of ticks(low, high))
    root.append(svg("line", {x1: LEFT, x2: width - RIGHT, y1: y(value), y2: y(value), stroke: "var(--line)"}),
                svg("text", {x: LEFT - 8, y: y(value) + 4, "text-anchor": "end"}, short(value)));
  for (const line of lines)
    root.append(svg("polyline", {points: line.x.map((v, i) => `${x(v).toFixed(1)},${y(line.y[i]).toFixed(1)}`).join(" "),
                                 fill: "none", stroke: "var(--signal)", "stroke-width": line.x.length > 200 ? 1.25 : 2,
                                 "stroke-linejoin": "round"}));
  root.append(svg("text", {x: LEFT, y: height - 4}, formatX(0)),
              svg("text", {x: width - RIGHT, y: height - 4, "text-anchor": "end"}, formatX(xMax)));
  const cursor = svg("line", {y1: 8, y2: bottom, stroke: "var(--ink-2)", visibility: "hidden"});
  root.append(cursor);
  root.addEventListener("pointermove", event => {
    const at = (event.clientX - root.getBoundingClientRect().left - LEFT) / (width - LEFT - RIGHT) * xMax;
    const readings = lines.map(line => {
      const i = nearest(line.x, at);
      return {at: line.x[i], text: `${short(line.y[i])}${line.name ? `  ${line.name}` : ""}`};
    });
    if (!readings.length) return;
    cursor.setAttribute("x1", x(readings[0].at));
    cursor.setAttribute("x2", x(readings[0].at));
    cursor.setAttribute("visibility", "visible");
    showTip(event, [formatX(readings[0].at), ...readings.map(r => r.text)].join("\n"));
  });
  root.addEventListener("pointerleave", () => { cursor.setAttribute("visibility", "hidden"); hideTip(); });
  box.replaceChildren(root);
}

export function histogram(box, {edges, all, kept}) {
  const width = box.clientWidth, height = 190, bottom = height - 22;
  const share = counts => { const sum = counts.reduce((a, b) => a + b, 0) || 1; return counts.map(c => c / sum * 100); };
  const groups = [[share(all), "var(--signal)"], [share(kept), "var(--mark)"]];
  const high = Math.max(...groups[0][0], ...groups[1][0]) * 1.05;
  const y = v => bottom - v / high * (bottom - 8), band = (width - LEFT - RIGHT) / all.length;
  const bar = Math.min(24, band * .36);
  const root = svg("svg", {height, viewBox: `0 0 ${width} ${height}`, role: "img",
                           "aria-label": "Share of windows at each score, for all windows and for kept windows"});
  for (const value of ticks(0, high))
    root.append(svg("line", {x1: LEFT, x2: width - RIGHT, y1: y(value), y2: y(value), stroke: "var(--line)"}),
                svg("text", {x: LEFT - 8, y: y(value) + 4, "text-anchor": "end"}, `${short(value)}%`));
  all.forEach((_, i) => {
    const middle = LEFT + band * (i + .5);
    groups.forEach(([values, fill], side) => {
      const top = y(values[i]), r = Math.min(4, bottom - top), left = middle + (side ? 1 : -1 - bar);
      if (values[i]) root.append(svg("path", {fill, d:
        `M${left},${bottom}V${top + r}q0,${-r} ${r},${-r}h${bar - 2 * r}q${r},0 ${r},${r}V${bottom}z`}));
    });
    const hit = svg("rect", {x: LEFT + band * i, y: 0, width: band, height: bottom, fill: "transparent"});
    hit.addEventListener("pointermove", event => showTip(event,
      `Score ${short(edges[i])} to ${short(edges[i + 1])}\n${all[i]} of all windows\n${kept[i]} kept`));
    hit.addEventListener("pointerleave", hideTip);
    root.append(hit);
  });
  const every = width < 600 ? 5 : 2;
  edges.forEach((edge, i) => {
    if (i % every === 0) root.append(svg("text", {x: LEFT + band * i, y: height - 5, "text-anchor":
      i === 0 ? "start" : i === edges.length - 1 ? "end" : "middle"}, short(edge)));
  });
  box.replaceChildren(root);
}

export const OUTCOMES = {
  kept: ["--mark", "kept"], spare: ["--spare", "passed, over the limit"], dark: ["--rejected", "too dark"],
  blurry: ["--rejected", "too blurry"], still: ["--rejected", "without enough movement"],
  brief: ["--rejected", "with only brief movement"],
};

// ---- timeline: what happened to each stretch of video, one score, and where the viewer is -------
const GUTTER = 40, STRIP = 14, CHART_TOP = 24, CHART = 62, HEIGHT = 106;
const AXIS = new Intl.NumberFormat("en", {notation: "compact", maximumSignificantDigits: 3});
const TIME_STEPS = [1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 900, 1800, 3600, 7200, 14400];

export function createTimeline(track, {onSeek, onStep}) {
  const canvas = track.querySelector("canvas"), head = track.querySelector(".playhead");
  let data = null, score = "motion", minimum = 0, moment = 0;
  const inner = () => Math.max(1, track.clientWidth - GUTTER - 6);
  const x = time => GUTTER + time / (data.duration || 1) * inner();
  const timeAt = event => clamp((event.clientX - track.getBoundingClientRect().left - GUTTER) / inner(), 0, 1) * data.duration;

  function draw() {
    const ratio = devicePixelRatio || 1, width = track.clientWidth;
    canvas.width = width * ratio;
    canvas.height = HEIGHT * ratio;
    canvas.style.height = `${HEIGHT}px`;
    const paint = canvas.getContext("2d");
    paint.scale(ratio, ratio);
    paint.font = `11px ${getComputedStyle(track).fontFamily}`;
    if (!data) return place();
    paint.fillStyle = css("--track");
    paint.fillRect(GUTTER, 0, inner(), STRIP);
    // Kept stretches are painted last so they stay visible when narrower than a pixel.
    for (const last of [false, true]) data.outcomes.forEach((outcome, i) => {
      if ((outcome === "kept") !== last) return;
      const from = x(data.starts[i]), size = x(Math.min(data.ends[i], data.duration)) - from;
      paint.fillStyle = css(OUTCOMES[outcome][0]);
      paint.fillRect(from, 0, Math.max(last ? 2 : 1, size - (size > 5 ? 1 : 0)), STRIP);
    });
    // Movement is mostly tiny with a few large peaks, so a square-root scale keeps both readable.
    const line = data.scores[score], motion = score === "motion";
    // A minimum far above every score is drawn at the top edge rather than flattening the scores.
    const most = line.y.reduce((a, b) => Math.max(a, b), 1);
    const high = motion ? 100 : Math.max(most, Math.min(minimum, most * 1.5)) * 1.05;
    const y = value => CHART_TOP + CHART * (1 - (motion ? Math.sqrt(value / high) : value / high));
    paint.textAlign = "right";
    paint.textBaseline = "middle";
    for (const value of motion ? [0, 5, 25, 100] : ticks(0, high, 2)) {
      paint.fillStyle = css("--line");
      paint.fillRect(GUTTER, Math.round(y(value)), inner(), 1);
      paint.fillStyle = css("--ink-2");
      paint.fillText(motion ? `${value}%` : AXIS.format(value), GUTTER - 6, y(value));
    }
    paint.beginPath();
    line.x.forEach((time, i) => paint.lineTo(x(time), y(line.y[i])));
    paint.strokeStyle = css("--signal");
    paint.lineWidth = 1.25;
    paint.lineJoin = "round";
    paint.stroke();
    if (minimum > 0) {
      paint.fillStyle = css("--ink");
      paint.fillRect(GUTTER, Math.round(y(Math.min(minimum, high))), inner(), 1);
    }
    const step = TIME_STEPS.find(s => s / data.duration * inner() >= 70) ?? TIME_STEPS.at(-1);
    paint.fillStyle = css("--ink-2");
    paint.textAlign = "center";
    for (let time = 0; time <= data.duration; time += step)
      if (x(time) < width - 16) paint.fillText(clock(time, false), x(time), HEIGHT - 7);
    place();
  }
  function place() {
    head.hidden = !data;
    track.classList.toggle("empty", !data);
    if (!data) return;
    head.style.transform = `translateX(${x(clamp(moment, 0, data.duration))}px)`;
    track.setAttribute("aria-valuemax", data.duration.toFixed(1));
    track.setAttribute("aria-valuenow", moment.toFixed(1));
    track.setAttribute("aria-valuetext", clock(moment));
  }

  track.addEventListener("pointerdown", event => {
    if (!data) return;
    track.setPointerCapture(event.pointerId);
    onSeek(timeAt(event));
  });
  track.addEventListener("pointermove", event => {
    if (!data) return;
    const at = timeAt(event), line = data.scores[score];
    if (event.buttons) onSeek(at);
    const group = data.starts.findLastIndex(start => start <= at);
    const inside = group >= 0 && at < data.ends[group];
    showTip(event, `${clock(at)}\n${inside ? OUTCOMES[data.outcomes[group]][1] : "no movement"}\n` +
                   `${score} ${short(line.y[nearest(line.x, at)])}${score === "motion" ? "%" : ""}`);
  });
  track.addEventListener("pointerleave", hideTip);
  track.addEventListener("keydown", event => {
    const step = {ArrowLeft: -1, ArrowRight: 1}[event.key];
    if (!step || !data) return;
    event.preventDefault();
    if (event.shiftKey) onSeek(clamp(moment + step * data.duration / 20, 0, data.duration)); else onStep(step);
  });
  new ResizeObserver(draw).observe(track);
  return {
    draw,
    show(result) { data = result; draw(); },
    setScore(name, value) { score = name; minimum = value; draw(); },
    setMoment(time) { moment = time; place(); },
  };
}
