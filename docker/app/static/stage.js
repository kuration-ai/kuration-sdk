import {clamp, svg} from "./util.js";

const WIDE = 1000;            // drawing units across the picture
const MAX_POINTS = 50;        // the server's limit for one region
const near = (a, b, distance) => Math.hypot(a[0] - b[0], a[1] - b[1]) <= distance;

/** The picture, the regions drawn on it, and the movement the rules see. Points are 0-1. */
export function createStage(root, {onRegions, onState}) {
  const picture = root.querySelector(".picture"), image = root.querySelector("img");
  const cells = root.querySelector("canvas"), overlay = root.querySelector("svg");
  let regions = [], selected = -1, tool = "select", draft = [], pointer = null, drag = null;
  let ratio = 16 / 9, change = null, sensitivity = 10, showMovement = true, enabled = true;

  const unit = () => WIDE / Math.max(1, picture.clientWidth);          // drawing units per pixel
  const draw = ([x, y]) => [x * WIDE, y * WIDE / ratio];
  const path = points => points.map(point => draw(point).map(v => v.toFixed(1)).join(",")).join(" ");
  const locate = event => {
    const box = picture.getBoundingClientRect();
    return [clamp((event.clientX - box.left) / box.width, 0, 1), clamp((event.clientY - box.top) / box.height, 0, 1)];
  };
  const pixels = ([x, y]) => [x * picture.clientWidth, y * picture.clientHeight];
  const tidy = points => points.map(point => point.map(v => Math.round(v * 1e4) / 1e4));

  function render() {
    const tall = WIDE / ratio, u = unit();
    overlay.setAttribute("viewBox", `0 0 ${WIDE} ${tall}`);
    overlay.dataset.tool = enabled ? tool : "off";
    const parts = [];
    if (enabled && regions.length) {
      const mask = svg("mask", {id: "outside"});
      mask.append(svg("rect", {width: WIDE, height: tall, fill: "#fff"}),
                  ...regions.map(points => svg("polygon", {points: path(points), fill: "#000"})));
      parts.push(mask, svg("rect", {width: WIDE, height: tall, fill: "#000", opacity: .5, mask: "url(#outside)"}));
    }
    if (enabled) regions.forEach((points, i) => {
      const group = svg("g", {class: `region${i === selected ? " selected" : ""}`});
      const shape = svg("polygon", {points: path(points), "data-region": i});
      const [x, y] = draw(points.reduce((a, b) => b[1] < a[1] || (b[1] === a[1] && b[0] < a[0]) ? b : a));
      group.append(svg("polygon", {points: path(points), class: "halo"}), shape,
                   svg("text", {x: clamp(x + 8 * u, 0, WIDE - 20 * u), y: y + 20 * u, "font-size": 14 * u}, i + 1));
      if (i === selected) points.forEach((point, j) => {
        const [cx, cy] = draw(point);
        group.append(svg("circle", {cx, cy, r: 5 * u, class: "handle"}),
                     svg("circle", {cx, cy, r: 13 * u, class: "grip", "data-region": i, "data-point": j}));
      });
      parts.push(group);
    });
    if (draft.length) {
      const points = pointer ? [...draft, pointer] : draft;
      const shape = tool === "rectangle" && pointer ? rectangle(draft[0], pointer) : points;
      const group = svg("g", {class: "region draft"});
      group.append(svg(tool === "rectangle" ? "polygon" : "polyline", {points: path(shape), class: "halo"}),
                   svg(tool === "rectangle" ? "polygon" : "polyline", {points: path(shape)}));
      if (tool === "polygon") draft.forEach(point => {
        const [cx, cy] = draw(point);
        group.append(svg("circle", {cx, cy, r: 5 * u, class: "handle"}));
      });
      parts.push(group);
    }
    overlay.replaceChildren(...parts);
    renderMovement();
    onState({tool, selected, drawing: draft.length > 0, regions});
  }

  function renderMovement() {
    const paint = cells.getContext("2d");
    cells.hidden = !(showMovement && enabled && change);
    if (cells.hidden) return;
    const [columns, rows] = change.grid;
    cells.width = columns;
    cells.height = rows;
    const shapes = regions.map(points => {
      const shape = new Path2D();
      points.forEach(([x, y]) => shape.lineTo(x * columns, y * rows));
      return shape;
    });
    paint.fillStyle = "#ff5a36";
    change.values.forEach((value, i) => {
      if (value < sensitivity) return;
      const column = i % columns, row = Math.floor(i / columns);
      if (!shapes.length || shapes.some(shape => paint.isPointInPath(shape, column + .5, row + .5, "evenodd")))
        paint.fillRect(column, row, 1, 1);
    });
  }

  const rectangle = ([ax, ay], [bx, by]) => {
    const [left, right] = [Math.min(ax, bx), Math.max(ax, bx)], [top, bottom] = [Math.min(ay, by), Math.max(ay, by)];
    return [[left, top], [right, top], [right, bottom], [left, bottom]];
  };
  function commit() { regions = regions.map(tidy); render(); onRegions(regions); }
  function add(points) {
    draft = [];
    pointer = null;
    tool = "select";
    regions = [...regions, points];
    selected = regions.length - 1;
    commit();
  }
  function setTool(next) { tool = next; draft = []; pointer = null; drag = null; if (next !== "select") selected = -1; render(); }
  function remove(index = selected) {
    if (index < 0) return;
    regions = regions.filter((_, i) => i !== index);
    selected = -1;
    commit();
  }

  overlay.addEventListener("pointerdown", event => {
    if (!enabled || event.button) return;
    const point = locate(event);
    overlay.focus({preventScroll: true});
    if (tool === "rectangle") {
      overlay.setPointerCapture(event.pointerId);
      draft = [point];
    } else if (tool === "polygon") {
      const closing = draft.length >= 3 && (near(pixels(point), pixels(draft[0]), 12) || near(pixels(point), pixels(draft.at(-1)), 4));
      if (closing) return add(draft);
      if (!draft.length || !near(pixels(point), pixels(draft.at(-1)), 4)) draft = [...draft, point];
      if (draft.length === MAX_POINTS) return add(draft);
    } else {
      const {region, point: corner} = event.target.dataset;
      selected = region === undefined ? -1 : Number(region);
      if (selected >= 0) {
        overlay.setPointerCapture(event.pointerId);
        drag = {from: point, corner: corner === undefined ? null : Number(corner), before: regions[selected], moved: false};
      }
    }
    render();
  });
  overlay.addEventListener("pointermove", event => {
    if (draft.length) { pointer = locate(event); return render(); }
    if (!drag) return;
    const point = locate(event);
    if (!drag.moved && near(pixels(point), pixels(drag.from), 2)) return;
    drag.moved = true;
    regions = regions.map((points, i) => i !== selected ? points
      : drag.corner !== null ? points.map((old, j) => j === drag.corner ? point : old)
      : shift(drag.before, point[0] - drag.from[0], point[1] - drag.from[1]));
    render();
  });
  overlay.addEventListener("pointerup", event => {
    if (tool === "rectangle" && draft.length) {
      const [width, height] = pixels(locate(event)).map((v, i) => Math.abs(v - pixels(draft[0])[i]));
      if (width >= 8 && height >= 8) return add(rectangle(draft[0], locate(event)));
      draft = [];
      pointer = null;
      render();
    }
    const changed = drag?.moved;
    drag = null;
    if (changed) commit();
  });
  overlay.addEventListener("pointercancel", () => { drag = null; if (tool === "rectangle") draft = []; render(); });
  overlay.addEventListener("keydown", event => {
    const arrow = {ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1]}[event.key];
    if (event.key === "Enter" && tool === "polygon" && draft.length >= 3) add(draft);
    else if (arrow && selected >= 0) {
      const size = event.shiftKey ? .02 : .005;
      regions = regions.map((points, i) => i === selected ? shift(points, arrow[0] * size, arrow[1] * size) : points);
      commit();
    } else return;
    event.preventDefault();
  });
  // A region stays selected after clicking elsewhere, so these work anywhere except in a field.
  document.addEventListener("keydown", event => {
    if (!overlay.checkVisibility() || event.target.matches("input[type=number], select")) return;
    if (event.key === "Escape" && tool !== "select") setTool("select");
    else if ((event.key === "Delete" || event.key === "Backspace") && selected >= 0) remove();
    else return;
    event.preventDefault();
  });
  /** Move a whole region without letting any point leave the picture. */
  function shift(points, dx, dy) {
    const limit = (axis, by) => clamp(by, -Math.min(...points.map(p => p[axis])), 1 - Math.max(...points.map(p => p[axis])));
    const [x, y] = [limit(0, dx), limit(1, dy)];
    return points.map(([px, py]) => [px + x, py + y]);
  }
  image.addEventListener("load", () => {
    root.classList.add("ready");
    ratio = image.naturalWidth / image.naturalHeight;
    picture.style.setProperty("--ratio", ratio);
    render();
  });
  new ResizeObserver(render).observe(picture);

  return {
    setTool, remove,
    clear() { regions = []; selected = -1; commit(); },
    get regions() { return regions; },
    setRegions(next) { regions = next; selected = -1; draft = []; render(); },
    clearPicture() { root.classList.remove("ready"); change = null; },
    setPicture(source, movement) { image.src = source; change = movement; },
    setSensitivity(value) { sensitivity = value; renderMovement(); },
    setShowMovement(value) { showMovement = value; renderMovement(); },
    setEnabled(value) { enabled = value; if (!value) { tool = "select"; draft = []; selected = -1; } render(); },
  };
}
