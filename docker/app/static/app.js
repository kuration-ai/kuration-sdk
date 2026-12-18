import {OUTCOMES, createTimeline, histogram, lineChart} from "./charts.js";
import {createStage} from "./stage.js";
import {answer, bytes, call, clock, count, el, get, recall, remember, short, whole} from "./util.js";

const limits = {upload: Infinity};

// ---- behaviour shared by the video and time-series pages ------------------------------------------
// Choosing a file only opens it, and changing a setting only marks the results as out of date:
// nothing is analysed until Process is clicked.
function makePage(id, {list, unit, request, onClear, onSource, onEvent}) {
  const root = document.getElementById(id), form = root.querySelector("form");
  const find = selector => root.querySelector(selector);
  const save = find(".save"), source = form.elements.source, go = find(".process"), goText = go.textContent;
  const page = {root, form, find, source, started: false, result: null};
  let controller = null, opened = null, ready = false, running = false, uploading = false;
  let shown = null, saving = false;       // shown: the settings behind the results on screen

  const teller = status => ({
    status,
    say(text, error = false) {
      status.classList.toggle("error", error);
      status.replaceChildren(...(text ? [text] : []));
    },
    progress({progress: value, label}) {
      const bar = el("progress");
      if (typeof value === "number") bar.value = value;
      status.classList.remove("error");
      status.replaceChildren(bar, typeof value === "number" ? `${label}: ${Math.round(value * 100)}%` : label);
    },
  });
  const {say, progress} = teller(find(".working")), saver = teller(find(".saving"));
  page.say = say;

  const refresh = page.refresh = () => {
    const changed = shown !== null && JSON.stringify(request().body) !== JSON.stringify(shown.body);
    go.disabled = running || uploading || !source.value;
    go.textContent = running ? "Processing…" : goText;
    find(".cancel").hidden = !running;
    find(".outdated").hidden = running || !changed;
    save.disabled = saving || running || changed || !shown?.saveable;
    page.stale(running || changed);
  };
  const restart = () => {
    controller?.abort();
    controller = new AbortController();
    say("");
    if (!saving) saver.say("");
    return controller.signal;
  };
  const failed = (error, signal) => {
    if (signal.aborted) return;
    console.error(error);
    say(error.message, true);
  };

  /** Show the chosen file, ready for its settings. */
  page.open = async () => {
    page.started = true;
    if (opened === source.value) return;
    const signal = restart();
    opened = source.value;
    ready = running = false;
    shown = page.result = null;
    onClear();
    refresh();
    if (!source.value) return say("Upload a file to start.");
    try {
      await onSource(signal);
      ready = true;
    } catch (error) { failed(error, signal); }
  };

  go.addEventListener("click", async () => {
    const signal = restart();
    running = true;
    refresh();
    try {
      if (!ready) await onSource(signal);
      ready = true;
      if (!form.reportValidity()) return say("Check the highlighted setting.", true);
      const {body, extra} = request();
      await call(`/api/${id}/preview`, {...body, ...extra}, signal, event => {
        if (event.progress !== undefined) return progress(event);
        if (event.result) {
          say("");
          page.result = event.result;
          running = false;                // thumbnails may still follow
        }
        const saveable = onEvent(event, body);
        if (event.result) { shown = {body, saveable}; refresh(); }
      });
    } catch (error) {
      failed(error, signal);
    } finally {
      if (!signal.aborted) { running = false; refresh(); }
    }
  });
  const stop = () => { restart(); running = false; refresh(); };
  find(".cancel").addEventListener("click", () => { stop(); go.focus(); });

  // Saving carries on by itself, so settings can be changed meanwhile.
  save.addEventListener("click", async () => {
    saving = true;
    refresh();
    saver.say("Saving…");
    try {
      await call(`/api/${id}/export`, shown.body, undefined, event => {
        if (event.progress !== undefined) return saver.progress(event);
        saver.status.replaceChildren(`Saved ${count(event.saved.count, unit)}. `, el("a", {href: "#saved", textContent: "See saved results"}));
        location.href = `/api/download?run=${encodeURIComponent(event.saved.run)}`;
      });
    } catch (error) {
      console.error(error);
      saver.say(error.message, true);
    }
    saving = false;
    refresh();
  });

  page.setSources = (items, choose) => {
    const before = choose ?? source.value;
    const groups = {data: el("optgroup", {label: "Your files"}), demo: el("optgroup", {label: "Demo"})};
    for (const {id: value, files} of items) {
      const slash = value.indexOf("/"), name = value.slice(slash + 1);
      const folder = name.includes("/") ? name.slice(0, name.lastIndexOf("/")) : "data folder";
      groups[value.slice(0, slash)].append(new Option(
        files ? `${folder} (${count(files, `${name.split(".").pop().toUpperCase()} file`)})` : name.replace(/^uploads\//, ""), value));
    }
    source.replaceChildren(...Object.values(groups).filter(group => group.children.length));
    if ([...source.options].some(option => option.value === before)) source.value = before;
  };

  // ---- upload by button or drag and drop
  const picker = find("input[type=file]"), button = find(".upload"), drop = find(".drop");
  const upload = file => {
    if (!file) return;
    if (file.size > limits.upload)
      return say(`Uploads can be up to ${whole(Math.round(limits.upload / 2 ** 20))} MB. Put larger files in your data folder instead.`, true);
    if (running) stop();
    const sending = new XMLHttpRequest();
    button.disabled = uploading = true;
    refresh();
    sending.open("PUT", `/api/upload?name=${encodeURIComponent(file.name)}`);
    sending.upload.onprogress = event => progress({progress: event.loaded / event.total, label: "Uploading"});
    sending.onload = async () => {
      try {
        const {id: uploaded} = answer(sending.responseText, sending.status);
        say("");
        await loadSources({[list]: uploaded});
        page.open();
      } catch (error) { say(error.message, true); }
    };
    sending.onerror = () => say("The upload was interrupted. Try again.", true);
    sending.onloadend = () => { button.disabled = uploading = false; picker.value = ""; refresh(); };
    sending.send(file);
  };
  button.addEventListener("click", () => picker.click());
  picker.addEventListener("change", () => upload(picker.files[0]));
  drop.addEventListener("dragover", event => { event.preventDefault(); drop.classList.add("over"); });
  drop.addEventListener("dragleave", () => drop.classList.remove("over"));
  drop.addEventListener("drop", event => {
    event.preventDefault();
    drop.classList.remove("over");
    upload(event.dataTransfer.files[0]);
  });
  form.addEventListener("submit", event => event.preventDefault());
  form.addEventListener("input", refresh);
  form.addEventListener("change", event => { 
    if (event.target === source) return page.open();
    if (!running && !uploading) say("");
    refresh();
  });
  return page;
}

const values = form => {
  const body = {};
  for (const field of form.elements) {
    if (!field.name || (field.type === "radio" && !field.checked)) continue;
    const value = field.type === "checkbox" ? field.checked
      : field.type === "number" || field.type === "range" ? field.valueAsNumber : field.value;
    if (!Number.isNaN(value)) body[field.name] = value;      // blank and not in use: the server has a default
  }
  return body;
};

// ---- video page -------------------------------------------------------------------------------------
const videoPage = makePage("video", {
  list: "videos", unit: "frame",
  request() {
    return {body: {...values(videoPage.form), regions: stage.regions}, extra: {have: [...thumbnails.keys()].slice(-5000)}};
  },
  onClear() {
    thumbnails.clear();
    viewing = null;
    wanted = null;
    stage.clearPicture();
    timeline.show(null);
    enableTransport(false);
    arrange();
    videoPage.find(".moment").textContent = "";
    videoPage.find(".frames").replaceChildren();
    videoPage.find(".headline").textContent = "No results yet";
    videoPage.find(".reasons").textContent = "Draw a region if you need one, set the rules, then click Process.";
    videoPage.find(".advice").hidden = true;
    remember("video", videoPage.source.value);
    stage.setRegions(recall("regions", {})[videoPage.source.value] ?? []);
  },
  async onSource(signal) {
    await call("/api/video/poster", {source: videoPage.source.value}, signal, ({result}) => stage.setPicture(result.image, null));
  },
  onEvent(event, body) {
    if (event.thumbnail !== undefined) {
      thumbnails.set(event.thumbnail, event.image);
      fillThumbnail(event.thumbnail);
    }
    if (event.result) return showVideo(event.result, body);
  },
});
const {find, form: rules} = videoPage;
const toolButtons = videoPage.root.querySelectorAll("button[data-tool]"), MAX_REGIONS = 10;
const views = videoPage.root.querySelectorAll("[name=view]");
let view = recall("view", "list");
const thumbnails = new Map();
let viewing = null;             // the frame on the stage
let processed = null;           // the rules behind the results on screen
let wanted = null, fetching = false;

videoPage.stale = on => find(".frames").classList.toggle("stale", on);

const stage = createStage(find(".stage"), {
  onRegions(regions) {
    const all = recall("regions", {});
    if (regions.length) all[videoPage.source.value] = regions; else delete all[videoPage.source.value];
    remember("regions", all);
    videoPage.refresh();
  },
  onState({tool, selected, drawing, regions}) {
    const motion = rules.elements.require_motion.checked, full = regions.length >= MAX_REGIONS;
    for (const button of toolButtons) {
      button.setAttribute("aria-pressed", button.dataset.tool === tool);
      button.disabled = !motion || (full && button.dataset.tool !== "select");
    }
    find(".delete").disabled = selected < 0;
    find(".show-movement").disabled = !motion;
    find(".tool-hint").textContent = tool === "rectangle" ? "Drag across the picture"
      : tool === "polygon" ? (drawing ? "Click the first point to finish, Esc to cancel" : "Click to place each corner") : "";
    find(".where").textContent = regions.length ? count(regions.length, "region") : "Whole picture";
    find(".region-hint").hidden = regions.length > 0;
    if (find(".regions").children.length !== regions.length)
      find(".regions").replaceChildren(...regions.map((_, i) => {
        const remove = el("button", {type: "button", className: "link", textContent: "Remove", ariaLabel: `Remove region ${i + 1}`});
        remove.addEventListener("click", () => stage.remove(i));
        return el("li", {}, `Region ${i + 1}`, remove);
      }));
  },
});
const timeline = createTimeline(find(".track"), {
  onSeek: time => look({time}),
  onStep: step => stepBy(step),
});
const stepBy = step => { if (viewing) look({frame: viewing.frame + step}); };

/** Show a frame, or the one nearest a time. While one loads only the latest request is remembered. */
async function look(request) {
  wanted = {frame: request.frame, time: request.time, source: videoPage.source.value};
  if (request.time !== undefined) timeline.setMoment(request.time);
  if (fetching) return;
  fetching = true;
  try {
    while (wanted) {
      const now = wanted;
      wanted = null;
      await call("/api/video/frame", now, undefined, ({result}) => {
        if (now.source !== videoPage.source.value || !videoPage.result) return;
        viewing = result;
        stage.setPicture(result.image, {grid: videoPage.result.grid, values: result.change});
        if (!wanted) timeline.setMoment(result.time);
        describeMoment();
      });
    }
  } catch (error) {
    videoPage.say(error.message, true);
  } finally { fetching = false; }
}

function describeMoment() {
  const {result} = videoPage;
  find(".moment").textContent = `${clock(viewing.time)} / ${clock(result.duration)}   Frame ${whole(viewing.frame)}`;
  for (const button of videoPage.root.querySelectorAll(".frames button"))
    if (Number(button.dataset.frame) === viewing.frame) {
      button.setAttribute("aria-current", "true");
      reveal(button);
    } else button.removeAttribute("aria-current");
}

/** Show the frames beside the video, or as a grid in its place. Without frames the video is needed. */
function arrange() {
  const any = videoPage.result?.kept.length > 0;
  for (const choice of views) {
    choice.disabled = !any;
    choice.checked = choice.value === view;
  }
  videoPage.root.classList.toggle("grid", any && view === "grid");
}
function setView(next) {
  view = next;
  remember("view", view);
  arrange();
  scrollTo(0, 0);
  reveal(find(".frames [aria-current]"));
}
/** Bring a frame into view in its list. On small screens the page scrolls instead, and is left alone. */
function reveal(button) {
  const list = find(".frames");
  if (!button || getComputedStyle(list).overflowY !== "auto") return;
  const inner = button.getBoundingClientRect(), outer = list.getBoundingClientRect();
  if (inner.top < outer.top) list.scrollTop -= outer.top - inner.top;
  else if (inner.bottom > outer.bottom) list.scrollTop += inner.bottom - outer.bottom;
}
for (const choice of views) choice.addEventListener("change", () => setView(choice.value));

function enableTransport(on) {
  for (const control of videoPage.root.querySelectorAll(".transport button, .transport select")) control.disabled = !on;
}

function showVideo(result, body) {
  processed = body;
  enableTransport(true);
  const tally = Object.fromEntries(Object.keys(OUTCOMES).map(name => [name, 0]));
  for (const outcome of result.outcomes) tally[outcome]++;
  const perEvent = body.keep_per === "event";
  find(".headline").textContent = result.kept.length ? count(result.kept.length, "frame") : "No frames kept";
  const reasons = Object.entries(OUTCOMES).filter(([name]) => name !== "kept" && tally[name])
    .map(([name, [, label]]) => `${whole(tally[name])} ${label}`);
  const total = result.outcomes.length;
  find(".reasons").textContent = !total ? "Nothing moved enough to count."
    : `${perEvent ? count(total, "motion event") : count(total, "interval")} checked` + (reasons.length ? `: ${reasons.join(", ")}.` : ", all kept.");
  const longest = result.starts.reduce((most, start, i) => Math.max(most, result.ends[i] - start), 0);
  const notice = find(".advice");
  notice.hidden = true;
  if (perEvent && result.duration > 10 && longest > result.duration / 2) {
    notice.textContent = "Movement hardly stops in this video, so it counts as one long event. Draw a region, or keep one frame per interval.";
    notice.hidden = false;
  } else if (!result.kept.length) {
    notice.textContent = "Lower a minimum. The timeline shows where this video’s scores sit.";
    notice.hidden = false;
  }
  find(".frames").replaceChildren(...result.kept.map(frame => {
    const button = el("button", {type: "button"}, el("div", {className: "thumb"}), el("div", {className: "facts"}, el("b", {textContent: clock(frame.time)}),
      el("small", {textContent: `Motion ${short(frame.motion)}%`}), el("small", {textContent: `Sharpness ${Math.round(frame.sharpness)}`})));
    button.dataset.frame = frame.frame;
    button.addEventListener("click", () => {
      look(frame);
      if (videoPage.root.classList.contains("grid")) setView("list");
    });
    return el("li", {}, button);
  }));
  for (const frame of result.kept) fillThumbnail(frame.frame);
  const [width, height] = result.size;
  find(".frames").style.setProperty("--ratio", width / height);
  find(".frames").style.setProperty("--cell", width < height ? "150px" : "220px");
  arrange();
  timeline.show(result);
  showScore();
  if (viewing) describeMoment(); else look(result.kept[0] ?? {frame: 0, time: 0});
  return result.kept.length > 0;
}
function fillThumbnail(frame) {
  const image = thumbnails.get(frame);
  if (image) find(`.frames [data-frame="${frame}"] .thumb`)?.replaceChildren(el("img", {src: image, alt: ""}));
}
function showScore() {
  const name = find(".score").value;
  const minimum = name !== "motion" ? processed[`min_${name}`] : processed.require_motion ? processed.min_area : 0;
  timeline.setScore(name, minimum);
  find(".minimum").hidden = !minimum;
}

/** Keep dependent controls in step. Runs before the form's own change handler reads the values. */
function syncControls() {
  const {require_motion: motion, keep_per: keep, pixel_change: change} = rules.elements;
  if (!motion.checked) keep.value = "interval";
  find(".motion").disabled = !motion.checked;
  find("[name=keep_per][value=event]").disabled = !motion.checked;
  for (const row of videoPage.root.querySelectorAll("[data-for]"))
    row.hidden = row.querySelector("input").disabled = row.dataset.for !== keep.value;
  find(".change-value").textContent = change.value;
  stage.setSensitivity(change.valueAsNumber);
}
function rememberRules() {
  const {source, ...rest} = values(rules);
  remember("rules", rest);
}
rules.addEventListener("change", event => {
  syncControls();
  if (event.target.name === "require_motion") stage.setEnabled(event.target.checked);
  rememberRules();
}, {capture: true});
rules.elements.pixel_change.addEventListener("input", syncControls);
find(".reset").addEventListener("click", () => {
  const source = videoPage.source.value;
  rules.reset();
  videoPage.source.value = source;
  syncControls();
  stage.setEnabled(true);
  rememberRules();
  videoPage.refresh();
});
for (const button of toolButtons)
  button.addEventListener("click", () => stage.setTool(button.dataset.tool));
find(".delete").addEventListener("click", () => stage.remove());
find(".show-movement").addEventListener("change", event => stage.setShowMovement(event.target.checked));
find(".score").addEventListener("change", showScore);
find(".back").addEventListener("click", () => stepBy(-1));
find(".forward").addEventListener("click", () => stepBy(1));
const jump = forward => {
  const kept = videoPage.result?.kept ?? [], at = viewing?.frame ?? -1;
  const target = forward ? kept.find(frame => frame.frame > at) : kept.findLast(frame => frame.frame < at);
  if (target) look(target);
};
find(".previous").addEventListener("click", () => jump(false));
find(".next").addEventListener("click", () => jump(true));

for (const [name, value] of Object.entries(recall("rules", {}))) {
  const field = rules.elements[name];
  if (field?.type === "checkbox") field.checked = value; else if (field && value !== null) field.value = value;
}
syncControls();
stage.setEnabled(rules.elements.require_motion.checked);

// ---- time-series page ----------------------------------------------------------------------------------
const seriesPage = makePage("series", {
  list: "tables", unit: "shard",
  request: () => ({body: values(seriesPage.form)}),
  onClear() {
    seriesPage.find(".content").hidden = true;
    seriesPage.find(".headline").textContent = "No results yet";
    seriesPage.find(".reasons").textContent = "Choose what to score and how many windows to keep, then click Process.";
  },
  async onSource(signal) {
    const {column, time, entity, source} = seriesPage.form.elements;
    await call("/api/series/inspect", {source: source.value}, signal, ({result}) => {
      const before = column.value;
      column.replaceChildren(...result.numeric.map(name => new Option(name, name)));
      if (result.numeric.includes(before)) column.value = before;
      for (const [select, guess] of [[time, result.time], [entity, result.entity]])
        select.replaceChildren(new Option(`Automatic (${guess ?? "none"})`, ""), ...result.columns.map(name => new Option(name, name)));
    });
  },
  onEvent({result}) {
    const {find} = seriesPage;
    find(".content").hidden = false;
    find(".headline").textContent = count(result.selected, "window");
    find(".reasons").textContent = `Chosen from ${whole(result.candidates)} in ${count(result.sessions_total, "session")}.`;
    find(".sessions-title").textContent = result.sessions.length < result.sessions_total
      ? `Kept windows in the first ${result.sessions.length} sessions` : "Kept windows in each session";
    find(".sessions").replaceChildren(...result.sessions.map(session => el("div", {className: "card"},
      el("h4", {textContent: session.name + (session.entities > session.lines.length
        ? ` (${session.lines.length} of ${session.entities} devices shown)` : "")}), el("div", {className: "plot"}))));
    find("tbody").replaceChildren(...result.windows.slice(0, 500).map(item => el("tr", {}, el("td", {textContent: item.session}),
      ...[item.start + 1, item.end, short(item.score)].map(value => el("td", {className: "number", textContent: value})))));
    drawSeries();
    return result.selected > 0;
  },
});
seriesPage.stale = on => seriesPage.find(".content").classList.toggle("stale", on);

function drawSeries() {
  const {result, root, find} = seriesPage;
  if (!result || root.hidden) return;
  histogram(find(".histogram"), result.histogram);
  const all = result.sessions.flatMap(session => session.lines.flatMap(line => line.y));
  const low = all.reduce((a, b) => Math.min(a, b), Infinity), high = all.reduce((a, b) => Math.max(a, b), -Infinity);
  const room = (high - low) * .06;
  root.querySelectorAll(".plot").forEach((plot, i) => {
    const session = result.sessions[i], merged = [];
    for (const [from, to] of session.kept)
      if (merged.length && from <= merged.at(-1)[1]) merged.at(-1)[1] = Math.max(merged.at(-1)[1], to);
      else merged.push([from, to]);
    lineChart(plot, {lines: session.lines, xMax: session.steps, spans: merged, yRange: [low - room, high + room],
                     formatX: step => `row ${whole(Math.min(session.steps, Math.round(step) + 1))}`});
  });
}

// ---- saved results ----------------------------------------------------------------------------------------
async function showSaved() {
  const root = document.getElementById("saved"), status = root.querySelector(".status"), card = root.querySelector(".card");
  try {
    const {runs} = await get("/api/runs");
    status.textContent = runs.length ? "" : "Nothing saved yet. Results appear here after you save frames or a dataset.";
    card.hidden = !runs.length;
    root.querySelector("tbody").replaceChildren(...runs.map(run => el("tr", {},
      el("td", {textContent: run.run}),
      el("td", {textContent: run.kind === "frames" ? "Video frames" : "Dataset"}),
      el("td", {className: "number", textContent: count(run.items, run.kind === "frames" ? "frame" : "shard")}),
      el("td", {className: "number", textContent: bytes(run.bytes)}),
      el("td", {textContent: new Date(run.created).toLocaleString(undefined, {dateStyle: "medium", timeStyle: "short"})}),
      el("td", {className: "number"}, el("a", {href: `/api/download?run=${encodeURIComponent(run.run)}`, textContent: "Download",
                                               ariaLabel: `Download ${run.run}`})))));
  } catch (error) { status.textContent = error.message; }
}

// ---- start --------------------------------------------------------------------------------------------------
const pages = {video: videoPage, series: seriesPage};

async function loadSources(choose = {}) {
  const sources = await get("/api/sources");
  limits.upload = sources.max_upload;
  document.querySelector(".version").textContent = `SDK ${sources.version}`;
  videoPage.setSources(sources.videos, choose.videos);
  seriesPage.setSources(sources.tables, choose.tables);
}
function open() {
  const name = ["series", "saved"].includes(location.hash.slice(1)) ? location.hash.slice(1) : "video";
  for (const page of document.querySelectorAll(".page")) page.hidden = page.id !== name;
  for (const link of document.querySelectorAll(".bar nav a"))
    if (link.hash === `#${name}`) link.setAttribute("aria-current", "page"); else link.removeAttribute("aria-current");
  scrollTo(0, 0);
  if (name === "saved") showSaved();
  else if (!pages[name].started) pages[name].open();
  else if (name === "series") drawSeries();
}
addEventListener("hashchange", open);
// Pick up files added to the data folder while the page was in the background.
addEventListener("focus", async () => {
  await loadSources().catch(() => {});
  for (const page of Object.values(pages)) if (page.started) page.open();      // only if its file has gone
});
let resizing;
addEventListener("resize", () => { clearTimeout(resizing); resizing = setTimeout(drawSeries, 120); });
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => timeline.draw());
loadSources({videos: recall("video")}).then(open, error => {
  open();
  for (const page of Object.values(pages)) page.say(error.message, true);
});
