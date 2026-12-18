// Small helpers. File and column names are untrusted, so text is only ever set as text.
export const el = (tag, props = {}, ...children) => {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children);
  return node;
};
export const svg = (tag, attributes = {}, text) => {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [name, value] of Object.entries(attributes)) node.setAttribute(name, value);
  if (text !== undefined) node.textContent = text;
  return node;
};
export const css = name => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
export const clamp = (value, low, high) => Math.min(high, Math.max(low, value));
export const whole = n => n.toLocaleString("en");
export const count = (n, one, many = `${one}s`) => `${whole(n)} ${n === 1 ? one : many}`;
export const short = value => Number(value.toPrecision(3)).toLocaleString("en", {maximumFractionDigits: 4});
export const clock = (seconds, tenths = true) => {
  const total = Math.floor(seconds * 10 + 1e-6), s = Math.floor(total / 10);
  const pad = n => String(n).padStart(2, "0");
  const hours = Math.floor(s / 3600), minutes = Math.floor(s / 60) % 60;
  return (hours ? `${hours}:${pad(minutes)}` : minutes) + `:${pad(s % 60)}` + (tenths ? `.${total % 10}` : "");
};
export const bytes = n => n < 1e6 ? `${Math.max(1, Math.round(n / 1e3))} KB`
  : n < 1e9 ? `${(n / 1e6).toFixed(1)} MB` : `${(n / 1e9).toFixed(1)} GB`;

const tip = document.getElementById("tip");
export const showTip = (event, text) => {
  tip.textContent = text;
  tip.hidden = false;
  tip.style.left = `${clamp(event.clientX + 14, 8, innerWidth - tip.offsetWidth - 8)}px`;
  tip.style.top = `${Math.max(8, event.clientY - tip.offsetHeight - 12)}px`;
};
export const hideTip = () => { tip.hidden = true; };

const NO_ANSWER = "The server did not answer. Is the container still running?";

/** Read one JSON object. Proxies and error pages send other things, so explain those plainly. */
export function answer(text, status) {
  let reply = null;
  try { reply = JSON.parse(text); } catch { /* explained below */ }
  if (typeof reply?.error === "string") throw new Error(reply.error);
  if (reply === null || typeof reply !== "object" || status >= 400)
    throw new Error(`The server sent a reply this page cannot read (HTTP ${status}). If you use a proxy, check it.`);
  return reply;
}

/** GET a JSON object. */
export async function get(url) {
  const reply = await fetch(url).catch(() => { throw new Error(NO_ANSWER); });
  return answer(await reply.text(), reply.status);
}

/** POST a request and pass each JSON line of the reply to onEvent. */
export async function call(url, body, signal, onEvent) {
  const reply = await fetch(url, {method: "POST", signal, body: JSON.stringify(body),
                                  headers: {"Content-Type": "application/json"}}).catch(error => {
    if (error.name === "AbortError") throw error;
    throw new Error(NO_ANSWER);
  });
  if (!reply.ok) answer(await reply.text(), reply.status);      // always throws
  const reader = reply.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "", finished = false;
  const receive = line => {
    const event = answer(line, reply.status);
    finished ||= "result" in event || "saved" in event;
    onEvent(event);
  };
  for (;;) {
    const {value, done} = await reader.read();
    if (done) break;
    const lines = (buffer + value).split("\n");
    buffer = lines.pop();
    lines.forEach(receive);
  }
  if (buffer.trim()) receive(buffer);
  if (!finished) throw new Error("The server stopped before it finished. Try again.");
}

/** Remember things between visits; a browser that blocks storage just forgets them. */
export const recall = (key, fallback) => {
  try { return JSON.parse(localStorage.getItem(`kuration.${key}`)) ?? fallback; } catch { return fallback; }
};
export const remember = (key, value) => {
  try { localStorage.setItem(`kuration.${key}`, JSON.stringify(value)); } catch { /* not essential */ }
};
