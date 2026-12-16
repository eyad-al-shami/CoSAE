/**
 * CoSAE project page. Fills the page from `window.COSAE`, which `build_assets.py` writes to
 * `assets/data.js`. No libraries and no build step.
 *
 * Model keys in the data: `plain` = Vanilla MSAE, `monoloss` = MonoLoss MSAE, `spatial` = CoSAE.
 * Each block below handles one section of `index.html` and runs once when the page loads.
 */
"use strict";

const DATA = window.COSAE;
const MODELS = ["plain", "monoloss", "spatial"];
const NAMES = { plain: "Vanilla MSAE", monoloss: "MonoLoss MSAE", spatial: "CoSAE" };
const REDUCED_MOTION = matchMedia("(prefers-reduced-motion: reduce)").matches;

/** Find an element by id. @param {string} id @returns {HTMLElement} */
const byId = (id) => document.getElementById(id);

/**
 * Create an element.
 * @param {string} tag HTML tag name.
 * @param {Object} props Properties to set, for example `className` or `textContent`.
 * @param {...(Node|string)} children Child nodes or plain text.
 * @returns {HTMLElement}
 */
function el(tag, props = {}, ...children) {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children);
  return node;
}

/** Small color square of a model. @param {string} model @returns {HTMLElement} */
function key(model) {
  const node = el("span", { className: "key" });
  node.style.background = `var(--${model})`;
  return node;
}

/**
 * Fill `box` with buttons of which exactly one is pressed.
 * @param {HTMLElement} box Container.
 * @param {Array<Node|string>} contents Content of each button.
 * @param {(index: number) => void} onPick Called with the index of the chosen button, and once
 *   at the start with 0.
 */
function choice(box, contents, onPick) {
  const buttons = contents.map((content, index) => {
    const button = el("button", { type: "button" }, content);
    button.addEventListener("click", () => pick(index));
    return button;
  });
  const pick = (index) => {
    buttons.forEach((b, i) => b.setAttribute("aria-pressed", i === index));
    onPick(index);
  };
  box.replaceChildren(...buttons);
  pick(0);
}

/**
 * Play an animation that is described by a function of time. It runs only while the middle of the
 * screen shows `box`, and gets a button to pause, continue or replay it. With "reduced motion"
 * switched on in the system, it starts as the finished picture and plays only on request.
 * @param {HTMLElement} box Element to watch. The button is placed right after it.
 * @param {Object} options
 * @param {() => number} options.length Duration in seconds.
 * @param {number} [options.rest] Time of the finished picture. Default is the end.
 * @param {boolean} [options.loop] Start again after the end.
 * @param {(t: number) => void} options.draw Shows the state at `t` seconds.
 * @returns {{restart: () => void}} `restart` plays from the beginning.
 */
function film(box, { length, rest, loop = false, draw }) {
  const ICONS = { pause: "M5 3h3v10H5zM9 3h3v10H9z", play: "M5 3l8 5-8 5z", replay: "M8 3V0L4 4l4 4V5a4 4 0 1 1-4 4H2a6 6 0 1 0 6-6z" };
  const button = el("button", { type: "button", className: "player" });
  box.after(button);
  let time = 0;
  let last = null;
  let visible = false;
  let paused = REDUCED_MOTION;

  const ended = () => !loop && time >= length();
  const label = () => {
    const [icon, text] = ended() ? ["replay", "Play again"] : paused ? ["play", "Play"] : ["pause", "Pause"];
    if (button.title === text) return;
    button.innerHTML = `<svg viewBox="0 0 16 16" width="16" height="16" aria-hidden="true"><path fill="currentColor" d="${ICONS[icon]}"/></svg>`;
    button.title = text;
    button.setAttribute("aria-label", `${text} animation`);
  };
  const step = (now) => {
    if (paused || !visible || ended()) {
      last = null;
      label();
      return;
    }
    if (last !== null) time += Math.min(0.1, (now - last) / 1000);
    last = now;
    time = loop ? time % length() : Math.min(time, length());
    draw(time);
    requestAnimationFrame(step);
  };
  const run = () => {
    label();
    if (last === null) requestAnimationFrame(step);
  };
  const restart = () => {
    paused = paused && REDUCED_MOTION;
    time = paused ? rest ?? length() : 0;
    draw(time);
    run();
  };
  button.addEventListener("click", () => {
    if (ended()) {
      time = 0;
      paused = false;
    } else {
      paused = !paused;
    }
    run();
  });
  new IntersectionObserver(([entry]) => {
    visible = entry.isIntersecting;
    if (visible) run();
  }, { rootMargin: "-30% 0px -30% 0px" }).observe(box);
  restart();
  return { restart };
}

/** Progress from 0 to 1 between two times, slow at both ends. */
const ramp = (t, start, duration) => {
  const p = Math.min(1, Math.max(0, (t - start) / duration));
  return p * p * (3 - 2 * p);
};

/* ---------------------------------------------------------------- teaser */
{
  const grid = DATA.grid;
  const rows = { photos: byId("hero-photos"), baseline: byId("hero-baseline"), cosae: byId("hero-cosae") };
  const photos = [0, 1, 2].map(() => el("img"));
  let shown = { hero: 0, baseline: "plain" };

  /** A 14 x 14 pixel canvas that fades from its current patch colors to new ones. */
  class Mosaic {
    constructor() {
      this.canvas = el("canvas", { width: grid, height: grid });
      this.context = this.canvas.getContext("2d");
      this.colors = null;
      this.frame = 0;
    }

    /** @param {string[]} hexColors 196 colors as "rrggbb", row by row. */
    show(hexColors) {
      const goal = hexColors.flatMap((h) => [0, 2, 4].map((i) => parseInt(h.slice(i, i + 2), 16)));
      const start = this.colors ?? goal;
      const began = performance.now();
      const length = REDUCED_MOTION || !this.colors ? 0 : 450;
      cancelAnimationFrame(this.frame);
      const step = (now) => {
        const t = length ? Math.min(1, Math.max(0, (now - began) / length)) : 1;
        this.colors = goal.map((value, i) => start[i] + (value - start[i]) * t);
        const image = this.context.createImageData(grid, grid);
        for (let p = 0; p < grid * grid; p++) {
          image.data.set([...this.colors.slice(3 * p, 3 * p + 3), 255], 4 * p);
        }
        this.context.putImageData(image, 0, 0);
        if (t < 1) this.frame = requestAnimationFrame(step);
      };
      step(began);
    }
  }

  const mosaics = { baseline: [0, 1, 2].map(() => new Mosaic()), cosae: [0, 1, 2].map(() => new Mosaic()) };
  const markers = [[], [], []];
  for (const [name, row] of Object.entries(rows)) {
    for (let i = 0; i < 3; i++) {
      const marker = el("div", { className: "marker", hidden: true });
      markers[i].push(marker);
      const tile = el("div", { className: "tile" }, name === "photos" ? photos[i] : mosaics[name][i].canvas, marker);
      // Outline the patch under the pointer in all three rows of this column.
      tile.addEventListener("pointermove", (event) => {
        const box = tile.getBoundingClientRect();
        const cell = (offset, size) => Math.min(grid - 1, Math.max(0, Math.floor((offset / size) * grid)));
        const left = cell(event.clientX - box.left, box.width);
        const top = cell(event.clientY - box.top, box.height);
        for (const m of markers[i]) {
          m.hidden = false;
          m.style.left = `${(100 * left) / grid}%`;
          m.style.top = `${(100 * top) / grid}%`;
        }
      });
      tile.addEventListener("pointerleave", () => markers[i].forEach((m) => (m.hidden = true)));
      row.append(tile);
    }
  }

  const draw = () => {
    const hero = DATA.hero[shown.hero];
    for (let i = 0; i < 3; i++) {
      photos[i].src = hero.photos[i];
      photos[i].alt = `${hero.title}, photo ${i + 1}`;
      mosaics.baseline[i].show(hero.tiles[shown.baseline][i]);
      mosaics.cosae[i].show(hero.tiles.spatial[i]);
    }
  };
  choice(byId("hero-classes"), DATA.hero.map((h) => h.title), (i) => { shown.hero = i; draw(); });
  choice(byId("hero-baselines"), [NAMES.plain, NAMES.monoloss], (i) => { shown.baseline = MODELS[i]; draw(); });
}

/* ---------------------------------------------------------------- method animation */
{
  const box = byId("method-figure");
  box.innerHTML = DATA.method;
  const part = (name) => byId(`m-${name}`);
  const texts = [...byId("method-texts").children];

  /** When each part of the figure appears, in seconds. */
  const SHOW = {
    "mark-i": 0.4, "mark-j": 0.7, "mark-k": 1.0,
    "arrow-backbone": 1.4, backbone: 1.6, "arrow-x": 1.9, encoder: 2.2, "arrow-codes": 2.5,
    "row-i": 2.8, "row-j": 3.1, "row-k": 3.4, prefixes: 3.8, decoder: 4.1, output: 4.4, rec: 4.7,
    "arrow-teacher": 5.8, teacher: 6.0, panel: 6.0, "arrow-v": 6.4, affinity: 6.7, "arrow-gamma": 8.2,
    decision: 8.5, related: 9.2, "arrow-loss": 10.2, axis: 10.5, sij: 10.8, sik: 10.8, sem: 10.5,
    "sij-arrow": 11.4, links: 13.2, "sik-arrow": 13.6,
  };
  const END = 22; // everything fades out in the last 0.6 seconds, then the loop starts again
  const REST = END - 0.7;
  /** Which of the three texts below the figure is being shown: [start, end] in seconds. */
  const TEXT_TIMES = [[5.8, 10.2], [10.2, 15.6], [15.8, 18.2]];

  const shown = Object.entries(SHOW).map(([name, start]) => ({ node: part(name), start }));
  const cells = ["affinity", "decision"].flatMap((name) =>
    [...part(name).querySelectorAll("[data-ring]")].map((node) => ({ node, start: SHOW[name] + 0.1 * node.dataset.ring })),
  );
  // Codes of related patches move together, codes of unrelated patches move apart.
  const slides = [["row-j", 11.6], ["row-k", 13.8]].flatMap(([row, start]) =>
    [...part(row).querySelectorAll(".active")].map((node, i) => ({ node, start: start + 0.25 * i, duration: 0.6 })),
  );
  slides.push(...["sij-arrow", "sik-arrow"].map((name) => ({ node: part(name), start: SHOW[name], duration: 1.6 })));

  /** On a phone the figure is wider than the screen. Share of the way to the right edge at `t`. */
  const camera = (t) => ramp(t, 2.2, 0.8) - ramp(t, 5.2, 0.6) + ramp(t, 8, 0.7) - ramp(t, END - 0.6, 0.6);
  let cameraAt = 0;

  /** Set an attribute only when it changes, since most parts rest most of the time. */
  const set = (node, name, value) => {
    if (node.getAttribute(name) !== value) node.setAttribute(name, value);
  };
  const draw = (t) => {
    const stay = 1 - ramp(t, END - 0.6, 0.6);
    for (const { node, start } of shown) set(node, "opacity", (ramp(t, start, 0.4) * stay).toFixed(2));
    for (const { node, start } of cells) set(node, "opacity", ramp(t, start, 0.25).toFixed(2));
    for (const { node, start, duration } of slides) {
      set(node, "transform", `translate(${(node.dataset.shift * (1 - ramp(t, start, duration))).toFixed(2)} 0)`);
    }
    const [from, to] = TEXT_TIMES[2];
    set(part("free"), "opacity", (ramp(t, from, 0.4) * (1 - ramp(t, to - 0.2, 0.4))).toFixed(2));
    TEXT_TIMES.forEach(([a, b], i) => texts[i].classList.toggle("now", t >= a && t < b));
    if (camera(t) !== cameraAt) {
      cameraAt = camera(t);
      box.scrollLeft = cameraAt * (box.scrollWidth - box.clientWidth);
    }
  };
  film(box, { length: () => END, rest: REST, loop: true, draw });
}

/* ---------------------------------------------------------------- mask explorer */
{
  /** Show the four panels for one object of one scene. */
  const showObject = (scene, label) => {
    const best = Math.max(...MODELS.map((m) => label.iou[m]));
    const panels = ["gt", ...MODELS].map((model) => {
      const title = el("div", { className: "panel-title" });
      if (model === "gt") title.append("Ground truth");
      else title.append(key(model), NAMES[model]);
      const frame = el(
        "div", { className: "frame" },
        el("img", { src: scene.image, alt: "" }),
        el("img", { src: label.mask[model], alt: `${model === "gt" ? "Ground truth" : NAMES[model]} mask for ${label.name}` }),
      );
      const panel = el("div", {}, title, frame);
      if (model !== "gt") {
        const iou = label.iou[model];
        const line = el("div", { className: "iou" }, el("b", { textContent: Math.round(iou) }), el("span", { textContent: "IoU" }));
        if (iou === best) line.append(el("span", { className: "best", textContent: "best fit" }));
        const bar = el("i");
        bar.style.cssText = `width:${iou}%;background:var(--${model})`;
        panel.append(line, el("div", { className: "track" }, bar));
      }
      return panel;
    });
    byId("scene-panels").replaceChildren(...panels);
  };

  const thumbs = DATA.scenes.map((s) => el("img", { src: s.image, alt: s.title }));
  choice(byId("scene-thumbs"), thumbs, (i) => {
    const scene = DATA.scenes[i];
    choice(byId("scene-labels"), scene.labels.map((l) => l.name), (j) => showObject(scene, scene.labels[j]));
  });

  const winsAll = (s) => s.labels.every((l) => l.iou.spatial > l.iou.plain && l.iou.spatial > l.iou.monoloss);
  const wins = DATA.scenes.filter(winsAll).length;
  byId("scene-note").textContent =
    `We picked these ${DATA.scenes.length} scenes by hand from COCO-Stuff and VOC, mostly from scenes where CoSAE does well. ` +
    `It wins on every object in ${wins} of them. In the other ${DATA.scenes.length - wins}, a baseline is better on at least one object. ` +
    "The averages over full datasets are further down.";
}

/* ---------------------------------------------------------------- result charts */

/**
 * Fill a table.
 * @param {HTMLElement} table
 * @param {string[]} head Column titles.
 * @param {Array<Array<string|number>>} rows Cell texts, first cell is the row title.
 */
function fillTable(table, head, rows) {
  const cells = (tag, values) => el("tr", {}, ...values.map((v) => el(tag, { textContent: v })));
  table.replaceChildren(el("thead", {}, cells("th", head)), el("tbody", {}, ...rows.map((r) => cells("td", r))));
}

{
  const { consistency, locality, ...single } = DATA.results;
  byId("legend").append(...MODELS.map((m) => el("li", {}, key(m), NAMES[m])));

  /**
   * One dataset with one bar per model.
   * @param {string} title Dataset name.
   * @param {number} max Value at the right edge of the chart.
   * @param {(model: string) => {from: number, to: number}} range Bar ends of a model.
   * @param {number} digits Decimals of the printed values.
   */
  const group = (title, max, range, digits = 1) => {
    const rows = MODELS.map((model) => {
      const { from, to } = range(model);
      const bar = el("i", { className: from ? "range" : "" });
      bar.style.cssText = `left:${(100 * from) / max}%;width:${(100 * (to - from)) / max}%;background:var(--${model})`;
      const end = el("span", { textContent: to.toFixed(digits) });
      end.style.cssText = `left:calc(${(100 * to) / max}% + 6px)`;
      const row = el("div", { className: model === "spatial" ? "bar-row ours" : "bar-row" }, bar, end);
      if (from) {
        const start = el("span", { textContent: from.toFixed(digits) });
        start.style.cssText = `right:calc(${100 - (100 * from) / max}% + 6px)`;
        row.append(start);
      }
      return row;
    });
    return el("div", { className: "group" }, el("h4", { textContent: title }), ...rows);
  };
  byId("chart-consistency").append(
    ...consistency.map((d) => group(d.dataset, 66, (m) => ({ from: d.rest[m], to: d.same[m] }))),
  );
  byId("chart-locality").append(
    ...locality.map((d) => group(d.dataset, 82, (m) => ({ from: 0, to: d.locality[m] }))),
  );
  byId("chart-stability").append(
    group("Mean over six pairs of runs", 1, (m) => ({ from: 0, to: single.stability[m] }), 2),
  );
  byId("chart-c2").append(
    group("Judged by DINOv2", 0.34, (m) => ({ from: 0, to: single.c2_dinov2[m] }), 2),
    group("Judged by TIPSv2", 0.34, (m) => ({ from: 0, to: single.c2_tipsv2[m] }), 2),
  );
  choice(byId("concept-names"), DATA.concepts.map((c) => c.name), (i) => {
    const { id, name, image } = DATA.concepts[i];
    Object.assign(byId("concept-image"), { src: image, alt: `Eight images where CoSAE concept ${id} (${name}) is most active` });
  });

  const line = (title, values, digits) => [title, ...MODELS.map((m) => values[m].toFixed(digits))];
  fillTable(byId("results-table"), ["", ...MODELS.map((m) => NAMES[m])], [
    ...consistency.flatMap((d) => [
      line(`Same label similarity, ${d.dataset} (higher is better)`, d.same, 2),
      line(`Rest of image similarity, ${d.dataset} (lower is better)`, d.rest, 2),
    ]),
    ...locality.map((d) => line(`Locality, ${d.dataset}`, d.locality, 2)),
    ...locality.map((d) => line(`Locality consistency, ${d.dataset}`, d.consistency, 2)),
    line("Concept consistency C², DINOv2", single.c2_dinov2, 2),
    line("Concept consistency C², TIPSv2", single.c2_tipsv2, 2),
    line("Decoder stability", single.stability, 2),
  ]);
}

/* ---------------------------------------------------------------- steering examples */
{
  /** Build the paragraphs of a caption with marked words. */
  const caption = (paragraphs) =>
    paragraphs.map((pieces) =>
      el("p", {}, ...pieces.map(([kind, text]) => (kind === "text" ? text : el("mark", { className: kind, textContent: text })))),
    );

  const CHARACTERS_PER_SECOND = 110;

  /**
   * Build the column of one model: list of the other objects, then the new caption.
   * @returns {{node: HTMLElement, length: number, draw: (t: number) => void}} `draw` shows the
   *   caption as typed up to `t` seconds. An object is ticked when the caption names it, and what
   *   is left is settled when the caption ends. Hidden text keeps its space, so nothing jumps.
   */
  const column = (example, model) => {
    const { dropped, caption: text } = example[model];
    const total = example.context.length;
    const items = example.context.map((name) => ({ name, node: el("li", { textContent: name }), named: Infinity }));
    const count = el("strong");
    const pieces = [];
    let length = 0;
    const paragraphs = text.map((parts) =>
      el("p", {}, ...parts.map(([kind, words]) => {
        const typed = el("span");
        const rest = el("span", { className: "untyped" });
        pieces.push({ words, start: length, typed, rest });
        length += words.length;
        const item = kind === "context" && items.find((o) => words.toLowerCase().startsWith(o.name));
        if (item) item.named = Math.min(item.named, length);
        return kind === "text" ? el("span", {}, typed, rest) : el("mark", { className: kind }, typed, rest);
      })),
    );
    const draw = (t) => {
      const at = Math.floor(t * CHARACTERS_PER_SECOND);
      for (const { words, start, typed, rest } of pieces) {
        const n = Math.min(words.length, Math.max(0, at - start));
        if (typed.textContent.length === n && rest.textContent.length === words.length - n) continue;
        typed.textContent = words.slice(0, n);
        rest.textContent = words.slice(n);
        typed.parentNode.classList.toggle("waiting", n === 0);
      }
      let kept = 0;
      for (const { name, node, named } of items) {
        const lost = dropped.includes(name);
        const settled = at >= length || (!lost && at >= named);
        if (settled && !lost) kept++;
        node.className = settled ? (lost ? "lost" : "kept-object") : "";
      }
      count.textContent = `Keeps ${kept} of ${total} other objects`;
    };
    const list = el("div", { className: "kept" }, count, el("ul", {}, ...items.map((o) => o.node)));
    const node = el("div", { className: "text" }, el("h3", {}, key(model), NAMES[model]), list, ...paragraphs);
    return { node, length: length / CHARACTERS_PER_SECOND, draw };
  };

  const box = byId("steering-example");
  let columns = [];
  const typing = film(box, {
    length: () => Math.max(0, ...columns.map((c) => c.length)) + 0.1,
    draw: (t) => columns.forEach((c) => c.draw(t)),
  });
  const titles = DATA.steering.map((e) => `Remove the ${e.target}`);
  choice(byId("steering-tabs"), titles, (i) => {
    const example = DATA.steering[i];
    columns = [column(example, "plain"), column(example, "spatial")];
    box.replaceChildren(
      el("div", {}, el("img", { src: example.photo, alt: `Photo with a ${example.target}`, width: 336, height: 336 })),
      el("div", { className: "text" }, el("h3", { textContent: "Original caption" }), ...caption(example.original)),
      ...columns.map((c) => c.node),
    );
    typing.restart();
  });
}

/* ---------------------------------------------------------------- steering trade-off plot */
{
  const { budgets, ...curves } = DATA.tradeoff;
  const models = ["plain", "spatial"];
  const box = byId("chart-tradeoff");
  const tooltip = el("div", { className: "tooltip", hidden: true });

  // The three large numbers, at the budget of the examples.
  const at = budgets.indexOf(80);
  const percent = (value) => `${Math.round(value)} %`;
  const stats = [
    ["Object removed", "suppression", percent, "higher is better"],
    ["Other objects kept", "context", percent, "higher is better"],
    ["Concepts switched off", "zeroed", String, "fewer is better"],
  ];
  byId("steering-stats").append(...stats.map(([title, name, format, hint]) => el(
    "div", {},
    el("h3", { textContent: title }), el("span", { className: "hint", textContent: hint }),
    el("p", { className: "ours" }, el("b", { textContent: format(curves.spatial[name][at]) }), key("spatial"), NAMES.spatial),
    el("p", {}, el("b", { textContent: format(curves.plain[name][at]) }), key("plain"), NAMES.plain),
  )));

  /** Create an SVG element with attributes. */
  const svg = (tag, attributes, text = "") => {
    const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [name, value] of Object.entries(attributes)) node.setAttribute(name, value);
    node.textContent = text;
    return node;
  };

  /** Draw the plot for the current width of its box. */
  const draw = () => {
    const width = box.clientWidth;
    const height = Math.min(440, Math.max(320, width * 0.62));
    const pad = { left: 46, right: 16, top: 34, bottom: 48 };
    const x = (v) => pad.left + ((v - 60) / 40) * (width - pad.left - pad.right);
    const y = (v) => height - pad.bottom - (v / 80) * (height - pad.top - pad.bottom);
    const root = svg("svg", { viewBox: `0 0 ${width} ${height}`, role: "img", "aria-label": "Target removed against other objects kept, for Vanilla MSAE and CoSAE. The same values are in the table below." });

    for (const v of [0, 20, 40, 60, 80]) {
      root.append(svg("line", { x1: pad.left, x2: width - pad.right, y1: y(v), y2: y(v), stroke: "var(--line)" }));
      root.append(svg("text", { x: pad.left - 8, y: y(v) + 5, "text-anchor": "end" }, v));
    }
    for (const v of [60, 70, 80, 90, 100]) root.append(svg("text", { x: x(v), y: height - pad.bottom + 20, "text-anchor": "middle" }, v));
    root.append(svg("text", { x: (pad.left + width - pad.right) / 2, y: height - 6, "text-anchor": "middle" }, "Other objects kept (%)"));
    root.append(svg("text", { x: 0, y: 14 }, "Object removed (%)"));

    const rings = models.map(() => svg("circle", { r: 9, fill: "none", "stroke-width": 2, visibility: "hidden" }));
    models.forEach((model, k) => {
      const curve = curves[model];
      const points = budgets.map((_, i) => [x(curve.context[i]), y(curve.suppression[i])]);
      root.append(svg("polyline", { points: points.join(" "), fill: "none", stroke: `var(--${model})`, "stroke-width": 2, "stroke-linejoin": "round" }));
      for (const [cx, cy] of points) root.append(svg("circle", { cx, cy, r: 5, fill: `var(--${model})`, stroke: "var(--ground)", "stroke-width": 2 }));
      rings[k].setAttribute("stroke", `var(--${model})`);
      const side = model === "spatial" ? { dx: 12, dy: -6, anchor: "start" } : { dx: -12, dy: 18, anchor: "end" };
      const label = (i, text, className) =>
        root.append(svg("text", { x: points[i][0] + side.dx, y: points[i][1] + side.dy, "text-anchor": side.anchor, class: className }, text));
      label(5, NAMES[model], "strong");
      label(4, `${curve.zeroed[4]} concepts`, "");
    });
    root.append(...rings);

    /** Show the values of both models at budget `i`. */
    const inspect = (i) => {
      models.forEach((model, k) => {
        rings[k].setAttribute("cx", x(curves[model].context[i]));
        rings[k].setAttribute("cy", y(curves[model].suppression[i]));
        rings[k].setAttribute("visibility", "visible");
      });
      tooltip.replaceChildren(
        el("strong", { textContent: `${budgets[i]} % of the evidence` }),
        ...models.map((model) => {
          const mark = el("span", { className: "line" });
          mark.style.background = `var(--${model})`;
          const c = curves[model];
          return el("div", {}, mark, el("span", {}, el("strong", { textContent: NAMES[model] }), el("br"),
            `${c.zeroed[i]} concepts off`, el("br"), `removed ${c.suppression[i]} %, kept ${c.context[i]} %`));
        }),
      );
      tooltip.hidden = false;
      // The curves leave the lower left corner empty, so the box sits there and covers nothing.
      tooltip.style.left = `${pad.left + 8}px`;
      tooltip.style.bottom = `${pad.bottom + 8}px`;
    };
    const hide = () => {
      tooltip.hidden = true;
      rings.forEach((r) => r.setAttribute("visibility", "hidden"));
    };
    root.addEventListener("pointermove", (event) => {
      const frame = root.getBoundingClientRect();
      const distance = (model, i) =>
        Math.hypot(x(curves[model].context[i]) - event.clientX + frame.left, y(curves[model].suppression[i]) - event.clientY + frame.top);
      const nearest = budgets
        .map((_, i) => [Math.min(...models.map((m) => distance(m, i))), i])
        .reduce((a, b) => (b[0] < a[0] ? b : a));
      inspect(nearest[1]);
    });
    root.addEventListener("pointerleave", hide);
    hide();
    box.replaceChildren(root, tooltip);
  };
  new ResizeObserver(draw).observe(box);

  fillTable(
    byId("tradeoff-table"),
    ["Share of evidence", ...models.flatMap((m) => [`${NAMES[m]}, concepts off`, "object removed (%)", "others kept (%)"])],
    budgets.map((b, i) => [`${b} %`, ...models.flatMap((m) => [curves[m].zeroed[i], curves[m].suppression[i].toFixed(1), curves[m].context[i].toFixed(1)])]),
  );
}

/* ---------------------------------------------------------------- citation */
byId("copy-bibtex").addEventListener("click", async (event) => {
  await navigator.clipboard.writeText(byId("bibtex").textContent);
  event.target.textContent = "Copied";
  setTimeout(() => (event.target.textContent = "Copy"), 1500);
});
