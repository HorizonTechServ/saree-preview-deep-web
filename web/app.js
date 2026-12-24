"use strict";
const API = (window.SAREE_API || "").replace(/\/$/, "");
const $ = id => document.getElementById(id);
const STORE = "saree-preview";

let categories = [], templates = [], limit = Infinity;   // limit: largest photo the service takes, in bytes
let state = { sarees: [], saree: null, category: "regular", template: "standing" };
let turn = null;                       // the picture being made now
let picture = null;                    // object URL of the picture on screen

try { state = { ...state, ...JSON.parse(localStorage.getItem(STORE)) }; } catch { /* first visit */ }
const save = () => { try { localStorage.setItem(STORE, JSON.stringify(state)); } catch { /* private window */ } };
const current = () => state.sarees.find(s => s.id === state.saree);

async function call(path, options) {
  let r;
  try { r = await fetch(API + path, options); }
  catch (e) {
    if (e.name === "AbortError") throw e;
    throw new Error("The draping service can't be reached. Check that it is running, then try again.");
  }
  if (r.ok) return r;
  const body = await r.json().catch(() => ({}));
  throw Object.assign(new Error(body.error || "The picture could not be made. Try again."), { status: r.status });
}

// Photos are also kept in this browser, because an online service may not keep them between visits.
const kept = new Map();
const shelf = new Promise((done, fail) => {
  const r = indexedDB.open(STORE, 1);
  r.onupgradeneeded = () => r.result.createObjectStore("photos");
  r.onsuccess = () => done(r.result);
  r.onerror = () => fail(r.error);
});
shelf.catch(() => { /* private window: kept until the page closes */ });

async function photos(mode, act) {
  const all = (await shelf).transaction("photos", mode).objectStore("photos"), r = act(all);
  return new Promise((done, fail) => { all.transaction.oncomplete = () => done(r.result); all.transaction.onabort = all.transaction.onerror = () => fail(all.transaction.error); });
}

function keep(id, photo) {
  kept.set(id, photo);
  return photos("readwrite", all => all.put(photo, id)).catch(() => {});
}

async function photoOf(id) {
  return kept.get(id) || await photos("readonly", all => all.get(id)).catch(() => {});
}

// Ask about a saree; when the service no longer has it, ask again with the photo.
async function ask(id, path, method, options) {
  try { return await call(path, options); }
  catch (e) {
    const photo = e.status === 404 && await photoOf(id);
    if (!photo) throw e;
    return call(path, { ...options, method, body: photo });
  }
}

// The same photo, made smaller only if the service would refuse its size.
async function fit(file) {
  if (file.size <= limit) return file;
  const url = URL.createObjectURL(file), img = new Image(), canvas = document.createElement("canvas");
  img.src = url;
  try { await img.decode(); }
  catch { throw new Error("This file is not an image that can be read. Use a JPG, PNG or WebP photo."); }
  finally { URL.revokeObjectURL(url); }
  const pixels = img.naturalWidth * img.naturalHeight;
  for (let size = Math.min(pixels, 16e6); ; size *= .75) {
    const k = Math.sqrt(size / pixels), pen = canvas.getContext("2d");
    canvas.width = Math.round(img.naturalWidth * k); canvas.height = Math.round(img.naturalHeight * k);
    pen.imageSmoothingQuality = "high";
    pen.fillStyle = "#fff"; pen.fillRect(0, 0, canvas.width, canvas.height);
    pen.drawImage(img, 0, 0, canvas.width, canvas.height);
    const small = await new Promise(done => canvas.toBlob(done, "image/jpeg", .9));
    if (!small) throw new Error("This photo is too large for this browser. Use a smaller copy.");
    if (small.size <= limit) return small;
  }
}

function problem(text) {
  $("problem").hidden = !text;
  $("problem").textContent = text || "";
  if (text) $("problem").scrollIntoView({ block: "nearest" });
}

function working(text) {
  $("working").hidden = !text;
  $("working").textContent = text || "";
}

function option(name, value, checked, content, title) {
  const label = document.createElement("label"), input = document.createElement("input");
  Object.assign(input, { type: "radio", name, value, checked });
  if (title) { label.title = title; input.setAttribute("aria-label", title); }
  label.append(input, content);
  return label;
}

function image(src) {
  const i = new Image();
  i.src = API + src; i.alt = ""; i.loading = "lazy";
  return i;
}

function showSarees() {
  $("sarees").querySelectorAll("label:not(.add)").forEach(e => e.remove());
  state.sarees.forEach((s, i) => {
    const small = image(`/api/sarees/${s.id}/photo`);
    small.addEventListener("error", async () => {
      const photo = await photoOf(s.id);
      if (!photo) return;
      small.src = URL.createObjectURL(photo);
      small.onload = () => URL.revokeObjectURL(small.src);
    }, { once: true });
    $("sarees").append(option("saree", s.id, s.id === state.saree, small, s.name || `Saree ${i + 1}`));
  });
  const s = current();
  $("reading").hidden = !s;
  $("invite").hidden = !!s;
  if (s) { $("notes").textContent = (s.notes || []).join("\n"); $("side").value = s.side || ""; }
}

function cut(value) {
  $("compare").value = value;
  $("frame").style.setProperty("--cut", value + "%");
}

function forget(id) {
  state.sarees = state.sarees.filter(s => s.id !== id);
  if (state.saree === id) state.saree = state.sarees[0]?.id || null;
  kept.delete(id);
  photos("readwrite", all => all.delete(id)).catch(() => {});
  save();
}

function address(more) {
  const s = current();
  return "/api/render?" + new URLSearchParams({ saree: s.id, category: state.category, template: state.template, pallu_side: s.side || "", ...more });
}

async function draw() {
  turn?.abort();
  const mine = turn = new AbortController();
  const pose = templates.find(t => t.id === state.template), kind = categories.find(c => c.id === state.category);
  const white = API + `/api/templates/${pose.id}/photo`, s = current();
  $("caption").textContent = s ? `${kind.title}, ${pose.title.toLowerCase()}` : pose.title;
  $("print").disabled = $("jpg").disabled = true;
  if (!s) {
    $("before").src = white; $("before").alt = `White template: ${pose.title}`;
    $("after").hidden = $("compare").hidden = $("line").hidden = $("hint").hidden = true;
    return working("");
  }
  working("Draping the saree");
  try {
    const r = await ask(s.id, address({ width: 1000 }), "POST", { signal: mine.signal });
    const url = URL.createObjectURL(await r.blob());
    if (mine !== turn) return URL.revokeObjectURL(url);
    $("after").src = url;
    $("before").src = white;
    await Promise.allSettled([$("after").decode(), $("before").decode()]);
    if (mine !== turn) return;
    if (picture) URL.revokeObjectURL(picture);
    picture = url;
    $("after").alt = `Saree draped as ${kind.title}: ${pose.title}`;
    $("before").alt = "White template";
    $("after").hidden = $("compare").hidden = $("line").hidden = $("hint").hidden = false;
    $("print").disabled = $("jpg").disabled = false;
    working("");
  } catch (e) {
    if (mine !== turn || e.name === "AbortError") return;
    working("");
    problem(e.message);
    if (e.status === 404) { forget(s.id); showSarees(); draw(); }
  }
}

async function add(files) {
  files = [...files].filter(f => f.type.startsWith("image/"));
  if (!files.length) return problem("Choose a JPG, PNG or WebP photo of the saree.");
  problem("");
  const wrong = [];
  for (const [i, f] of files.entries()) {
    working(files.length > 1 ? `Reading photo ${i + 1} of ${files.length}` : "Reading the photo");
    try {
      const photo = await fit(f), s = await (await call("/api/sarees", { method: "POST", body: photo })).json();
      await keep(s.id, photo);
      state.sarees.unshift({ id: s.id, notes: s.notes, name: f.name });
      state.saree = s.id;
      save(); showSarees();
    } catch (e) { wrong.push(files.length > 1 ? `${f.name}: ${e.message}` : e.message); }
  }
  working("");
  if (wrong.length) problem(wrong.join(" "));
  if (wrong.length < files.length) { cut(0); draw(); }
}

async function download(button, format, width) {
  const label = button.textContent, name = `saree-${state.category}-${state.template}.${format}`;
  button.disabled = true;
  button.textContent = "Making the file";
  problem("");
  try {
    const url = URL.createObjectURL(await (await ask(state.saree, address({ width, format, download: 1 }), "POST")).blob());
    const a = Object.assign(document.createElement("a"), { href: url, download: name });
    document.body.append(a); a.click(); a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 60000);
  } catch (e) { problem(e.message); }
  button.textContent = label;
  button.disabled = $("after").hidden || !$("working").hidden;
}

function listen() {
  $("file").addEventListener("change", e => { const f = [...e.target.files]; e.target.value = ""; if (f.length) add(f); });
  $("compare").addEventListener("input", e => cut(e.target.value));
  $("sarees").addEventListener("change", e => { if (e.target.name === "saree") { state.saree = e.target.value; save(); showSarees(); draw(); } });
  $("categories").addEventListener("change", e => { state.category = e.target.value; save(); draw(); });
  $("poses").addEventListener("change", e => { state.template = e.target.value; save(); draw(); });
  $("print").addEventListener("click", e => download(e.currentTarget, "png", 2400));
  $("jpg").addEventListener("click", e => download(e.currentTarget, "jpg", 2400));
  $("side").addEventListener("change", async e => {
    const s = current();
    s.side = e.target.value; save(); problem("");
    await draw();
    try { s.notes = (await (await ask(s.id, `/api/sarees/${s.id}?pallu_side=${s.side}`, "PUT")).json()).notes; save(); if (s === current()) showSarees(); }
    catch { /* the picture already reported it */ }
  });
  $("remove").addEventListener("click", async () => {
    const s = current();
    try { await call(`/api/sarees/${s.id}`, { method: "DELETE" }); }
    catch (e) { if (e.status !== 404) return problem(e.message); }
    forget(s.id); showSarees(); draw();
  });
  let depth = 0;
  addEventListener("dragenter", e => { e.preventDefault(); depth++; document.body.classList.add("dropping"); });
  addEventListener("dragleave", () => { if (--depth <= 0) { depth = 0; document.body.classList.remove("dropping"); } });
  addEventListener("dragover", e => e.preventDefault());
  addEventListener("drop", e => { e.preventDefault(); depth = 0; document.body.classList.remove("dropping"); add(e.dataTransfer.files); });
}

(async () => {
  try {
    let limits;
    [categories, templates, limits] = await Promise.all(["categories", "templates", "limits"].map(n => call("/api/" + n).then(r => r.json())));
    limit = limits.upload;
  } catch (e) { return problem(e.message); }
  if (!categories.some(c => c.id === state.category)) state.category = categories[0].id;
  if (!templates.some(t => t.id === state.template)) state.template = templates[0].id;
  if (!current()) state.saree = state.sarees[0]?.id || null;
  $("categories").append(...categories.map(c => option("category", c.id, c.id === state.category, c.title.replace(/ Saree$/, ""))));
  $("poses").append(...templates.map(t => option("pose", t.id, t.id === state.template, image(`/api/templates/${t.id}/photo`), t.title)));
  listen(); showSarees(); draw();
})();
