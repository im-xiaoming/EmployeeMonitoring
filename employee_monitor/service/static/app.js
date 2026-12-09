// Dashboard: pick a source (CCTV / uploaded video / webcam) and an analysis method, watch the annotated stream.
(() => {
  const $ = (id) => document.getElementById(id);
  const img = $("stream");
  const POLL_MS = 3000;
  const LABELS = { offline: "Signal lost, reconnecting…", starting: "Starting (loading models)…", error: "Error" };

  let key = "";
  try { key = localStorage.getItem("monitor-api-key") || ""; } catch {}
  let tab = "cctv";
  let selected = { cctv: "", upload: "", webcam: "" };
  let cams = [];
  let busy = false;
  let view = "monitor";
  let settingsId = "";

  const url = (path, params = {}) => {
    const q = new URLSearchParams(params);
    if (key) q.set("key", key);
    return q.toString() ? `${path}?${q}` : path;
  };

  async function api(path, { method = "GET", params, json } = {}) {
    const init = { method, cache: "no-store" };
    if (json !== undefined) Object.assign(init, { body: JSON.stringify(json), headers: { "Content-Type": "application/json" } });
    const res = await fetch(url(path, params), init);
    if (res.status === 401) {
      $("key-input").value = key;
      if (!$("key-dialog").open) $("key-dialog").showModal();
      throw new Error("API key required");
    }
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.detail || `Error ${res.status}`);
    return data;
  }

  function setStatus(text, mode = "") {
    $("status").textContent = text;
    $("status").className = `status ${mode}`;
  }

  function showMessage(text) {
    img.hidden = true;
    img.removeAttribute("src"); // closes the MJPEG connection
    $("placeholder").textContent = text;
    $("placeholder").hidden = false;
  }

  // Setting the same src again would reopen the MJPEG connection, so only set it when it changes.
  function showStream(id) {
    const src = url(`/cameras/${encodeURIComponent(id)}/stream.mjpg`);
    if (img.getAttribute("src") === src) return;
    img.src = src;
    img.hidden = false;
    $("placeholder").hidden = true;
  }

  function fillSelect(select, list, value) {
    const sig = list.map((c) => c.id + c.name).join("|");
    if (select.dataset.sig !== sig) {
      select.replaceChildren(...list.map((c) => new Option(c.name, c.id)));
      select.dataset.sig = sig;
    }
    select.value = value;
    select.disabled = !list.length;
  }

  const showHint = () => {
    $("mode-hint").textContent = $("mode-select").value === "worksight" ? "WorkSight labels about one person every 1.5 s on CPU." : "";
  };

  const current = () => cams.find((c) => c.id === selected[tab]);

  function render() {
    for (const kind of ["cctv", "upload"]) {
      const list = cams.filter((c) => c.kind === kind);
      if (!list.some((c) => c.id === selected[kind])) selected[kind] = list.length ? list[0].id : "";
      fillSelect($(`${kind}-select`), list, selected[kind]);
    }
    const webcam = cams.find((c) => c.kind === "webcam");
    selected.webcam = webcam ? webcam.id : "";
    $("webcam-stop").disabled = !webcam;
    $("upload-remove").disabled = !selected.upload;

    if (!cams.some((c) => c.id === settingsId)) settingsId = current()?.id || cams[0]?.id || "";
    fillSelect($("settings-select"), cams, settingsId);

    const cam = current();
    $("mode-select").disabled = false;
    if (cam) $("mode-select").value = cam.mode;
    showHint();
    if (!cam) {
      setStatus("No source selected");
      showMessage({ cctv: "No camera in cameras.yaml.", upload: "Choose a video to upload.",
        webcam: "Click “Start webcam” (the webcam of the machine running the service)." }[tab]);
    } else if (document.hidden || view !== "monitor") {
      showMessage("Paused while the tab is hidden.");
    } else if (cam.status === "online") {
      setStatus(`${cam.name}: ${cam.people} people`, "ok");
      showStream(cam.id);
    } else {
      setStatus(`${cam.name}: ${LABELS[cam.status] || cam.status}`, cam.status === "starting" ? "" : "bad");
      showMessage(cam.error || LABELS[cam.status] || "Waiting for frames…");
    }
  }

  async function refresh() {
    if (busy) return;
    busy = true;
    try {
      cams = await api("/cameras");
      render();
    } catch (e) {
      setStatus(e.message === "Failed to fetch" ? "Cannot reach the service" : e.message, "bad");
      showMessage("The service is not running or failed. Retrying…");
    } finally {
      busy = false;
    }
  }

  async function act(fn) { // run a user action, show its error, then refresh
    try { await fn(); } catch (e) { setStatus(e.message, "bad"); }
    await refresh();
  }

  // Tabs
  document.querySelectorAll("[role=tab]").forEach((b) => b.addEventListener("click", () => {
    tab = b.dataset.tab;
    document.querySelectorAll("[role=tab]").forEach((t) => t.setAttribute("aria-selected", t === b));
    document.querySelectorAll("[data-panel]").forEach((p) => { p.hidden = p.dataset.panel !== tab; });
    img.removeAttribute("src");
    render();
  }));

  $("cctv-select").addEventListener("change", (e) => { selected.cctv = e.target.value; render(); });
  $("upload-select").addEventListener("change", (e) => { selected.upload = e.target.value; render(); });

  $("mode-select").addEventListener("change", (e) => {
    const cam = current();
    showHint();
    if (!cam) return; // used for the next upload / webcam
    img.removeAttribute("src");
    act(() => api(`/cameras/${encodeURIComponent(cam.id)}/mode`, { method: "POST", params: { mode: e.target.value } }));
  });

  // Upload with progress (fetch cannot report upload progress)
  $("file-input").addEventListener("change", () => {
    const file = $("file-input").files[0];
    if (!file) return;
    const bar = $("upload-progress");
    const xhr = new XMLHttpRequest();
    xhr.open("POST", url("/sources/upload", { filename: file.name, mode: $("mode-select").value }));
    xhr.upload.onprogress = (e) => { if (e.lengthComputable) bar.value = e.loaded / e.total; };
    xhr.onloadend = () => {
      bar.hidden = true;
      $("file-input").value = "";
      let data = {};
      try { data = JSON.parse(xhr.responseText); } catch {}
      if (xhr.status === 200) selected.upload = data.id;
      else setStatus(data.detail || "Upload failed", "bad");
      refresh();
    };
    bar.value = 0;
    bar.hidden = false;
    setStatus(`Uploading ${file.name}…`);
    xhr.send(file);
  });

  $("upload-remove").addEventListener("click", () => {
    if (!selected.upload || !confirm("Delete this video from the server?")) return;
    img.removeAttribute("src");
    act(() => api(`/cameras/${encodeURIComponent(selected.upload)}`, { method: "DELETE" }));
  });

  $("webcam-start").addEventListener("click", () => act(() =>
    api("/sources/webcam", { method: "POST", params: { index: $("webcam-index").value, mode: $("mode-select").value } })));
  $("webcam-stop").addEventListener("click", () => {
    img.removeAttribute("src");
    act(() => api(`/cameras/${encodeURIComponent(selected.webcam)}`, { method: "DELETE" }));
  });

  // Settings page: the method, its own settings, and the settings every method shares
  const METHOD_NOTE = {
    baseline: "Sitting/standing from body keypoints + standing still at a workstation.",
    topdown: "For cameras looking straight down: staying in place = working, moving = not working.",
    worksight: "The WorkSight activity model alone decides (slow on CPU; non-commercial license).",
  };
  const NAMES = { activity_every: "Re-label every (s)", activity_threshold: "Min confidence", activity_working: "Counts as working" };
  const pretty = (name) => NAMES[name] || name.replace(/_/g, " ").replace(/^./, (c) => c.toUpperCase());
  let fieldsData = [];
  let presetLabels = {};

  const readField = (f) => {
    if (f.type === "bool") return $(`cfg-${f.name}`).checked;
    if (f.type === "labels") return f.choices.filter((c) => $(`cfg-${f.name}-${c}`).checked).join(",");
    return Number($(`cfg-${f.name}`).value);
  };

  function writeField(f, v) {
    if (f.type === "bool") $(`cfg-${f.name}`).checked = v;
    else if (f.type === "labels") f.choices.forEach((c) => { $(`cfg-${f.name}-${c}`).checked = v.split(",").includes(c); });
    else $(`cfg-${f.name}`).value = v;
  }

  function fieldRow(f) {
    const row = document.createElement("div");
    row.className = "field";
    row.dataset.method = f.method;
    const id = `cfg-${f.name}`;
    let input;
    if (f.type === "labels") { // WorkSight activities that count as working
      input = document.createElement("div");
      input.className = "choices";
      input.id = id;
      input.setAttribute("role", "group");
      input.setAttribute("aria-label", pretty(f.name));
      for (const c of f.choices) {
        const box = Object.assign(document.createElement("input"), { type: "checkbox", id: `${id}-${c}` });
        const lab = Object.assign(document.createElement("label"), { htmlFor: box.id, textContent: c.replace(/_/g, " ") });
        lab.prepend(box);
        input.append(lab);
      }
    } else {
      input = Object.assign(document.createElement("input"), { id, name: f.name });
      if (f.type === "bool") input.type = "checkbox";
      else Object.assign(input, { type: "number", min: f.min, max: f.max, step: f.type === "int" ? 32 : "any", required: true });
    }
    const label = Object.assign(document.createElement("label"), { htmlFor: id, textContent: pretty(f.name) });
    const help = Object.assign(document.createElement("span"), {
      className: "hint", textContent: `${f.help}${f.help ? " " : ""}(default ${f.default})` });
    row.append(label, input, help);
    row.addEventListener("input", () => row.classList.toggle("changed", readField(f) !== f.original));
    return row;
  }

  function showMethodFields() {
    const m = $("settings-method").value;
    $("settings-mode").textContent = METHOD_NOTE[m] || "";
    document.querySelectorAll("#settings-fields [data-method]").forEach((el) => {
      el.hidden = el.dataset.method !== "common" && el.dataset.method !== m;
    });
  }

  async function loadSettings() {
    $("settings-msg").textContent = "";
    if (!settingsId) { $("settings-fields").replaceChildren(); return; }
    try {
      const data = await api(`/cameras/${encodeURIComponent(settingsId)}/config`);
      fieldsData = data.fields;
      const blocks = [];
      for (const method of ["common", ...Object.keys(presetLabels)]) {
        const rows = fieldsData.filter((f) => f.method === method).map(fieldRow);
        if (!rows.length) continue;
        const h = Object.assign(document.createElement("h2"), {
          textContent: method === "common" ? "All methods" : presetLabels[method] });
        h.dataset.method = method;
        blocks.push(h, ...rows);
      }
      $("settings-fields").replaceChildren(...blocks);
      for (const f of fieldsData) {
        writeField(f, f.value);
        $(`cfg-${f.name}`).closest(".field").classList.toggle("changed", f.value !== f.original);
      }
      $("settings-method").value = data.mode;
      showMethodFields();
    } catch (e) {
      $("settings-msg").textContent = e.message;
    }
  }

  function showView(name) {
    view = name;
    document.querySelectorAll("[data-view]").forEach((b) => (b.dataset.view === name
      ? b.setAttribute("aria-current", "page") : b.removeAttribute("aria-current")));
    $("view-settings").hidden = name !== "settings";
    $("view-monitor").hidden = name !== "monitor";
    img.removeAttribute("src");
    if (name === "settings") {
      settingsId = current()?.id || settingsId;
      render();
      loadSettings();
    } else refresh();
  }

  document.querySelectorAll("[data-view]").forEach((b) => b.addEventListener("click", () => showView(b.dataset.view)));
  $("settings-select").addEventListener("change", (e) => { settingsId = e.target.value; loadSettings(); });
  $("settings-method").addEventListener("change", showMethodFields);

  $("settings-reset").addEventListener("click", () => {
    for (const f of fieldsData) {
      writeField(f, f.original);
      $(`cfg-${f.name}`).closest(".field").classList.remove("changed");
    }
    $("settings-msg").textContent = "Original values filled in; click Apply to use them.";
  });

  $("settings-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    if (!$("settings-form").reportValidity()) return;
    const changes = Object.fromEntries(fieldsData.map((f) => [f.name, readField(f)]));
    changes.mode = $("settings-method").value;
    $("settings-msg").textContent = "Applying…";
    try {
      await api(`/cameras/${encodeURIComponent(settingsId)}/config`, { method: "POST", json: changes });
      await loadSettings();
      $("settings-msg").textContent = "Applied. The source is restarting.";
    } catch (err) {
      $("settings-msg").textContent = err.message;
    }
    refresh();
  });

  img.addEventListener("error", () => { if (img.getAttribute("src")) showMessage("Stream lost, retrying…"); });

  $("key-dialog").addEventListener("close", () => {
    if ($("key-dialog").returnValue !== "save") return;
    key = $("key-input").value.trim();
    try { key ? localStorage.setItem("monitor-api-key", key) : localStorage.removeItem("monitor-api-key"); } catch {}
    init();
  });

  // A hidden tab does not stream: saves bandwidth and the server's encoder.
  document.addEventListener("visibilitychange", () => (document.hidden ? render() : refresh()));

  async function init() {
    try {
      const presets = await api("/presets");
      $("mode-select").replaceChildren(...presets.map((p) => new Option(p.label, p.id)));
      $("settings-method").replaceChildren(...presets.map((p) => new Option(p.label, p.id)));
      presetLabels = Object.fromEntries(presets.map((p) => [p.id, p.label]));
    } catch (e) {
      setStatus(e.message, "bad");
      return;
    }
    refresh();
  }

  init();
  setInterval(() => { if (!document.hidden) refresh(); }, POLL_MS);
})();
