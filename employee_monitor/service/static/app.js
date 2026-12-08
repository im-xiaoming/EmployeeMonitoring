// Demo page: one button connects to (or disconnects from) the camera's annotated live stream.
(() => {
  const $ = (id) => document.getElementById(id);
  const img = $("stream");
  const button = $("connect-button");
  const select = $("camera-select");
  const POLL_MS = 5000;
  const LABELS = { offline: "Camera mất kết nối", starting: "Camera đang khởi động", error: "Camera gặp lỗi" };

  let key = "";
  try { key = localStorage.getItem("monitor-api-key") || ""; } catch {}
  let connected = false;
  let selected = "";
  let timer = null;
  let busy = false;

  const withKey = (path) => (key ? `${path}?key=${encodeURIComponent(key)}` : path);

  function setStatus(text, mode = "") {
    $("status").textContent = text;
    $("status").className = `status ${mode}`;
  }

  function stopStream(message) {
    img.hidden = true;
    img.removeAttribute("src"); // closes the MJPEG connection
    $("placeholder").textContent = message;
    $("placeholder").hidden = false;
  }

  // Assigning the same src again makes the browser drop and reopen the MJPEG connection, so only set it on change.
  function startStream() {
    const url = withKey(`/cameras/${encodeURIComponent(selected)}/stream.mjpg`);
    if (img.getAttribute("src") === url) return;
    img.src = url;
    img.hidden = false;
    $("placeholder").hidden = true;
  }

  img.addEventListener("error", () => {
    if (connected && img.getAttribute("src")) {
      img.removeAttribute("src");
      stopStream("Mất hình, đang thử lại…");
    }
  });

  async function check() {
    if (!connected || busy || document.hidden) return;
    busy = true;
    try {
      const res = await fetch(withKey("/cameras"), { cache: "no-store" });
      if (res.status === 401) {
        disconnect("Cần API key");
        $("key-input").value = key;
        $("key-dialog").showModal();
        return;
      }
      if (!res.ok) throw new Error();
      const cams = await res.json();
      if (!cams.length) return disconnect("Chưa có camera trong cameras.yaml", "bad");
      if (select.options.length !== cams.length) select.replaceChildren(...cams.map((c) => new Option(c.id, c.id)));
      select.hidden = cams.length < 2;
      if (!cams.some((c) => c.id === selected)) selected = cams[0].id;
      select.value = selected;
      const cam = cams.find((c) => c.id === selected);
      if (cam.status === "online") {
        setStatus(`Đang xem ${cam.id}`, "ok");
        startStream();
      } else {
        setStatus(LABELS[cam.status] || cam.status, "bad");
        stopStream(cam.status === "offline" ? "Mất tín hiệu từ camera, đang tự kết nối lại…"
          : cam.error || "Đang chờ camera gửi hình…");
      }
    } catch {
      setStatus("Không kết nối được dịch vụ", "bad");
      stopStream("Dịch vụ Employee Monitor chưa chạy. Đang thử lại…");
    } finally {
      busy = false;
    }
  }

  function connect() {
    connected = true;
    button.textContent = "Ngắt kết nối";
    button.classList.add("connected");
    setStatus("Đang kết nối…");
    check();
    clearInterval(timer);
    timer = setInterval(check, POLL_MS);
  }

  function disconnect(text = "Chưa kết nối", mode = "") {
    connected = false;
    clearInterval(timer);
    button.textContent = "Kết nối camera";
    button.classList.remove("connected");
    setStatus(text, mode);
    stopStream("Bấm “Kết nối camera” để xem hình trực tiếp.");
  }

  button.addEventListener("click", () => (connected ? disconnect() : connect()));
  select.addEventListener("change", () => { selected = select.value; img.removeAttribute("src"); check(); });

  $("key-dialog").addEventListener("close", () => {
    if ($("key-dialog").returnValue !== "save") return;
    key = $("key-input").value.trim();
    try { key ? localStorage.setItem("monitor-api-key", key) : localStorage.removeItem("monitor-api-key"); } catch {}
    connect();
  });

  // A hidden tab does not stream or poll: saves bandwidth and the server's worker threads.
  document.addEventListener("visibilitychange", () => {
    if (!connected) return;
    if (document.hidden) stopStream("Tạm dừng khi tab bị ẩn.");
    else check();
  });
})();
