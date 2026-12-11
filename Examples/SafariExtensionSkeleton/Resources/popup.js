const toggle = document.getElementById("toggle");
const totalEl = document.getElementById("total");
const latencyEl = document.getElementById("latency");
const backendEl = document.getElementById("backend");

async function refresh() {
  const data = await browser.storage.local.get({
    enabled: true,
    totalRedacted: 0,
    lastTimingMs: null,
    lastBackend: "MonoKernelMetal",
  });
  toggle.checked = Boolean(data.enabled);
  totalEl.textContent = String(data.totalRedacted || 0);
  latencyEl.textContent =
    data.lastTimingMs != null ? `${Number(data.lastTimingMs).toFixed(2)} ms` : "—";
  backendEl.textContent = String(data.lastBackend || "MonoKernelMetal");
}

toggle.addEventListener("change", async () => {
  await browser.storage.local.set({ enabled: toggle.checked });
});

refresh();
