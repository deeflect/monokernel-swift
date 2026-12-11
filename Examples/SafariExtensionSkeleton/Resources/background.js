// MV3 Background Service Worker — Native Messaging Bridge to SFSafariWebExtensionHandler
// Note: Safari content scripts cannot call sendNativeMessage() directly; they route through background.js.

const NATIVE_APP_ID = "com.monokernel.pasteguard";

browser.runtime.onMessage.addListener((message, _sender, sendResponse) => {
  if (!message || message.action !== "scrub_text") {
    return false;
  }

  (async () => {
    const state = await browser.storage.local.get({ enabled: true, totalRedacted: 0 });
    if (!state.enabled) {
      sendResponse({
        ok: true,
        bypassed: true,
        redactedText: message.text,
        findings: [],
        timingMs: 0,
      });
      return;
    }

    const t0 = performance.now();
    try {
      const nativeResp = await browser.runtime.sendNativeMessage(NATIVE_APP_ID, {
        action: "scrub_text",
        text: message.text,
      });
      const ipcMs = performance.now() - t0;

      const count = Array.isArray(nativeResp?.findings) ? nativeResp.findings.length : 0;
      await browser.storage.local.set({
        totalRedacted: (state.totalRedacted || 0) + count,
        lastTimingMs: Number((nativeResp?.timingMs ?? ipcMs).toFixed(2)),
        lastIpcMs: Number(ipcMs.toFixed(2)),
        lastBackend: nativeResp?.backend || "unknown",
        lastCount: count,
      });

      sendResponse({
        ok: true,
        bypassed: false,
        ...nativeResp,
        ipcMs,
      });
    } catch (err) {
      sendResponse({
        ok: false,
        error: String(err?.message || err),
        redactedText: message.text,
        findings: [],
      });
    }
  })();

  return true; // keep async message channel open
});
