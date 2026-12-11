// PasteGuard Content Script — Zero-dependency paste interceptor for ChatGPT, Claude, Gmail, Jira.
// Handles ProseMirror/Lexical editors cleanly by calling event.preventDefault() SYNCHRONOUSLY
// before crossing the async Safari extension IPC bridge.

(() => {
  const MAX_PASTE_CHARS = 32_768;
  let lastLocalVault = null;

  function isEditableTarget(el) {
    if (!el) return false;
    if (el.tagName === "TEXTAREA") return true;
    if (el.tagName === "INPUT") {
      const t = (el.type || "text").toLowerCase();
      return ["text", "search", "email", "url", "tel"].includes(t);
    }
    return Boolean(el.isContentEditable);
  }

  function insertTextCleanly(target, text) {
    target.focus();
    if (target.tagName === "TEXTAREA" || target.tagName === "INPUT") {
      const start = target.selectionStart ?? target.value.length;
      const end = target.selectionEnd ?? target.value.length;
      target.setRangeText(text, start, end, "end");
      target.dispatchEvent(new Event("input", { bubbles: true }));
      return;
    }
    // ProseMirror / Lexical / contenteditable editors respond reliably to insertText
    document.execCommand("insertText", false, text);
  }

  function showToast(target, originalText, redactedText, count, timingMs) {
    const existing = document.getElementById("monokernel-pasteguard-toast");
    if (existing) existing.remove();

    const host = document.createElement("div");
    host.id = "monokernel-pasteguard-toast";
    host.style.cssText =
      "position:fixed;bottom:18px;right:18px;z-index:2147483647;font-family:-apple-system,BlinkMacSystemFont,sans-serif;";
    const shadow = host.attachShadow({ mode: "closed" });

    const card = document.createElement("div");
    card.style.cssText =
      "display:flex;align-items:center;gap:10px;background:#111827;color:#f9fafb;padding:10px 14px;" +
      "border-radius:10px;box-shadow:0 8px 24px rgba(0,0,0,0.28);font-size:13px;";

    const msg = document.createElement("span");
    msg.textContent = `PasteGuard scrubbed ${count} secret${count === 1 ? "" : "s"} locally (${timingMs.toFixed(2)} ms)`;

    const undoBtn = document.createElement("button");
    undoBtn.textContent = "Restore raw";
    undoBtn.style.cssText =
      "background:#374151;color:#fff;border:0;border-radius:6px;padding:4px 8px;cursor:pointer;font-size:12px;";
    undoBtn.onclick = () => {
      if (target.tagName === "TEXTAREA" || target.tagName === "INPUT") {
        target.value = target.value.replace(redactedText, originalText);
        target.dispatchEvent(new Event("input", { bubbles: true }));
      } else {
        insertTextCleanly(target, originalText);
      }
      host.remove();
    };

    card.appendChild(msg);
    card.appendChild(undoBtn);
    shadow.appendChild(card);
    document.documentElement.appendChild(host);

    setTimeout(() => host.remove(), 6000);
  }

  document.addEventListener(
    "paste",
    (event) => {
      const target = event.target;
      if (!isEditableTarget(target)) return;

      const rawText = event.clipboardData?.getData("text/plain");
      if (!rawText || rawText.length < 4 || rawText.length > MAX_PASTE_CHARS) return;

      // CRITICAL: preventDefault() MUST execute synchronously before any await!
      event.preventDefault();

      browser.runtime
        .sendMessage({ action: "scrub_text", text: rawText })
        .then((resp) => {
          const finalText = resp?.redactedText ?? rawText;
          insertTextCleanly(target, finalText);

          const count = Array.isArray(resp?.findings) ? resp.findings.length : 0;
          if (!resp?.bypassed && count > 0) {
            lastLocalVault = resp.vault || null;
            showToast(target, rawText, finalText, count, Number(resp.timingMs || 0));
          }
        })
        .catch(() => {
          // Fail open to avoid blocking user paste if native bridge is unloaded.
          insertTextCleanly(target, rawText);
        });
    },
    true
  );
})();
