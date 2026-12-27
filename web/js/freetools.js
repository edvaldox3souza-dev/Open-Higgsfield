/* Ganhos sem cadastro: melhorar prompt com o chat já configurado e
   música/efeitos Creative Commons do Openverse. */
function ftEsc(s) {
  return String(s == null ? "" : s).replace(/[&<>"']/g, function (c) {
    return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c];
  });
}

function ftEnhancePrompt(btn) {
  var box = document.getElementById("stPrompt");
  if (!box || !box.value.trim()) { box && box.focus(); return; }
  var original = box.value;
  btn.disabled = true;
  var label = btn.textContent;
  btn.textContent = "Melhorando…";
  fetch("/studio/api/free/enhance-prompt", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ prompt: original, kind: (window.ST && ST.kind) || "image" })
  }).then(function (r) { return r.json().then(function (d) { return { ok: r.ok, d: d }; }); })
    .then(function (res) {
      if (res.ok && res.d.prompt) {
        box.value = res.d.prompt;
        box.dispatchEvent(new Event("input", { bubbles: true }));
      } else {
        alert((res.d.error && res.d.error.message) || "Não consegui melhorar o prompt.");
      }
    }).catch(function () { alert("Não consegui melhorar o prompt (rede)."); })
    .finally(function () { btn.disabled = false; btn.textContent = label; });
}

function ftOpenverseSearch() {
  var input = document.getElementById("ftOvQuery");
  var kind = document.getElementById("ftOvKind").value;
  var out = document.getElementById("ftOvResults");
  var q = input.value.trim();
  if (!q) { input.focus(); return; }
  out.innerHTML = "<div style=\"font-size:12.5px;color:var(--text-muted)\">Buscando no Openverse…</div>";
  fetch("/studio/api/free/openverse?q=" + encodeURIComponent(q) + "&kind=" + kind + "&license=cc0,by")
    .then(function (r) { return r.json().then(function (d) { return { ok: r.ok, d: d }; }); })
    .then(function (res) {
      if (!res.ok) {
        out.innerHTML = "<div style=\"font-size:12.5px;color:#dc2626\">" +
          ftEsc((res.d.error && res.d.error.message) || "Busca falhou.") + "</div>";
        return;
      }
      if (!res.d.items.length) {
        out.innerHTML = "<div style=\"font-size:12.5px;color:var(--text-muted)\">Nada encontrado. Tente outra palavra (em inglês costuma achar mais).</div>";
        return;
      }
      out.innerHTML = res.d.items.map(function (it) {
        var secs = it.duration_ms ? Math.round(it.duration_ms / 1000) + "s" : "";
        return "<div style=\"border-top:1px solid var(--border,#e5e5e5);padding:8px 0\">" +
          "<div style=\"font-size:13px;font-weight:600\">" + ftEsc(it.title) + "</div>" +
          "<div style=\"font-size:11.5px;color:var(--text-muted)\">" + ftEsc(it.creator) +
          " · " + ftEsc(it.license) + (secs ? " · " + secs : "") +
          (it.foreign_landing_url ? " · <a href=\"" + ftEsc(it.foreign_landing_url) +
            "\" target=\"_blank\" rel=\"noopener\">fonte</a>" : "") + "</div>" +
          "<audio controls preload=\"none\" src=\"" + ftEsc(it.url) +
          "\" style=\"width:100%;margin-top:4px\"></audio></div>";
      }).join("") + "<div style=\"font-size:11px;color:var(--text-muted);margin-top:6px\">" +
        ftEsc(res.d.note) + "</div>";
    }).catch(function () {
      out.innerHTML = "<div style=\"font-size:12.5px;color:#dc2626\">Busca falhou (rede).</div>";
    });
}
