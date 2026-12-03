// Live operations page: streams scored visits and counters from /live/stream (Server-Sent Events).
(() => {
  const $ = (id) => document.getElementById(id);
  const fmt = (n) => Number(n || 0).toLocaleString();
  const COL = { high: "#1f9d74", warm: "#c2571a", browsing: "#2a78d6" };
  const LABEL = { high: "High intent", warm: "Warm", browsing: "Just browsing" };
  const perMinute = new Map();                       // "HH:MM" -> {scored, flagged}

  function row(it) {
    const d = document.createElement("div");
    d.className = "feed-row new";
    const time = new Date(it.ts).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
    const p = it.product || {};
    const prod = [p.category_code ? p.category_code.split(".").pop().replace("_", " ") : "", p.brand && p.brand !== "unknown" ? p.brand : "",
                  p.price ? "$" + Number(p.price).toFixed(0) : ""].filter(Boolean).join(" · ");
    let verdict;
    if (it.kind === "purchase") verdict = `<span class="verdict" style="color:#1f9d74">Ordered $${Number(it.value).toFixed(0)}</span>`;
    else {
      const s = it.score;
      const pr = s.probability != null ? Math.round(s.probability * 100) + "%" : s.score.toFixed(2);
      verdict = `<span class="verdict" style="color:${COL[s.intent]}">${LABEL[s.intent]}</span> ${pr} <small>@${it.k}</small>`;
    }
    d.innerHTML = `<span>${time}</span><span class="ellipsis"><span class="src src-${it.source}">${it.source}</span>${it.visit}</span>` +
                  `<span>${it.clicks}</span><span class="ellipsis">${prod}</span><span>${verdict}</span>`;
    return d;
  }

  function addItem(it) {
    const feed = $("feed");
    feed.prepend(row(it));
    while (feed.children.length > 120) feed.lastChild.remove();
    if (it.kind === "scored") {
      const m = it.ts.slice(11, 16);
      const b = perMinute.get(m) || { scored: 0, flagged: 0 };
      b.scored += 1; b.flagged += it.score.buyer ? 1 : 0;
      perMinute.set(m, b);
      drawRate();
    }
  }

  function drawRate() {
    const c = $("rate"), ctx = c.getContext("2d");
    const w = (c.width = c.clientWidth * devicePixelRatio), h = (c.height = 120 * devicePixelRatio);
    ctx.clearRect(0, 0, w, h);
    const keys = [...perMinute.keys()].sort().slice(-30);
    const max = Math.max(1, ...keys.map((k) => perMinute.get(k).scored));
    const bw = w / 30;
    keys.forEach((k, i) => {
      const b = perMinute.get(k), x = i * bw + 2;
      const hs = (b.scored / max) * (h - 18), hf = (b.flagged / max) * (h - 18);
      ctx.fillStyle = "#cfe0f5"; ctx.fillRect(x, h - hs, bw - 4, hs);
      ctx.fillStyle = "#2a78d6"; ctx.fillRect(x, h - hf, bw - 4, hf);
    });
    ctx.fillStyle = "#5b6673"; ctx.font = `${11 * devicePixelRatio}px sans-serif`;
    ctx.fillText("light: visits scored · dark: flagged as buyers (last 30 min)", 4, 12 * devicePixelRatio);
  }

  function stats(s) {
    const w = s.sources.web, r = s.sources.replay;
    $("k-active").textContent = fmt(s.active);
    $("k-active-sub").textContent = `${fmt(w.active)} web · ${fmt(r.active)} replay`;
    $("k-scored").textContent = fmt(w.scored + r.scored);
    $("k-scored-sub").textContent = `${fmt(w.scored)} web · ${fmt(r.scored)} replay`;
    const fl = w.flagged + r.flagged, sc = w.scored + r.scored;
    $("k-flagged").textContent = fmt(fl);
    $("k-flagged-sub").textContent = sc ? `${Math.round((100 * fl) / sc)}% of scores` : "";
    $("k-orders").textContent = fmt(w.purchases + r.purchases);
    $("k-orders-sub").textContent = `$${fmt(Math.round(w.revenue + r.revenue))} · ${fmt(w.purchases)} from web`;
    const maxRate = Math.max(0.01, ...s.conversion_by_intent.map((c) => c.rate || 0));
    $("conv").innerHTML = s.conversion_by_intent.map((c) =>
      `<div class="conv-row"><b style="color:${COL[c.intent]}">${LABEL[c.intent]}</b>` +
      `<div class="conv-bar"><i style="width:${(100 * (c.rate || 0)) / maxRate}%;background:${COL[c.intent]}"></i></div>` +
      `<span>${c.rate == null ? "–" : (100 * c.rate).toFixed(1) + "% ordered"} <small>(${fmt(c.visits)})</small></span></div>`).join("");
    const rp = s.replay;
    $("replay-status").textContent = rp
      ? `Replay ${rp.running ? "running" : "stopped"}: ${fmt(rp.started)} visits started from ${fmt(rp.sessions_in_file)} in the file, ` +
        `${rp.sessions_per_minute}/min, clicks ×${rp.speed} faster than real time.`
      : "Replay is off (no replay file for this data mode).";
  }

  document.addEventListener("DOMContentLoaded", () => {
    fetch("/live/stats").then((r) => r.json()).then(stats).catch(() => {});
    const es = new EventSource("/live/stream");
    es.addEventListener("item", (e) => addItem(JSON.parse(e.data)));
    es.addEventListener("stats", (e) => stats(JSON.parse(e.data)));
    window.addEventListener("resize", drawRate);
  });
})();
