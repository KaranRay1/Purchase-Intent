// Purchase Intent Store: sends the visit's clicks to the engine and reacts to its verdict.
(() => {
  const $ = (id) => document.getElementById(id);
  const KS = [3, 5, 10];
  const money = (x) => "$" + Number(x).toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 });

  async function post(url, body) {
    const r = await fetch(url, { method: "POST", headers: { "content-type": "application/json" },
                                 body: JSON.stringify(body || {}), credentials: "same-origin" });
    if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || r.statusText);
    return r.json();
  }

  function toast(msg) {
    const t = $("toast");
    t.textContent = msg; t.hidden = false;
    clearTimeout(toast.timer); toast.timer = setTimeout(() => (t.hidden = true), 2200);
  }

  // ---------------------------------------------------------------- the store's reaction
  const NUDGES = {
    high: (s) => `<div><b>Ready when you are.</b>Your basket is one click from done, no forms to fill.</div>
                  <a class="btn" href="/cart">Go to checkout</a>`,
    warm: (s) => `<div><b>Free delivery on your basket today.</b>A small nudge for visits that are warming up.</div>
                  <a class="btn btn-ghost" href="/cart">View basket</a>`,
    browsing: (s) => `<div><b>Just looking? Here are the most viewed picks.</b>No coupon needed: ideas instead.</div>
                      <a class="btn btn-ghost" href="/">See popular products</a>`,
  };

  function render(v) {
    if (!v) return;
    const badge = $("cart-count");
    if (badge && v.cart) badge.textContent = v.cart.reduce((n, it) => n + it.qty, 0);
    $("xr-clicks").textContent = v.clicks;
    $("xr-steps").innerHTML = KS.map((k) => `<span class="xray-step ${v.clicks >= k ? "done" : ""}">${k} clicks</span>`).join("");
    const s = v.score;
    const nudge = $("nudge");
    if (!s) {
      $("xr-prob").textContent = "–";
      $("xr-intent").textContent = "not scored yet";
      $("xr-intent").className = "";
      $("xr-action").textContent = v.next_k ? `Scored after ${v.next_k} clicks (${v.next_k - v.clicks} to go).` : "";
      $("xr-meta").textContent = "";
      return;
    }
    $("xr-prob").textContent = s.probability != null ? Math.round(s.probability * 100) + "%" : s.score.toFixed(2);
    $("xr-intent").textContent = { high: "High intent", warm: "Warm", browsing: "Just browsing" }[s.intent];
    $("xr-intent").className = "intent-" + s.intent;
    $("xr-action").textContent = "Engine's advice: " + s.action;
    $("xr-meta").textContent = `${s.model}${s.model_version ? " v" + s.model_version : ""} · after ${s.k} clicks · ${s.latency_ms.toFixed(1)} ms` +
      (v.next_k ? ` · next score at ${v.next_k}` : "");
    nudge.className = "nudge " + s.intent;
    nudge.innerHTML = NUDGES[s.intent](s);
    nudge.hidden = false;
  }

  async function click(type, productId) {
    try {
      const v = await post("/api/events", { type, product_id: Number(productId) });
      render(v);
      return v;
    } catch (e) { console.warn("tracking failed", e); }
  }

  // ---------------------------------------------------------------- wiring
  document.addEventListener("DOMContentLoaded", async () => {
    const xb = $("xray-body"), xt = $("xray-toggle");
    const open = localStorage.getItem("xray") === "1";
    xb.hidden = !open; xt.setAttribute("aria-expanded", String(open));
    xt.addEventListener("click", () => {
      xb.hidden = !xb.hidden; xt.setAttribute("aria-expanded", String(!xb.hidden));
      localStorage.setItem("xray", xb.hidden ? "0" : "1");
    });

    const pid = document.body.dataset.productId;
    if (pid) await click("view", pid);                    // a product page view is a click
    else fetch("/api/visit", { credentials: "same-origin" }).then((r) => r.json()).then(render).catch(() => {});

    document.querySelectorAll("[data-add-to-cart]").forEach((b) =>
      b.addEventListener("click", async (ev) => {
        ev.preventDefault();
        const v = await click("cart", b.dataset.addToCart);
        if (v) toast("Added to your basket");
      }));

    document.querySelectorAll("[data-remove]").forEach((b) =>
      b.addEventListener("click", async () => {
        await post("/api/cart/remove", { product_id: Number(b.dataset.remove) });
        location.reload();
      }));

    const co = $("checkout");
    if (co) co.addEventListener("click", async () => {
      co.disabled = true;
      try {
        const o = await post("/api/checkout");
        location.href = "/order/" + o.order_id;
      } catch (e) { toast(e.message); co.disabled = false; }
    });
  });

  window.pieStore = { money };
})();
