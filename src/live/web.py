"""The website: storefront, cart, checkout and the live operations page, as a FastAPI router.

Pages (server-rendered with Jinja2, no build step):

* ``/``                    home: departments and popular products
* ``/c/<department>``      a department, filterable by category and brand, sortable, paged
* ``/search?q=``           product search
* ``/p/<product_id>``      product page (its view is the visit's click)
* ``/cart``                the basket and checkout (a demo order: no payment, nothing is shipped)
* ``/live``                live operations: every visit being scored right now, real and replayed

Browser endpoints (JSON): ``POST /api/events`` (a view or add-to-cart click), ``POST /api/cart/remove``,
``GET /api/visit``, ``POST /api/checkout``; ``GET /live/stream`` (Server-Sent Events) and
``GET /live/stats``. A visit is identified by the functional cookie ``pie_visit`` (random id,
expires with the visit); nothing personal is stored.
"""

from __future__ import annotations

import asyncio
import json
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel

from src.live.catalog import DEPARTMENT_LABELS, Catalogue, category_label
from src.live.replay import Replayer
from src.live.tracker import VisitTracker

HERE = Path(__file__).resolve().parent
COOKIE = "pie_visit"
PALETTE = ["#2a78d6", "#1f9d74", "#c2571a", "#7c4dbe", "#c23a6b", "#0f8a9d", "#8a6d1f", "#4b5d73",
           "#b4361f", "#3f7d20", "#6b4c9a", "#a0522d", "#2f6f8f"]


@dataclass
class LiveContext:
    cfg: dict[str, Any]
    catalogue: Catalogue | None
    tracker: VisitTracker
    replayer: Replayer | None = None
    dashboard_url: str = "http://localhost:8501"
    orders: "OrderedDict[str, dict[str, Any]]" = field(default_factory=OrderedDict)


class Click(BaseModel):
    type: Literal["view", "cart"]
    product_id: int


class CartRemove(BaseModel):
    product_id: int


def _money(x: Any) -> str:
    try:
        return f"${float(x):,.2f}"
    except (TypeError, ValueError):
        return "–"


def _colour(dept: str) -> str:
    keys = list(DEPARTMENT_LABELS)
    return PALETTE[keys.index(dept) % len(PALETTE)] if dept in keys else PALETTE[-1]


def router(get_ctx: Callable[[], LiveContext]) -> APIRouter:
    r = APIRouter(include_in_schema=False)
    templates = Jinja2Templates(directory=str(HERE / "templates"))
    templates.env.filters["money"] = _money
    templates.env.filters["leaf"] = category_label
    templates.env.globals.update(dept_label=lambda d: DEPARTMENT_LABELS.get(d, d.title()), colour=_colour)

    def ctx() -> LiveContext:
        c = get_ctx()
        if c.catalogue is None:
            raise HTTPException(503, "No product catalogue for this data mode (run scripts 01-02 or use the demo bundle).")
        return c

    def visit_id(request: Request) -> str:
        vid = request.cookies.get(COOKIE)
        return vid if vid and len(vid) <= 64 else uuid.uuid4().hex

    def page(request: Request, name: str, **data: Any) -> HTMLResponse:
        c = ctx()
        vid = visit_id(request)
        v = c.tracker.get(vid)
        data.setdefault("title", "Purchase Intent Store")
        resp = templates.TemplateResponse(request, name, {
            "departments": c.catalogue.departments(), "cart_count": sum(i["qty"] for i in v.cart.values()) if v else 0,
            "dashboard_url": c.dashboard_url, **data})
        _cookie(resp, vid, c)
        return resp

    def _cookie(resp, vid: str, c: LiveContext) -> None:
        resp.set_cookie(COOKIE, vid, max_age=int(c.tracker.timeout), httponly=True, samesite="lax")

    # ------------------------------------------------------------------ pages
    @r.get("/", response_class=HTMLResponse)
    def home(request: Request):
        c = ctx()
        shelves = [{"dept": d, "items": c.catalogue.popular(6, d["key"])} for d in c.catalogue.departments()[:4]]
        return page(request, "home.html", popular=c.catalogue.showcase(12), shelves=shelves)

    @r.get("/c/{department}", response_class=HTMLResponse)
    def department(request: Request, department: str, cat: str | None = None, brand: str | None = None,
                   sort: str = "popular", page_no: int = 1):
        c = ctx()
        if department not in {d["key"] for d in c.catalogue.departments()}:
            raise HTTPException(404, "No such department")
        res = c.catalogue.search(department=department, category=cat, brand=brand, sort=sort, page=page_no)
        return page(request, "listing.html", title=DEPARTMENT_LABELS.get(department, department), res=res,
                    department=department, cat=cat, brand=brand, sort=sort, q=None,
                    categories=c.catalogue.categories(department), brands=c.catalogue.brands(department, cat))

    @r.get("/search", response_class=HTMLResponse)
    def search(request: Request, q: str = "", sort: str = "popular", page_no: int = 1):
        c = ctx()
        res = c.catalogue.search(q=q[:80], sort=sort, page=page_no)
        return page(request, "listing.html", title=f"Search: {q}", res=res, department=None, cat=None, brand=None,
                    sort=sort, q=q, categories=[], brands=[])

    @r.get("/p/{product_id}", response_class=HTMLResponse)
    def product(request: Request, product_id: int):
        c = ctx()
        p = c.catalogue.get(product_id)
        if p is None:
            raise HTTPException(404, "No such product")
        return page(request, "product.html", title=p["name"], p=p, similar=c.catalogue.similar(product_id))

    @r.get("/cart", response_class=HTMLResponse)
    def cart(request: Request):
        c = ctx()
        v = c.tracker.get(visit_id(request))
        summary = v.summary(c.tracker.ks) if v else {"cart": [], "cart_value": 0.0}
        return page(request, "cart.html", title="Your basket", visit=summary)

    @r.get("/order/{order_id}", response_class=HTMLResponse)
    def order(request: Request, order_id: str):
        o = ctx().orders.get(order_id)
        if o is None:
            raise HTTPException(404, "No such order")
        return page(request, "order.html", title="Thank you", order=o)

    @r.get("/live", response_class=HTMLResponse)
    def live(request: Request):
        c = ctx()
        return page(request, "live.html", title="Live operations",
                    replay=c.replayer.status() if c.replayer else None, ks=list(c.tracker.ks))

    # ------------------------------------------------------------------ browser API
    @r.post("/api/events")
    def events(request: Request, click: Click):
        c = ctx()
        p = c.catalogue.get(click.product_id)
        if p is None:
            raise HTTPException(404, "No such product")
        vid = visit_id(request)
        out = c.tracker.click(vid, click.type, p, source="web")
        resp = JSONResponse(out)
        _cookie(resp, vid, c)
        return resp

    @r.post("/api/cart/remove")
    def cart_remove(request: Request, item: CartRemove):
        c = ctx()
        vid = visit_id(request)
        resp = JSONResponse(c.tracker.remove_from_cart(vid, item.product_id))
        _cookie(resp, vid, c)
        return resp

    @r.get("/api/visit")
    def visit(request: Request):
        c = ctx()
        v = c.tracker.get(visit_id(request))
        return v.summary(c.tracker.ks) if v else {"visit_id": None, "clicks": 0, "score": None, "cart": [],
                                                   "cart_value": 0.0, "next_k": c.tracker.ks[0]}

    @r.post("/api/checkout")
    def checkout(request: Request):
        c = ctx()
        vid = visit_id(request)
        v = c.tracker.get(vid)
        if v is None or not v.cart:
            raise HTTPException(400, "Your basket is empty.")
        summary = c.tracker.purchase(vid)
        oid = uuid.uuid4().hex[:10].upper()
        c.orders[oid] = {"id": oid, **summary}
        while len(c.orders) > 1000:
            c.orders.popitem(last=False)
        resp = JSONResponse({"order_id": oid, "value": summary["cart_value"]})
        resp.set_cookie(COOKIE, uuid.uuid4().hex, max_age=int(c.tracker.timeout), httponly=True, samesite="lax")
        return resp

    # ------------------------------------------------------------------ live feed
    @r.get("/live/stats")
    def stats():
        c = ctx()
        return {**c.tracker.stats(), "replay": c.replayer.status() if c.replayer else None}

    @r.get("/live/stream")
    async def stream(request: Request, since: int = 0):
        c = ctx()

        async def gen():
            seq = max(0, c.tracker.seq - 60) if since == 0 else since
            ticks = 0
            while not await request.is_disconnected():
                items = c.tracker.since(seq)
                for it in items:
                    seq = it["seq"]
                    yield f"event: item\ndata: {json.dumps(it, default=str)}\n\n"
                if ticks % 2 == 0:
                    st = {**c.tracker.stats(), "replay": c.replayer.status() if c.replayer else None}
                    yield f"event: stats\ndata: {json.dumps(st, default=str)}\n\n"
                ticks += 1
                await asyncio.sleep(1.0)

        return StreamingResponse(gen(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    return r
