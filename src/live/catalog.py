"""The store's product catalogue, built from the REES46 products.

REES46 has no product names or pictures, only an id, a category path, a brand and a price. The
store therefore names a product "<Brand> <leaf category>" (``Samsung Smartphone``) and draws a
simple picture per department. Prices are the product's median price in the latest month it
was seen. Only products with a known category and at least ``live.catalogue_min_views`` views
are listed, so the shelves hold things people actually looked at.

Clicks in the store carry exactly the fields the models were trained on (product id, category,
brand, price), so live visits are scored without any mapping.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import polars as pl

DEPARTMENT_LABELS = {
    "electronics": "Electronics", "appliances": "Appliances", "computers": "Computers", "apparel": "Fashion",
    "furniture": "Furniture", "construction": "DIY & Tools", "kids": "Kids", "auto": "Auto", "sport": "Sport",
    "accessories": "Accessories", "stationery": "Stationery", "country_yard": "Garden", "medicine": "Health",
}
SMALL_WORDS = {"tv", "pc", "lg", "hp", "jbl", "aeg", "bbk", "msi", "dji", "zte", "ps4", "usb", "dvd", "led"}


def _title(word: str) -> str:
    w = word.replace("_", " ").strip()
    return " ".join(p.upper() if p in SMALL_WORDS else p.capitalize() for p in w.split())


def category_label(code: str) -> str:
    return _title(code.split(".")[-1]) if code else "Other"


def product_name(brand: str, code: str) -> str:
    leaf = category_label(code)
    return leaf if not brand or brand == "unknown" else f"{_title(brand)} {leaf}"


@dataclass(frozen=True)
class Page:
    items: list[dict[str, Any]]
    total: int
    page: int
    per_page: int

    @property
    def pages(self) -> int:
        return max(1, -(-self.total // self.per_page))


class Catalogue:
    """In-memory product table with the queries the store needs."""

    SORTS = {"popular": ("views", True), "price_asc": ("price", False), "price_desc": ("price", True),
             "bestsellers": ("purchases", True)}

    def __init__(self, product_month: pl.DataFrame, min_views: int = 2) -> None:
        pm = product_month.filter(pl.col("price") > 0)
        latest = pm.sort("month").group_by("product_id").agg(
            price=pl.col("price").last(), last_month=pl.col("month").last())
        agg = pm.group_by("product_id").agg(
            category_code=pl.col("category_code").first(), department=pl.col("department").first(),
            brand=pl.col("brand").drop_nulls().mode().first(), views=pl.col("views").sum(),
            carts=pl.col("carts").sum(), purchases=pl.col("purchases").sum())
        df = (agg.join(latest, on="product_id")
              .filter((pl.col("category_code") != "unknown") & (pl.col("views") >= min_views))
              .with_columns(pl.col("brand").fill_null("unknown"), pl.col("price").round(2)))
        names = [product_name(b, c) for b, c in zip(df["brand"].to_list(), df["category_code"].to_list())]
        self.df = df.with_columns(name=pl.Series(names), search=pl.Series(
            [f"{n} {c.replace('.', ' ')} {b}".lower() for n, c, b in
             zip(names, df["category_code"].to_list(), df["brand"].to_list())])).sort("views", descending=True)
        self._by_id = {r["product_id"]: r for r in self.df.drop("search").iter_rows(named=True)}

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any]) -> "Catalogue | None":
        from src.serving.catalog import product_month

        pm = product_month(cfg)
        if pm is None or pm.height == 0:
            return None
        return cls(pm, int((cfg.get("live") or {}).get("catalogue_min_views", 2)))

    def __len__(self) -> int:
        return self.df.height

    # ------------------------------------------------------------------ queries
    def get(self, product_id: int) -> dict[str, Any] | None:
        return self._by_id.get(int(product_id))

    def departments(self) -> list[dict[str, Any]]:
        d = self.df.group_by("department").agg(n=pl.len(), views=pl.col("views").sum()).sort("views", descending=True)
        return [{"key": r["department"], "label": DEPARTMENT_LABELS.get(r["department"], _title(r["department"])),
                 "n": r["n"]} for r in d.iter_rows(named=True)]

    def categories(self, department: str, limit: int = 30) -> list[dict[str, Any]]:
        d = (self.df.filter(pl.col("department") == department).group_by("category_code")
             .agg(n=pl.len(), views=pl.col("views").sum()).sort("views", descending=True).head(limit))
        return [{"key": r["category_code"], "label": category_label(r["category_code"]), "n": r["n"]}
                for r in d.iter_rows(named=True)]

    def brands(self, department: str | None = None, category: str | None = None, limit: int = 12) -> list[str]:
        d = self._filter(department, category, None, None)
        d = d.filter(pl.col("brand") != "unknown").group_by("brand").agg(v=pl.col("views").sum())
        return d.sort("v", descending=True).head(limit)["brand"].to_list()

    def _filter(self, department, category, brand, q) -> pl.DataFrame:
        d = self.df
        if department:
            d = d.filter(pl.col("department") == department)
        if category:
            d = d.filter(pl.col("category_code") == category)
        if brand:
            d = d.filter(pl.col("brand") == brand)
        if q:
            for word in q.lower().split()[:5]:
                d = d.filter(pl.col("search").str.contains(word, literal=True))
        return d

    def search(self, q: str | None = None, department: str | None = None, category: str | None = None,
               brand: str | None = None, sort: str = "popular", page: int = 1, per_page: int = 24) -> Page:
        d = self._filter(department, category, brand, q)
        col, desc = self.SORTS.get(sort, self.SORTS["popular"])
        d = d.sort(col, descending=desc, nulls_last=True)
        page = max(1, int(page))
        items = d.slice((page - 1) * per_page, per_page).drop("search").to_dicts()
        return Page(items, d.height, page, per_page)

    def popular(self, n: int = 12, department: str | None = None) -> list[dict[str, Any]]:
        return self.search(department=department, per_page=n).items

    def showcase(self, n: int = 12) -> list[dict[str, Any]]:
        """The most viewed product of each of the ``n`` most viewed categories (a varied front page)."""
        top = self.df.group_by("category_code", maintain_order=True).first().head(n)    # df is sorted by views
        return top.drop("search").to_dicts()

    def similar(self, product_id: int, n: int = 6) -> list[dict[str, Any]]:
        p = self.get(product_id)
        if p is None:
            return []
        d = self.df.filter((pl.col("category_code") == p["category_code"]) & (pl.col("product_id") != p["product_id"]))
        d = d.with_columns(dist=((pl.col("price") / p["price"]).log().abs())).sort("dist").head(n * 3)
        return d.sort("views", descending=True).head(n).drop("search", "dist").to_dicts()
