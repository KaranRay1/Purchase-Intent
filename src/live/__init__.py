"""The live store: a shop website whose visits are scored by the engine as they happen.

* ``catalog``: the product catalogue built from the REES46 products (category, brand, price, popularity).
* ``tracker``: follows each visit click by click, scores it at K = 3, 5 and 10 with the registered
  champion, and reports the outcome (purchase or not) back as feedback for live monitoring.
* ``replay``: streams real REES46 test-period visits back in real time as background shoppers.
* ``web``: the website (storefront, cart, checkout, live operations page) as a FastAPI router.
"""
