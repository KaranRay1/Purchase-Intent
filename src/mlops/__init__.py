"""Production layer (MLOps) around the research models.

* ``settings``: the ``mlops`` config section and the ``results/mlops`` folder.
* ``registry``: which trained run serves each K (champion), with version history.
* ``tracking``: mirrors the file-based runs into MLflow (experiments, metrics, registered models).
* ``prediction_log``: what the API scored, and the purchases that followed (feedback).
* ``monitor``: live input drift (PSI against a training reference) and live accuracy.
* ``retrain``: trains a challenger on fresher data and promotes it only if it is not worse.

The research scripts (01-25) never import this package.
"""
