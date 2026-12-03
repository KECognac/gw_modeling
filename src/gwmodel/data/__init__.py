"""Data download and caching. Each function downloads once, saves to
``data/raw/<aoi>/``, and reads from that cache on later calls (``refresh=True``
forces a new download). No modeling logic lives here.
"""
