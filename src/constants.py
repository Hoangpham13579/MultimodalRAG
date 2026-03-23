from __future__ import annotations

import re


SUPPORTED_MODALITIES = {"text", "table", "equation", "image", "generic"}
TOKEN_RE = re.compile(r"[a-zA-Z0-9_.\-/%]+")
