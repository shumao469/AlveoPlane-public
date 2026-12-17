from __future__ import annotations

ANTERIOR_FDI = (11, 12, 13, 21, 22, 23, 31, 32, 33, 41, 42, 43)
FDI_TO_CHANNEL = {tooth: i for i, tooth in enumerate(ANTERIOR_FDI)}
CHANNEL_TO_FDI = {i: tooth for tooth, i in FDI_TO_CHANNEL.items()}

DEFAULT_LABEL_ALIASES = {}
