"""
manager.py  –  AirCanvas UI layer (enhanced side-panel UX)

Left panel  : tools (pen / eraser / clear / undo) + brush-size slider
Right panel : colour swatches (palette)

Both panels slide in when the finger approaches the screen edge and slide
back out when it moves away.  All existing public methods and their
signatures are preserved unchanged.
"""

from __future__ import annotations

import math
import time

import cv2
import numpy as np

from colours import Colours

# ---------------------------------------------------------------------------
# Layout constants
# ---------------------------------------------------------------------------
PANEL_W          = 130
SWATCH_H         = 58
SWATCH_GAP       = 5
SWATCH_MARGIN    = 8
TOOL_BTN_H       = 62
TOOL_BTN_GAP     = 5
TOOL_MARGIN      = 8
SLIDER_TOP_PAD   = 18
SLIDER_BOT_PAD   = 18
PANEL_SHOW_DIST  = 160
PANEL_ANIM_SPEED = 0.18
DWELL_TIME       = 0.50
HOVER_RADIUS     = 42
TOAST_DURATION   = 1.8

# ---------------------------------------------------------------------------
# Colour palette
# ---------------------------------------------------------------------------
C_PANEL_BG    = (18,  20,  26)
C_BTN_IDLE    = (32,  35,  44)
C_BTN_HOVER   = (48,  52,  65)
C_BTN_ACTIVE  = (38,  42,  55)
C_BORDER_IDLE = (65,  70,  85)
C_BORDER_SEL  = (220, 225, 255)
C_ACCENT      = (0,   200, 255)
C_DWELL       = (0,   210, 255)
C_TEXT        = (200, 205, 220)
C_TEXT_DIM    = (110, 115, 135)
C_SEPARATOR   = (40,  44,  56)

# Legacy aliases kept for any callers that reference them
C_GLASS       = (20,  24,  32)
C_GLASS_2     = (32,  38,  52)
C_BORDER      = (120, 225, 255)
C_WARN        = (80,  120, 255)
C_RECORD      = (70,  70,  245)

