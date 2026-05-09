"""Runtime configuration and calibration models."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import json


@dataclass
class CalibrationProfile:
    hand_scale: float = 1.0
    sensitivity: float = 1.0
    click_threshold: float = 0.30
    smoothing_min_cutoff: float = 1.2
    smoothing_beta: float = 0.08
    camera_alignment: str = "centered"
    lighting_ok: bool = True


@dataclass
class AppSettings:
    profile: CalibrationProfile = field(default_factory=CalibrationProfile)
    theme: str = "holographic"
    enable_os_control: bool = False
    enable_voice: bool = True
    enable_right_click: bool = True
    enable_scroll: bool = True
    enable_air_draw: bool = True

    @classmethod
    def load(cls, path: str | Path = "aircanvas.settings.json") -> "AppSettings":
        p = Path(path)
        if not p.exists():
            return cls()
        data = json.loads(p.read_text())
        profile = CalibrationProfile(**data.get("profile", {}))
        return cls(profile=profile, **{k: v for k, v in data.items() if k != "profile"})

    def save(self, path: str | Path = "aircanvas.settings.json") -> None:
        p = Path(path)
        p.write_text(json.dumps({"profile": self.profile.__dict__, **{k: v for k, v in self.__dict__.items() if k != "profile"}}, indent=2))
