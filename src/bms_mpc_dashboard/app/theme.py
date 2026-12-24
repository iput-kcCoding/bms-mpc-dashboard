"""Colours shared by the charts; the page styles are in ``assets/style.css``."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Theme:
    """Chart colours by role."""

    surface: str
    ink: str
    muted: str
    grid: str
    axis: str
    primary: str
    primary_wash: str
    secondary: str


THEMES = {
    "light": Theme(
        surface="#ffffff",
        ink="#191919",
        muted="#666666",
        grid="#e7e7e7",
        axis="#c2c2c2",
        primary="#257de0",
        primary_wash="rgba(37,125,224,0.12)",
        secondary="#f47230",
    ),
    "dark": Theme(
        surface="#191919",
        ink="#efefef",
        muted="#9c9c9c",
        grid="#303030",
        axis="#474747",
        primary="#338ced",
        primary_wash="rgba(51,140,237,0.16)",
        secondary="#e76624",
    ),
}
