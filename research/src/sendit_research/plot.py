"""Portable SVG plots of matched intervention effects."""

from collections.abc import Sequence
from xml.etree.ElementTree import Element, SubElement, tostring

from .comparison import UnitEffect
from .scoring import finite_score


def _text(parent: Element, x: int, y: int, text: str, **attributes: str) -> None:
    SubElement(parent, "text", {"x": str(x), "y": str(y), **attributes}).text = text


def plot_effects(
    units: Sequence[UnitEffect], *, title: str = "Matched intervention effects"
) -> str:
    """Render the signed per-unit effects with a shared zero and readable values."""
    if not units:
        raise ValueError("at least one effect is required to make a plot")
    for unit in units:
        finite_score(unit.difference, f"effect for {unit.id!r}")

    labels = [f"{unit.id} ({unit.group})" if unit.group is not None else unit.id for unit in units]
    axis_left = max(len(label) for label in labels) * 11 + 36
    axis_width = 360
    zero = axis_left + axis_width // 2
    bottom = 76 + 26 * len(units)
    width = max(axis_left + axis_width + 128, len(title) * 12 + 40)
    root = Element(
        "svg",
        {
            "xmlns": "http://www.w3.org/2000/svg",
            "viewBox": f"0 0 {width} {bottom + 20}",
            "role": "img",
            "aria-labelledby": "plot-title",
            "font-family": "monospace",
            "font-size": "14",
            "fill": "#17212d",
        },
    )
    SubElement(root, "title", {"id": "plot-title"}).text = title
    SubElement(root, "rect", {"width": "100%", "height": "100%", "fill": "white"})
    _text(root, 16, 28, title, **{"font-size": "18", "font-weight": "bold"})

    magnitude = max(abs(unit.difference) for unit in units) or 1
    for index, (unit, label) in enumerate(zip(units, labels, strict=True)):
        y = 80 + 26 * index
        edge = zero + round((unit.difference / magnitude) * (axis_width // 2))
        _text(root, 16, y, label)
        if edge != zero:
            SubElement(
                root,
                "rect",
                {
                    "x": str(min(edge, zero)),
                    "y": str(y - 13),
                    "width": str(abs(edge - zero)),
                    "height": "15",
                    "fill": "#167b66" if edge > zero else "#b13743",
                },
            )
        signed = f"{unit.difference:+.4g}" if unit.difference else "0"
        _text(root, axis_left + axis_width + 14, y, signed)

    SubElement(
        root,
        "line",
        {
            "x1": str(zero),
            "x2": str(zero),
            "y1": "61",
            "y2": str(bottom - 13),
            "stroke": "#475569",
            "stroke-dasharray": "4 4",
        },
    )
    _text(root, zero, 55, "0", **{"text-anchor": "middle"})
    _text(root, zero, bottom, "Candidate − baseline", **{"text-anchor": "middle"})
    return tostring(root, encoding="unicode") + "\n"
