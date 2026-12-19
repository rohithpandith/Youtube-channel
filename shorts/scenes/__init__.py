"""Video templates. Each module exposes build(spec) -> list[View]."""

from . import size_comparison, star_tour

TEMPLATES = {
    "star_tour": star_tour.build,
    "size_comparison": size_comparison.build,
}
