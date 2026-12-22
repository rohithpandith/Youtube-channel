"""Video templates. Each module exposes build(spec) -> list[View]."""

from . import size_comparison, solar_motion, solar_vortex, star_tour

TEMPLATES = {
    "star_tour": star_tour.build,
    "size_comparison": size_comparison.build,
    "solar_motion": solar_motion.build,
    "solar_vortex": solar_vortex.build,
}
