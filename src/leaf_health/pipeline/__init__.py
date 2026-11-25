"""Phase 5: end-to-end leaf report pipeline (integration only).

Orchestrates the frozen, verified Phase 2-4A modules — detection, validation, segmentation
visuals, SPAD estimation — into one structured report. It never modifies those modules, never
fits anything, and never produces outputs for modules that lack verified data (species, health,
nutrients, remedies, sensors are reported as NOT_ENABLED_PENDING_VERIFIED_DATA).
"""

NOT_ENABLED = "NOT_ENABLED_PENDING_VERIFIED_DATA"
