"""End-to-end leaf report pipeline (integration only).

Orchestrates the frozen, verified modules - detection, validation, segmentation visuals, SPAD estimation
(Phases 2-5) and, from Phase 4B, the BRACOL coffee-leaf stress classifier plus the grounded remedy lookup -
into one structured report. It never modifies those modules and never fits anything. Remedies are looked
up only for stresses detected by the BRACOL classifier (never from SPAD or the unverified coffee 0/1
column). Species identification, nutrient deficiency and environmental sensors are reported as
NOT_ENABLED_PENDING_VERIFIED_DATA (as are stress classification / remedies when the checkpoint is absent).
"""

NOT_ENABLED = "NOT_ENABLED_PENDING_VERIFIED_DATA"
