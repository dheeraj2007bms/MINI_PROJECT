"""Phase 4B: coffee-leaf biotic-stress classifier trained on BRACOL (multi-label).

Outputs per leaf: independent probabilities for Cercospora, Miner (leaf miner), Phoma and Rust. A class is
"detected" when its probability reaches its validation-tuned threshold; when none is detected the result
is ``no_annotated_symptom`` (NOT a verified "healthy" verdict - BRACOL's empty-annotation images were not
verified as healthy). Domain: Arabica coffee, single detached leaf on light paper.

Never inferred from SPAD or from the coffee dataset's unverified 0/1 health column. Importing this package
does not import torch (models load lazily in ``predict``).
"""

MODEL_ID = "bracol_effnet_b0_multilabel_v1"
