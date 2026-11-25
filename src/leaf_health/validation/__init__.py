"""Phase 4A: input gating in front of the frozen SPAD model (isolated; does not modify it).

- leaf_detector:  zero-shot leaf detection + cropping (Grounding DINO tiny)
- leaf_validator: zero-shot real / fake / drawing / non-leaf screening (SigLIP base)
- gated_spad:     detect -> validate -> untouched ``leaf_health.models.predict.predict_spad``

Model weights are fetched lazily on first use into the Hugging Face cache (~/.cache/huggingface),
never into the repository. Importing these modules does not import ``transformers`` or download
anything.
"""

UNVERIFIED = "UNVERIFIED_PENDING_CUSTOM_SAMPLES"
