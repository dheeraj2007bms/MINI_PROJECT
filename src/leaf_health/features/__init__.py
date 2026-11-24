"""Visual feature extraction on segmented leaf pixels only (colour statistics + GLCM texture).

No vegetation indices or 'greenness' scores are computed here: features are raw per-channel
statistics and texture descriptors. SPAD is only ever learned from measured SPAD labels.
"""
