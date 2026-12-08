# Phase II - human-only pair

Mohamed Ali (k01635875), Rostislav Budarin (k12348049)

**Question:** when CLIP gets landbirds on water wrong, does it use the background as evidence for "waterbird"?

**Notebook:** [gradcam_background.ipynb](gradcam_background.ipynb)

1. Grad-CAM + bird masks: share of the "waterbird" heat on the background, wrong vs. correct.
2. Nearest neighbours in CLIP space: how many neighbours are waterbirds / water backgrounds, wrong vs. correct.

**Run:** Phase I environment (`Phase_1/AI Team/readme.md`) plus `pip install grad-cam`. Uses the Phase I cache (`~/aivis_cache`: images, bird masks, logits).
