# Phase II - AI-assisted pair

Parimala Sabau (k52104490) and Farshid Famil Irani (k12518385).

[Open the investigation notebook](phase2_ai_pair.ipynb). It contains the implemented analysis and saved results. The notebook is the report, with methods, code, figures, measurements, discussion and limitations.

## Investigation

- Full Waterbirds test baseline with original and corrected labels.
- CLIP pooled and projected image representations, direct-logit reconstruction check, PCA, original-space distance heatmap and nearest-neighbor checks.
- A fixed 200-image balanced representation sample, with a nested 32-parent sample for controlled text edits, integrated gradients and equal-area patch interventions.
- Paired blank/correct/misleading/neutral text conditions; a validation-split numerical pilot; attribution completeness diagnostics; gray and blur patch controls; parent-image bootstrap intervals.

The cached dataset has no bird masks. Section 9 segments the 32 parent images with `rembg` (U²-Net) and measures attribution and score sensitivity on the bird versus a shape-matched background region. The masks must be checked by eye before those results are used (see below). Independent human-only Phase II findings and final human reflection are still needed for a factual cross-pair comparison.

## Run locally

The working environment on this machine is `D:/Conda/envs/ai-vis/python.exe`, Python 3.12.16, with NVIDIA GPU support. Package versions and device information are saved in `outputs/manifests/`.

1. Activate a compatible Python environment and install PyTorch appropriate for the device. Install `requirements.txt` for the scientific dependencies; notebook execution dependencies can also be installed in a separate Jupyter environment.
2. Open the notebook, select the analysis environment's Python kernel, then restart and run all. It runs from the notebook folder or elsewhere inside the repository.
3. Alternatively, from an environment containing `nbformat`, `nbclient` and `jupyter-client`, execute:

```powershell
python run_notebook.py --kernel-python D:/Conda/envs/ai-vis/python.exe
```

This registers only a temporary project-local kernel specification inside the ignored cache. It does not change globally installed kernels. The runner saves notebook outputs even if a cell fails, so check the final success message and saved errors.

The code uses the original cached Arrow splits in `Phase_1/Manual Team/cache/` when present, preserving them unchanged and recording their hashes. Otherwise it downloads `grodino/waterbirds`. The public CLIP checkpoint downloads to the phase cache on first run. Subsequent runs reuse cached embeddings and attribution maps; intermediate edits and figures are regenerated.

Set `AIVIS_PHASE2_CACHE` to relocate the cache. By default it is repository-root `.cache/phase2/`, excluded from Git. Keep this directory between runs for faster reproduction. The validation pilot table records the development checks used to choose the reference/integration settings; it is displayed in the notebook and can be regenerated with `run_validation_pilot.py`.

## Artifacts

| Location | Content |
|---|---|
| `phase2/analysis.py` | Data, model, representation, attribution and intervention computations |
| `phase2/figures.py` | Figures displayed in the notebook and saved as PNG/SVG |
| `outputs/figures/` | Final figures and example sheets |
| `outputs/tables/` | Baselines, stable sample IDs, paired measurements, diagnostics and summaries |
| `outputs/manifests/` | Settings, revisions, file hashes, preprocessing and environment |
| `../../ai-interactions/phase2/` | Important prompts, implementation decisions, failures and checks |
| External/configurable ignored cache | Model weights, embeddings and per-image attribution arrays |

## Bird mask check (Section 9)

The first run of Section 9 downloads the U²-Net weights (about 170 MB) into the phase cache, writes the masks to the cache and shows a contact sheet (`outputs/figures/fig8_bird_mask_sheet.png`). It also creates `outputs/tables/bird_mask_review.csv`. Look at every mask on the sheet and fill in `human_ok` (1 = the outline covers the bird and little else, 0 = reject) with a short `human_note` for rejections, then rerun the notebook. Until all rows are filled in, the notebook marks the Section 9 results as provisional. Masks are cached, so the rerun only repeats the inexpensive measurements.

## Verification and joint completion

Run `python tests/test_analysis.py` in the analysis environment to check integrated-gradient mathematics on a known linear model, target-sign reversal, matched overlay controls, deterministic nested sampling, cosine distances, the clean-mask rule and the shape-matched background controls. The actual-model checks and diagnostics appear in the report.

Both participants should review the scientific interpretation and example selection. Add the human-only pair's actual Phase II results before writing a comparison; do not infer them from Phase I. The final cross-phase human reflection belongs at repository-root `ai_reflection_final.md` when ready, and any meaningful supplementary findings belong at repository-root `suppl.md`. Confirm presentation duration and submission details on Moodle.
