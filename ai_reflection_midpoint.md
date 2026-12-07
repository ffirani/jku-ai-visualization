# Reflection on GenAI use in Phase I (midpoint)

**AI-aided pair:** Mohamed Ali (k01635875), Rostislav Budarin (k12348049)
**GenAI used:** Claude (Opus 5.5) in Claude Code

## 1. How we worked
1. **Brainstorming.** We gave the model the course material and our registered project idea and brainstormed different directions for examining our research question with it. We decided on one idea: a controlled cue-conflict study. It asks which cue CLIP follows when the bird, the background and text written on the image disagree.
2. **Master prompt.** We then created a master prompt with the model that describes the whole Phase I: the analyses, the figures, and five check-ins where the AI stops and we decide.
3. **Execution.** A Claude Code session carried out the prompt and built the notebook, the figures and the interactive explorer. At the check-ins we reviewed its results and made the decisions: replacing two background images, choosing the explorer design, and deciding which points of the final critique to fix.
4. **Critique.** At the end we had the AI review its own analysis, fixed the main weaknesses it found, and updated our findings.

Every step is logged in `ai-interactions/phase1/`.



## 2. Failure patterns
- The AI sometimes made claims after only a shallow check, e.g. about the Python setup on our PC.
- Some draft text and figure titles were written before the numbers existed and had to be corrected.
- One planned method (making background images by inpainting) did not work and was replaced.
- Some first-draft statistics were too optimistic; the critique step corrected them.

## 3. Best practices
- Brainstorm first, then put the agreed plan into one master prompt.
- Build in check-ins where we decide, instead of letting the AI run unchecked.
- Every number in the text must come from executed code, with automatic checks for the claims.
- Look at the inputs (e.g. contact sheets of the edited images) before running an experiment.
- End with a critique pass where the AI reviews its own results.

## 4. Comparison of the AI-aided and human-only pairs
**Human-only pair:** Parimala Sabau (k52104490), Farshid Famil Irani (k12518385), notebook `Phase_1/Manual Team/Analysis.ipynb`.

### Workflow
- **Human-only pair:** first brainstormed and wrote overviews of what can be done, creating the notebook outline (sections 1-12), then manually tried out different options for coding the baseline, subgroup metrics, background bias, typographic attacks, then the plots and the write-up. The experiment was kept small and fixed: 50 images per group, 3 text conditions, one font size and one text position.
- **AI-aided pair:** brainstorm, master prompt, execution by the agent with five check-ins, then an AI critique pass (section 1). The agent wrote most of the code, and we spent most of our time reviewing and deciding.
- **Difference:** with the AI, the scope was much larger: segmentation masks, 20 background plates, about 360,000 edited images, prompt variants, a projection and an explorer. Most of our effort went into checking the work, not writing it. The human-only pair wrote less, but they wrote and understood every line themselves.
- **Exchange:** the human-only pair took over the "tern" label fix that the AI-aided pair found, and applied it in a separate copy of the dataset.

### Visual outputs
- **Human-only pair:** standard matplotlib charts in the notebook: subgroup accuracy with bootstrap CIs, margin histograms and box plots, grids of the most confident correct and wrong images, flip-rate bars split by direction, Δm box plots and a prediction-shift scatter plot (original vs. edited margin).
- **AI-aided pair:** more than 15 figures saved as PNG and SVG, including dose-response curves, word vs. scene comparisons, output projections and quality-control contact sheets of the edited inputs. On top of that, an interactive offline explorer with lasso selection, a species table and per-bird condition strips.
- **Difference:** the human-only figures are simple and quick to read. The AI-aided figures answer more specific questions, but each one needs more explanation, and an interactive tool needs a demo, so it is harder to show in a short video.

### Findings
- **Agreement:** both pairs found the same baseline pattern (landbirds on water only 45.1% correct), the same pull towards "waterbird" on water backgrounds, and that written text moves CLIP more than the background. Both also point to kingfishers as a hard landbird case.
- **Only the human-only pair:** neutral text ("hello") still flips 16-20% of the images in the two conflict groups. Correct text fixes 21 of 26 wrong landbird-on-water images. Misleading text flips landbirds on water least (32%), because about half of them are already predicted as waterbird.
- **Only the AI-aided pair:** the "tern" label bug, the split of the errors into background vs. label definition, that rewording the prompts does not remove the shortcut, dose-response curves for the size of the bird and the text, that the same weakly recognised birds fall for both cues, and that CLIP's default leans towards "waterbird".
- **Numbers to reconcile:** the human-only findings text gives 87.6% for landbirds on land, and the AI-aided pair gives 87.5% with the corrected labels. The findings were written on 2026-11-05, before the label fix was added on 2026-11-06, so the text should be updated with the numbers from the final run.
- **Robustness:** the attack setups differ (the human-only pair puts one size of text at the bottom; the AI-aided pair varies the size and puts the text away from the bird), but the direction of the effect is the same. The human-only attack results have no confidence intervals. The AI-aided results have CIs that resample species and plates, but first had to be corrected by the critique pass.

### What we take from the comparison
- The AI made a much larger study possible in the same time, but also produced more claims that needed checking. After the critique, one finding was reversed, one was reframed and two were dropped.
- The human-only pair's smaller study was easier to explain and to trust line by line, but left questions open that the AI-aided pair could test (other text sizes and positions, plates, prompt wording).
- Results from the two pairs check each other: the same baseline numbers and the same direction of the text effect, obtained with independent code, make both more believable.



