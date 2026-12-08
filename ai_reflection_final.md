# Reflection on GenAI use (final)

This file covers both phases. Part A repeats the midpoint reflection on Phase I. Part B covers Phase II, where the pairs swapped roles: the AI-aided pair is now Parimala Sabau and Farshid Famil Irani, and Mohamed Ali and Rostislav Budarin work without AI. Part C compares the two phases.

# Part A: Phase I

**AI-aided pair:** Mohamed Ali (k01635875), Rostislav Budarin (k12348049)
**GenAI used:** Claude (Opus 5.5) in Claude Code

## A1. How we worked
1. **Brainstorming.** We gave the model the course material and our registered project idea and brainstormed different directions for examining our research question with it. We decided on one idea: a controlled cue-conflict study. It asks which cue CLIP follows when the bird, the background and text written on the image disagree.
2. **Master prompt.** We then created a master prompt with the model that describes the whole Phase I: the analyses, the figures, and five check-ins where the AI stops and we decide.
3. **Execution.** A Claude Code session carried out the prompt and built the notebook, the figures and the interactive explorer. At the check-ins we reviewed its results and made the decisions: replacing two background images, choosing the explorer design, and deciding which points of the final critique to fix.
4. **Critique.** At the end we had the AI review its own analysis, fixed the main weaknesses it found, and updated our findings.

Every step is logged in `ai-interactions/phase1/`.

## A2. Failure patterns
- The AI sometimes made claims after only a shallow check, e.g. about the Python setup on our PC.
- Some draft text and figure titles were written before the numbers existed and had to be corrected.
- One planned method (making background images by inpainting) did not work and was replaced.
- Some first-draft statistics were too optimistic; the critique step corrected them.

## A3. Best practices
- Brainstorm first, then put the agreed plan into one master prompt.
- Build in check-ins where we decide, instead of letting the AI run unchecked.
- Every number in the text must come from executed code, with automatic checks for the claims.
- Look at the inputs (e.g. contact sheets of the edited images) before running an experiment.
- End with a critique pass where the AI reviews its own results.

## A4. Comparison of the AI-aided and human-only pairs
**Human-only pair:** Parimala Sabau (k52104490), Farshid Famil Irani (k12518385), notebook `Phase_1/Manual Team/Analysis.ipynb`.

### Workflow
- **Human-only pair:** first brainstormed and wrote overviews of what can be done, creating the notebook outline (sections 1-12), then manually tried out different options for coding the baseline, subgroup metrics, background bias, typographic attacks, then the plots and the write-up. The experiment was kept small and fixed: 50 images per group, 3 text conditions, one font size and one text position.
- **AI-aided pair:** brainstorm, master prompt, execution by the agent with five check-ins, then an AI critique pass (A1). The agent wrote most of the code, and we spent most of our time reviewing and deciding.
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

# Part B: Phase II

**AI-aided pair:** Parimala Sabau (k52104490), Farshid Famil Irani (k12518385)
**GenAI used:** Codex (exact model/version not recorded) for the template and the main implementation; Claude (Opus 5.5) in Claude Code for the review and the bird-mask extension.
**Notebook:** `Phase_2/AI Team/phase2_ai_pair.ipynb`

## B1. How we worked
1. **Template.** Codex read the course PDFs, the repository and the Phase I task description, and proposed the two internal analyses: embedding projections with distance checks, and integrated-gradients attribution checked by patch occlusion. It first wrote the notebook as instructions for the team. We corrected this: the notebook is the presented report and must show the steps we took, so the coordination text moved to the README (`00_template_preparation.md`).
2. **Implementation.** We then asked the agent to implement the whole investigation and to ask us when something was unclear. Codex built the analysis package, ran it on the GPU and wrote the report. It made most of the method choices itself within that permission, for example changing the attribution reference from gray to blur after a pilot on the validation split (`01_implementation.md`).
3. **Review.** In a second session with Claude Code we checked the report against the five follow-up questions the Phase I AI pair had listed. We decided that Phase II must answer and refer to the Phase I questions, and asked the agent to bring the work to an acceptable baseline (`02_bird_masks.md`).
4. **Extension.** The biggest gap was that the report could not say how much evidence lies on the bird, because there were no bird masks. We had Claude Code add a mask step with a human contact-sheet check and a bird-vs-background intervention (new Section 9).

Every step is logged in `ai-interactions/phase2/`.

## B2. Failure patterns
- **Status claims ran ahead of the humans.** The notebook was marked "executed and verified" after the code ran, although neither of us had reviewed the conclusions yet. The notebook itself states that human acceptance is still missing.
- **Hard-to-read report.** The text is careful about its limits but dense and hedged, which makes it hard to see what was done and what the main numbers mean.
- **Gaps were deferred, not solved.** Without masks, the agent dropped the bird/background question instead of looking for another way to get masks. A segmentation model, which the Phase I AI pair had already used, was enough.
- **Numerical and execution problems.** Attribution with a gray reference and 128 integration steps failed the completeness check. There was also a column used before it existed, figures that were not embedded in the saved notebook, and a syntax error in a generated cell. All were caught by the agent's own checks and fixed (`01_implementation.md`).
- **Environment assumptions.** The code only finds fonts at Windows and Linux paths, so it does not run on a Mac unchanged.

## B3. Best practices
- Give the agent the questions from the previous phase explicitly and ask it to map each one to an analysis, or to say why it is left out.
- Validate the method on a separate split before running on the test set. The pilot on the validation split caught the unstable attribution settings before any test result was produced.
- Check explanations by intervention, not by how the maps look: patch occlusion, and now bird vs. shape-matched background.
- Put a human check into the pipeline itself (the mask review file), so results are marked provisional until it is done.
- Check the finished report against the questions you set out to answer, not only against its own claims.
- Don't let "the code ran" count as "we accept the results". Record human acceptance separately in the interaction log.

## B4. Comparison of the AI-aided and human-only pairs
**Human-only pair:** Mohamed Ali (k01635875), Rostislav Budarin (k12348049).

### Workflow
- **AI-aided pair:** template, agent implementation with few check-ins, then a separate review session and an extension (B1).
- **Human-only pair:** Based on the Phase I question, we brainstormed a list of possible methods and chose two. In the notebook we split each method into small steps (divide and conquer) and worked out how to do each one from the library documentation, which took a lot of time.

### Visual outputs
- **AI-aided pair:** PCA maps of the image embeddings, a cosine-distance heatmap, paired text-edit examples, integrated-gradients heatmaps, attribution and completeness summaries, and attribution-vs-occlusion plots (Figures 1-7). The bird-mask contact sheet and bird-attribution figure (8-9) are pending the rerun.
- **Human-only pair:** Grad-CAM heatmaps for correct and wrong examples, a box plot of the background share of the heat, a nearest-neighbour bar chart, and an example strip of a wrong landbird with its neighbours.

### Findings
- **AI-aided pair**:
  - The image embeddings carry background information: nearest neighbours share the background 26 percentage points more often than chance.
  - Misleading text lowers the true-class margin by about 5.4 compared with a blank band, and flips 26 of 32 predictions.
  - Neutral text moves the embedding further than misleading text but flips none, so the size of the move does not explain the decision.
  - High-attribution patches change the score more than random ones.
- **Human-only pair:**
  - Landbirds on water: only 45.1% are classified correctly.
  - Grad-CAM: the correct cases put more heat on the background than the wrong ones (median excess +0.08 vs +0.04), so background focus does not explain the errors.
  - Nearest neighbours: wrong landbirds have more waterbird neighbours than correct ones (15.6% vs 3.4%), so CLIP places them closer to waterbirds.
- **Agreement / disagreement:** TODO

# Part C: Across both phases

- **Structure decides how much control we keep.** In Phase I the master prompt had five fixed check-ins, and the students made the key decisions. In Phase II we gave the agent broad permission to implement, and most method choices were made by the agent and only reviewed afterwards. The Phase I way kept the work closer to our own questions.
- **Both phases needed a separate review step.** In Phase I the AI critique reversed one finding and dropped two. In Phase II the human review found that the report missed the questions Phase I had handed over. Neither problem was visible from the generated report alone.
- **AI widens the scope, humans keep it on track.** Both AI-aided studies were much larger than what the human-only pair built by hand in Phase I. The cost was the time spent checking, and the risk of answering a question nobody asked.
- **Independent work by the two pairs is a useful check.** In Phase I the two pairs reproduced each other's baseline numbers. TODO: check whether that holds in Phase II once the human-only results are in.
