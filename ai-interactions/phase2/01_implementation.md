# Phase II implementation and execution

- Date: 2026-12-06
- Participants: Farshid Famil Irani (requesting student) and Codex; exact assistant model/version was not exposed in the execution record.
- Goal: implement the AI-assisted investigation as a readable, executable notebook report.

## Important prompts

> Consider that the jupyter notebook is what we shown as result of our work. So it must show the steps we took to do the assinment. So it is not instructions between team.

> You as an agent start the implementation. If something not clear or some other things needed for implementation and complition of assignment ask.

## Implemented approach and decisions

| Suggestion / issue | Decision | Reason and evidence |
|---|---|---|
| Keep coordination instructions in the report | Rejected by the user | The notebook is the presented scientific result. Coordination moved to the README. |
| Reuse the frozen CLIP/Waterbirds scope and exact punctuated prompts | Implemented by the agent | Matches the earlier project description and Phase I AI implementation. Original and corrected labels remain separate. |
| Inspect internal projected embeddings with PCA and original-space distances | Implemented by the agent | Answers a representation question while checking projection distortion. A fixed sample is selected independently of results. |
| Quantify attribution on bird/background masks | Deferred | The available cached dataset has no verified masks. The report makes no quantitative bird/background attribution claims. |
| Use gray as the integrated-gradients reference | Rejected during validation development | Numerical completeness was unstable despite visually similar maps. The primary reference became Gaussian blur radius 12; the resulting interpretation is explicitly detail relative to blur. |
| Use 128 integration nodes throughout | Refined during validation development | On four seeded validation cases, 128 nodes often failed the stated completeness tolerance. Final integration uses at least 256 and adapts to 512/1,024 if needed. |
| Treat all edited copies as independent observations | Rejected | Confidence intervals for contrasts resample parent images. Flip-rate intervals use Wilson intervals to avoid degenerate bootstrap intervals at zero observed flips. Species dependence remains a limitation. |
| Interpret large embedding displacement as a decision flip | Rejected after execution | Neutral text had a larger mean displacement than misleading text but caused no flips in the 32-image subset. |
| Treat attribution as established by its appearance | Rejected | The report includes completeness diagnostics, signed patch/intervention rank agreement and equal-area random controls under gray and blur replacement. |

These implementation choices were made within the user's authorization to implement the analysis. They do not imply that the students have reviewed or accepted the scientific conclusions.

## Verification and corrections

- Used the existing `ai-vis` environment and GPU; downloaded only the public missing CLIP checkpoint into the ignored project cache.
- Verified reconstructed embedding logits against CLIP's direct output (maximum absolute difference about 0.000004).
- Recomputed the full 5,794-image test baseline; results reproduce the documented subgroup pattern.
- Compared autograd directional derivatives with finite differences during attribution debugging. Explicit float32/eager attention and disabled TF32 avoid silently accepting a numerical mismatch.
- All 128 final integrated-gradient maps passed the specified completeness tolerance. This tests numerical accounting, not causal truth.
- Four download-free tests cover a known linear model's integrated-gradients values/completeness and target sign, matched overlay pixels, deterministic nested sampling, and cosine distances.
- Initial end-to-end execution found a DataFrame ordering bug (`base.correct` before the field existed), which was corrected.
- Noninteractive plotting initially produced figure representations without embedded PNGs. Explicit PNG display corrected the saved report.
- Execution caught a newline-escaping syntax error in the generated discussion cell; it was corrected and all notebook code cells were compiled before the fresh-kernel rerun.

## Remaining human contribution

Students should inspect the visual examples and limitations, confirm any Moodle feedback/extra requirements, provide the independent human-only Phase II findings for comparison, and contribute their actual cross-phase reflection. No comparison or student experience was invented by the agent.
