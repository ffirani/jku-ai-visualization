# Phase II interaction - Bird masks and bird-versus-background evidence

- Date / participants: 2026-12-07, Parimala Sabau and Claude Code (Opus 5.5, `claude-opus-5-5`).
- AI tool and model/version actually used: Claude Code in VS Code, Claude Opus 5.5.
- Goal and affected notebook sections: check whether the Phase II notebook answers the Phase I follow-up questions, then add bird masks so attribution can be measured on the bird. New Section 9; Sections 1, 7 and the limitations were updated; later sections renumbered.

## Important prompt(s)

> we want to answer and refer to the questions from Phase 1. Continue working on getting the work to a acceptable baseline.

## Suggestions and decisions

| Suggestion | Accepted / rejected / refined / pending | Human reason | Affected artifact |
|---|---|---|---|
| The Phase II notebook answers none of the five Phase I questions fully; only text reading is partly covered | Pending | TODO | - |
| Use `rembg` (U²-Net) masks, because the local dataset has no file names to match the official CUB masks | Accepted for implementation (asked to write it) | TODO | `phase2/analysis.py` |
| Reuse the Phase I AI pair's clean-mask rule and add a human contact-sheet check (`bird_mask_review.csv`) before results are used | Pending | TODO | Section 9, `outputs/tables/bird_mask_review.csv` |
| Treat the overlay band as its own region so bird and background are compared on the same pixels in every condition | Pending | TODO | Section 9 |
| Validate attribution by blurring/graying the bird versus the same bird shape shifted into the background | Pending | TODO | Section 9, `fig9_bird_attribution` |
| Keep the new settings outside `CONFIG` so the existing embedding and attribution caches stay valid | Pending | TODO | `phase2/analysis.py` |
| Run on Farshid's PC (reuses cached attribution maps) instead of recomputing on a Mac | Pending: machine not decided | TODO | - |

## Human verification and outcome

- Checks performed and supporting artifacts: the AI ran the unit tests for the new mask rule and background controls (5 of the existing/new tests pass; the overlay test was not run because the Mac has neither font it expects) and a dry run of all new steps with synthetic images and a fake model. **The new section has not been run on real data.** TODO: human check of the mask contact sheet.
- Errors, misleading claims or unsuitable designs caught: a dry run found a crash when writing the mask manifest outside the repository; it was fixed. TODO
- What changed and what remains unresolved: Section 9 code and text added; the notebook is marked `edited_pending_rerun`. The rerun, the mask review and the interpretation of the results remain. `text_conditions` only knows Windows Arial and Linux DejaVu fonts, so the notebook does not run on macOS unchanged.
- Lesson for the final AI reflection: TODO
