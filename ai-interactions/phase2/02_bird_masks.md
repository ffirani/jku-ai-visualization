# Phase II interaction - Bird masks and bird-versus-background evidence

- Date / participants: 2026-12-07, Parimala Sabau and Claude Code (Opus 5.5, `claude-opus-5-5`).
- AI tool and model/version actually used: Claude Code in VS Code, Claude Opus 5.5.
- Goal and affected notebook sections: check whether the Phase II notebook answers the Phase I follow-up questions, then add bird masks so attribution can be measured on the bird. New Section 9; Sections 1, 7 and the limitations were updated; later sections renumbered.

## Important prompt(s)

> we want to answer and refer to the questions from Phase 1. Continue working on getting the work to a acceptable baseline.

## Suggestions and decisions

| Suggestion | Accepted / rejected / refined / pending | Human reason | Affected artifact |
|---|---|---|---|
| The Phase II notebook answers none of the five Phase I questions fully; only text reading is partly covered | Accepted | Reviewed and accepted; Section 12 now lists the status of each Phase I question | Sections 0, 1, 12 |
| Use `rembg` (U²-Net) masks, because the local dataset has no file names to match the official CUB masks | Accepted | Reviewed and accepted | `phase2/analysis.py` |
| Reuse the Phase I AI pair's clean-mask rule and add a human contact-sheet check (`bird_mask_review.csv`) before results are used | Accepted | Reviewed and accepted; all 32 masks checked, 5 rejected | Section 9, `outputs/tables/bird_mask_review.csv` |
| Treat the overlay band as its own region so bird and background are compared on the same pixels in every condition | Accepted | Reviewed and accepted | Section 9 |
| Validate attribution by blurring/graying the bird versus the same bird shape shifted into the background | Accepted | Reviewed and accepted | Section 9, `fig9_bird_attribution` |
| Keep the new settings outside `CONFIG` so the existing embedding and attribution caches stay valid | Accepted | Reviewed and accepted | `phase2/analysis.py` |
| Rewrite the conclusion with direct answers to Q1-Q3 and a table of the Phase I questions; state that 3 misclassified parents are too few | Accepted | Reviewed and accepted | Sections 9, 10, 12 |

## Human verification and outcome

- Checks performed and supporting artifacts: the AI ran the unit tests for the new mask rule and background controls (5 tests pass; the overlay test needs a font the Mac lacks) and a dry run with synthetic images and a fake model. Farshid then ran the notebook on real data (commit `59f9a4e`) and checked all 32 masks on the contact sheet (`fig8_bird_mask_sheet.png`): 5 were rejected with a note in `bird_mask_review.csv`, 27 are used. We reviewed the results, the conclusion and the Phase I question table.
- Errors, misleading claims or unsuitable designs caught: a dry run found a crash when writing the mask manifest outside the repository; it was fixed. After the real run, the generated text still said "eight parents" per subgroup although 6-7 remain after exclusions; the code was changed to compute the count.
- What changed and what remains unresolved: Section 9 added and run; conclusion, findings and limitations updated. One rerun is needed so Section 9 prints the corrected subgroup count. `text_conditions` only knows Windows Arial and Linux DejaVu fonts, so the notebook does not run on macOS unchanged.
- Lesson for the final AI reflection: a report that runs and reads well can still miss the questions it was meant to answer. Only comparing it with the questions Phase I handed over showed the gap, and the fix (bird masks) was easy once we asked for it. Human checks belong inside the workflow: the mask review rejected 4 of the 31 masks that had passed the automatic clean-mask rule. Text written before the real run also has to be checked afterwards, since the dry run could not catch that "eight parents" became 6-7 after the review.
