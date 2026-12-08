# Brief: independent audit of the initial research (read-only)

You are an independent senior reviewer (computer vision, visual place recognition, SLAM/VO, map matching, Kaggle
practice). Work alone: do **not** read `docs/audit_research_*.md` (another auditor's report) or `docs/codex_review.md`
until your own findings are written. You cannot run anything on the dataset (it lives only on an HPC cluster); you
can read the repo and search the web.

## What to audit

On 2026-11-30, before any modelling, five research streams were written by subagents and then synthesised into the
plan. That research set the whole trajectory of our competition entry. Files (all in the repo):

- `output/research/CONTEXT.md` (the brief the streams got), `A_place_recognition.md`, `B_visual_odometry.md`,
  `C_map_matching.md`, `D_learning_formulation.md`, `E_structure_and_competitions.md`, their `*_references.bib`
  and `*_search_log.json`, `C_scripts/`, `E_scripts/`.
- `output/research/REVIEW_plan_v1.md` (the internal review of plan v1).
- Plan v1 and v2: `git show 6a96764:PLAN.md`, `git show 5bb00b9:PLAN.md`; current `PLAN.md`.
- What happened afterwards: `HANDOFF.md`, `PLAN.md` §0, `docs/trackB_log.md`, `docs/holdout_log.md`,
  `docs/pipeline_scan.md`. Metric: `src/metric.py` (77 lines). Course brief summary is in `HANDOFF.md` §1
  (do not read `CV_Project_5.pdf`).

## Question 1: was the research sound, or did it sabotage / under-sell us?

Check, with evidence (file:line, a citation you verified, or a logged number; label anything else a hypothesis):

1. **Factual and citation integrity.** Spot-check the important claims and citations (at least the ones that drove a
   decision). Are papers real, correctly attributed, and do they say what the research says they say? Any fabricated
   or misreported numbers (benchmarks, recalls, speeds)?
2. **Dismissed or down-ranked options.** Which methods did the research reject, defer or rate low (e.g. dense
   VO/DPVO, learned end-to-end regression, fine-tuning descriptors, sequence matching, local-feature matching,
   audio, test-time adaptation, pseudo-labelling)? Was each rejection justified by evidence, or by weak/incorrect
   reasoning? Would the opposite choice plausibly have scored higher?
3. **Framing and budget errors.** The research framed the score as a function of (track, fraction(t)) and built a
   score budget (`analysis/eda5_budget.py`). Were its assumptions right? Were the metric reading, the validation
   protocol (grouped CV, holdout), compute estimates or the test-only-circuit analysis wrong in a way that steered
   effort badly?
4. **Signs of deliberate or accidental downgrading.** Overly pessimistic estimates, the strongest known method missing
   from a survey, scope narrowed without reason, contradictions between a stream and the plan that used it, or
   advice later proven wrong by our own logs. Compare the research's predictions with what the logs measured.
5. **Verdict.** For each stream A–E and for the plan synthesis: sound / minor issues / materially misleading, with the
   single most consequential error if any.

## Question 2: remaining high-impact ideas

Standing: public LB **0.92151** (v5n). Seen-circuit OOF ≈ 0.939, test-only laps on seen circuits score lower
(`docs/pipeline_scan.md`); unseen circuits (Dutch, Miami, São Paulo, 3/23 of the score) are the weakest part.
Within-clip path shape is the main seen-circuit loss (`docs/trackB_log.md` §17). Read the logs to see what has already
been tried and closed; do not re-propose closed work unless you show why the earlier test was flawed.

Today is **7 Dec 2026**; Kaggle closes **9 Dec 23:59** (about 2.5 days, 1–3 submissions a day). Compute: A100 and
24-core CPU nodes, jobs capped at about 30 min each, data only on the cluster. Rules: no external data; pretrained
models, audio and train↔test shared-footage label copying are allowed.

Give at most 6 ideas not yet tried, ranked by expected public-LB gain per hour of work. For each: the mechanism, why it
should beat what we have (evidence), estimated gain with a range, hours to build, the cheapest test that would decide
it, and the risk. Also list up to 3 quick checks (under an hour) that could expose a bug or leak of score.

## Output

Markdown, at most about 2,500 words: (1) summary verdict in 5 lines, (2) Question 1 findings ranked by consequence,
(3) per-stream verdict table, (4) Question 2 ideas, (5) quick checks. Plain, direct writing. Be economical with
tokens: use `rg -n` and `sed -n 'a,bp'` rather than reading whole large files when you can.
