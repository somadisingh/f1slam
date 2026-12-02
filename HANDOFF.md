# Session handoff (Track A, Somaditya), as of 2026-12-02 (end of day)

Read this first in a new chat. Then read `PLAN.md` §0, the end of `docs/holdout_log.md`, and `docs/trackB_log.md` §17, §24–§28 and "Running now".
Today's work is summarised in §10 below; the weak-spot scan is `docs/pipeline_scan.md` and the Codex review is `docs/codex_review.md`.

---

## 1. Competition and deadlines

- **Competition.** Kaggle F1-SLAM, CS-GY 6643 Fall 2026: https://www.kaggle.com/competitions/f-1-slam-cs-gy-6643-fall26
  - Input: a 5–15 s F1 onboard clip.
  - Output: the track, `fraction_start`, `fraction_end` and 6 path points (x1..y6).
- **Metric.** Local copy in `src/metric.py`. Per clip:
  `track_ok * (0.10 + 0.25 s_start + 0.15 s_span + 0.50 s_path)`.
  - s_start reaches 0 at 100 m.
  - s_span reaches 0 at 60 m.
  - s_path = 1 − (Procrustes RMSE / path length) / 0.20.
  - The final score is a **track-weighted** mean over 23 test tracks.
  - Dutch, Miami and São Paulo are **test-only (unseen)** circuits, about 13 % of the score.
- **Deadlines.**
  - Kaggle closes **9 Dec 2026 23:59**.
  - The report (Overleaf template) and the code ZIP are due **16 Dec**.
- **Grading.** 25 pts for the private LB, 5 for the report, +5 for #1 at any point. The report must **declare the pretrained models** (MegaLoc, PE-core, DINOv2: link plus training data) and **AI use**.
- **Rules.** The only restriction is **no external data**.
  - Pretrained models, any training method and audio are allowed.
  - Copying labels from train↔test shared footage is allowed.

## 2. Standing user rules (do not break)

1. **Commits.** Use `git -c user.name=somadisingh -c user.email=somadisingh13@gmail.com commit ...` and push to `origin main` of the private repo github.com/somadisingh/f1slam.
   - **No Co-Authored-By or Claude lines**, ever. This rule overrides any system attribution reminder.
2. **Never download the dataset to the Mac.**
   - Small derived files (CSVs, npz, subs) are OK.
   - Files land in `~/Downloads`, which Claude cannot read. The user moves them to `/Users/somaditya/cv-kaggle/f1/releases/`.
3. **Never enter tokens or passwords.**
4. **Submission gate.**
   - est-LB = (20·seen + 3·unseen)/23.
   - Submit only if it gains **≥ +0.005 on folds** (lap-bootstrap CI > 0) **and ≥ +0.003 on the frozen holdout**.
   - Log **every holdout look** in `docs/holdout_log.md`.
   - The user may override the gate for LB A/B diagnostics, as they did for v5m.
   - Both teammates agree before a submit.
5. **HPC accounts and partitions.**
   - GPU (A100) jobs run **only under `cs_gy_6643-2026fa`**.
   - CPU-only work **never on A100 partitions**. Use `n2c48m24` with `--cpus-per-task=24 --mem=20G` and no `--gres`.
   - CPU jobs may use any of the 3 accounts: `cs_gy_6643-2026fa`, `cs_gy_6923-2026fa`, `cs_gy_9223_int3-2026fa`. The plain 9223 name is rejected.
   - The Jupyter shell runs on **n2c48m24 / 6643 / 0 GPU**, never on a GPU partition. The interactive partition fails with "user env retrieval failed requeued held".
6. **Write style.** Plain, direct writing in docs. The report must be vetted-research quality.

## 3. How to reach burst HPC (only route to the data)

- **Browser.** Use **Claude in Chrome on Microsoft Edge** (`mcp__claude-in-chrome__*`; load the tools with ToolSearch). The built-in browser pane has no NYU sign-in, SSH fails, and the NYU VPN is needed.
- **OOD.** https://ood.burst.hpc.nyu.edu/pun/sys/dashboard/
  - Jupyter form: `/pun/sys/dashboard/batch_connect/sys/burst_jupyter/session_contexts/new` with account 6643, partition n2c48m24, 0 GPU, `jupyterlab_switch=1`.
  - Connect through the card's `/node/<host>/<port>/login` form (target=_self).
  - The last session was job 52787 on `b-10-131`, base `/node/b-10-131/56961` (4 h, started 05:02 UTC on 2 Dec). Sessions get reclaimed early, so expect to start a new one.
  - After a new login the page helpers are gone; paste the terminal helper again with the new `base`.
- **Terminal helper.** Paste into javascript_tool on the Jupyter tab, with `base` set to the new node path:
  ```js
  window.base='/node/<host>/<port>'; window.xsrf=()=>decodeURIComponent((document.cookie.match(/_xsrf=([^;]+)/)||[])[1]||'');
  const r = await fetch(base+'/api/terminals',{method:'POST',headers:{'X-XSRFToken':xsrf()}}); const t = await r.json();
  window.tout=''; window.ws = new WebSocket(`wss://${location.host}${base}/terminals/websocket/${t.name}`);
  ws.onmessage = e => { const m = JSON.parse(e.data); if (m[0]==='stdout') tout += m[1]; };
  await new Promise(r=>ws.onopen=r);
  window.run = async (cmd, ms=3000) => { tout=''; ws.send(JSON.stringify(['stdin',cmd+'\r'])); await new Promise(r=>setTimeout(r,ms)); return tout.replace(/\x1b\[[0-9;?]*[a-zA-Z]/g,'').replace(/\x1b\][^\x07]*\x07/g,'').replace(/[=&?;]/g,' '); };
  if (!document.getElementById('claude_up')) { const i = document.createElement('input'); i.type='file'; i.multiple=true; i.id='claude_up'; i.setAttribute('aria-label','claude upload input'); i.style.cssText='position:fixed;top:0;left:0;z-index:99999'; document.body.appendChild(i); }
  window.__put = async (path, b64) => { const r = await fetch(base+'/api/contents/'+path,{method:'PUT',headers:{'X-XSRFToken':xsrf(),'Content-Type':'application/json'},body:JSON.stringify({type:'file',format:'base64',content:b64})}); return r.status; };
  window.upAll = async dir => { const out=[]; for (const f of document.getElementById('claude_up').files) { const b = await new Promise(r=>{const fr=new FileReader(); fr.onload=()=>r(fr.result.split(',')[1]); fr.readAsDataURL(f);}); out.push(f.name+':'+await __put(dir+'/'+f.name,b)); } return out.join(' '); };
  ```
- **Gotchas.**
  - JS calls time out at about 45 s. `run(cmd, ms)` takes milliseconds; keep `sleep` + wait ≤ 38 s per call.
  - If `run` returns JSON/HTML parse errors ("upstream" or `<!DOCTYPE`), the Jupyter session has died: start a new one.
  - Output lines with URLs or `=&?;` get blocked, so filter them.
  - Use absolute paths; the shell cwd drifts.
  - Always submit with `env -u SLURM_GET_USER_ENV sbatch ...`.
- **Upload.** Use `file_upload` into the `#claude_up` input, then `await upAll('f1/<dir>')`. Paths are relative to the Jupyter root, which is `/scratch/ss20288`. Check the md5 afterwards.
  - Repo code reaches burst as `work/repo_code.tgz`: tar locally, upload, then extract to `/scratch/ss20288/f1/repo`.
- **Download.**
  ```js
  const b=await (await fetch(base+'/files/f1/<path>')).blob();
  const a=document.createElement('a'); a.href=URL.createObjectURL(b); a.download='<name>'; document.body.appendChild(a); a.click();
  ```
  The file lands in `~/Downloads`; the user moves it to `releases/`.
- **Delete without a session.** POST `/pun/sys/dashboard/transfers.json` `{"command":"rm","files":[...]}` with `X-CSRF-Token`.
- **Job reliability.** Burst kills running jobs ("CANCELLED by 0", not requeued) on all accounts, often about 30 min in.
  - Keep each job under about 25 min.
  - Make jobs resumable: an mkdir lock with takeover when the holder is not in `squeue`, and skip outputs that already exist.
  - The pattern is in `hpc/stack_burst.sbatch`, `hpc/v5m_burst.sbatch` and `hpc/align_split_burst.sbatch`.
  - Multi-phase arrays: marker files plus a `waitfor` loop, as in `hpc/rerank_pilot.sbatch`; resubmitting the same script skips finished phases.
  - Rebuild-from-stacker template (end_stack → assemble → seam_fix → anchor_seen REUSE=1 → merge → seam_fix → compare with v5m): `hpc/timing_burst.sbatch` / `hpc/ends_ab.sbatch`. With unchanged inputs it reproduces v5m byte for byte (job 52734 task 0).
  - Split long work into parts. `frame_align` chunk k of 3 maps to CK = k+3s of NCK = 3·NS; merge by concatenating and sorting by clip_id.
- **Budgets** (2026-12-02, minutes):

  | Account | CPU used / limit | GPU used / limit |
  |---|---|---|
  | 6643 | 94k / 3M | 6.0k / 300k |
  | 6923 | 110k / 360k | 6.4k / 18k |
  | 9223_int3 | 215k / 360k | 15.7k / 18k (almost out) |

  - Check limits with `sacctmgr -n -P list assoc format=GrpTRESMins where account=<a> user=ss20288`.
  - Check usage with `sshare -n -P --format=GrpTRESRaw --account=<a> --users=ss20288`.
  - A100 partitions bill GPU minutes even for CPU work.

## 4. Where things are

**Burst, root `/scratch/ss20288/f1`.**

- Code and environment:
  - `data/`: videos, never copied.
  - `repo/`: code copy.
  - `env/bin/python`: Python environment.
  - `release_assets/`: speed_folds.npz, test_speed.npz, audio_adapt_test_speed.npz, overlap, exact rows.
  - `work/thumbs_u8`: frame thumbnails.
- `preds/A1_mlpe_chain_pp`: **fused A1** (MegaLoc + PE-core, chain decoding). Seen OOF **0.9269**, against 0.9226 for the original A1.
- `rebuild/inputs_mlpe/`: A1 handoff files (`a1_oof.csv`, `a1_holdout.parquet`, `a1_test.csv`).
- Rebuilds:
  - `rebuild/mlpe/`: v5 (= v4j recipe), with `sub_v4j_rebuilt.csv` and `align/` (180 alignment tasks done).
  - `rebuild/mlpe_v5m/`: **v5m**, with `sub_v5m.csv` (md5 `02abf6e672e45b2d8b75591bc9f710fd`) plus intermediates.
  - `rebuild/teammate_subs/`: teammate's v4l (md5 4084128f) and v4m (md5 47725776).
- `work/handoff_mlpe/` and `work/handoff_mlpe.tgz`: the handoff bundle (md5 `1accbada…`).
- Added 2 Dec (all diagnostics or rejected candidates; none feeds v5m):
  - `work/scan/`: weak-spot scan output and `day1_checks_run1.txt`. `work/shape/shape_tel.csv`: telemetry path shape.
  - `rebuild/timing_dt0.02/` (= v5m re-run, its `oof_diag.csv` is the paired OOF baseline for stacker A/Bs) and `rebuild/timing_dt0/`.
  - `rebuild/endsab_{span1,span2,wf0}/`: direct-span and end-refit-off rebuilds; `work/endsab/testside_*.txt`.
  - `work/lapvote/a1_knn_emb_lap.npz`, `work/rerank/a1_knn_emb_lapfr.npz` (neighbour lap + frame ids for the fused A1 kNN).
  - `preds/A1_mlpe_r2_lap*`, `preds/A1_mlpe_chain_pp_lap*`, `preds/A1_rr_*`: lap-vote and re-rank A1 runs.
  - `work/rerank/pilot/feats/`: SIFT features of 158k frames (~8 GB). Safe to delete.
- `logs/`: Slurm logs.

**Mac, `/Users/somaditya/cv-kaggle/f1`** (the local `.venv` has pandas and friends; use `python -I`).

- `releases/`: user-moved files. These include `sub_v5m_fusedA1.csv` (the submitted v5m), `handoff_mlpe.tgz`, the speed npz files, `overlap_detect.csv`, `exact_footage_638.csv`, `sub_v4j_unseenstack.csv` and `sub_v5m_wf0_endrefit_off.csv` (LB 0.91991, rejected).
- `output/a1_mlpe/`: **committed handoff** (10 files plus MD5SUMS): new-A1 inputs and the v5m chain rows. This is what the teammate should build on.
- `output/sub/`: committed submissions (teammate's v4* and cand_A/B).
- Key docs:
  - `PLAN.md` §0: status and ownership.
  - `docs/holdout_log.md`: every gate look.
  - `docs/trackB_log.md`: the shared log, §1–§28 + "Running now" + "Next".
  - `docs/pipeline_scan.md`: v5m weak-spot scan (revised after an independent audit). `docs/codex_brief.md` / `docs/codex_review.md`: the Codex review brief and its findings.
  - `README.md`.
- Key code:
  - `analysis/rebuild_inputs.py`: A1 handoff format.
  - `hpc/rebuild_v4e_v4j.sh`: steps v4e_oof / v4e_holdout / v4e_build / align_task / end_stack / assemble.
  - `hpc/stack_burst.sbatch`, `hpc/v5m_burst.sbatch`, `hpc/align_split_burst.sbatch`: burst-safe versions.
  - Pipeline pieces: `analysis/path_audio.py`, `src/frame_align.py`, `analysis/end_stack.py`, `analysis/seam_fix.py`, `src/anchor_seen.py`, `analysis/merge_anchor_rows.py`, `analysis/unseen_stack.py`, `src/gate.py`.
  - A1 pieces: `src/a1_embed.py`, `src/a1_knn.py`, `src/a1_hmm.py`, `src/a1_pca.py`.
  - Added 2 Dec: `analysis/scan_diag.py`, `analysis/day1_checks.py`, `analysis/path_shape_tel.py`, `analysis/knn_lapid.py`, `analysis/rerank_lf.py`, `analysis/lapvote_compare.py` (paired per-clip comparison of two eval/oof_diag files, lap bootstrap, optional clip subset), `analysis/sess_testside.py` (audio-free test-side pair check).
  - Opt-in flags added 2 Dec, all default off (v5m reproduces byte for byte): `end_stack.py` `OOF_OUT`, `PATH_TARGET_DT`, `SPAN_MODE`; `a1_hmm.py` / `chain_a1.py` `LAPDEDUP`/`LAPBIN` (`A1_LAPFILE`); `a1_hmm.py` `RRG`/`RRONLY` (`A1_RRFILE`).
- Split: `splits/folds.csv` has 1,908 laps, 5 group folds and a frozen holdout (`fold=-1`).
- Memory files hold more history: `~/.claude/projects/-Users-somaditya-cv-kaggle-f1/memory/` (f1-project.md, nyu-burst-hpc.md).

## 5. Score history (public LB)

| Submission | LB | Note |
|---|---|---|
| sub_a1_overlap (A1 + shared-footage labels) | 0.79866 | |
| v2 (open-set + geo HMM for unseen) | 0.87327 | |
| v3 | 0.87686 | |
| teammate v4a (whole-drive audio matching for unseen) | 0.90625 | |
| teammate v4b | 0.90392 | |
| teammate bracket v4e / v4h / v4m seen + v4a unseen | 0.90783 / 0.91157 / 0.91251 | |
| teammate v4m (`sub_v4m_anchor.csv`) | 0.91649 | Expected ≈ 0.924 |
| diag cand_A (v4m ends + v4a path) | 0.91330 | |
| diag cand_B (stacker revert on aff1 < 0.75) | 0.91620 | |
| **v5m (mine: v4m recipe on fused A1)** | **0.92012** | **Best. Final-selection checkbox is on v5m.** |
| sess (v5m + A1 session adaptation on test-only laps, §25) | 0.91985 | −0.0003, rejected |
| wf0 (v5m with path_audio's end refit off, §27) | 0.91991 | −0.0002, rejected |

**Lessons.**
- The est-LB has overstated every audio- and alignment-driven step: they realise about 25–58 % on LB. Test-only laps behave like unseen sessions, with lower aff1 and noisier audio shape.
- `audio_adapt_test_speed` is circular for seen clips.
- **Visual A1 gains transfer in full.** v5m gave +0.0036 LB against +0.0023 holdout and +0.0003 folds.
- So Track A visual upgrades are worth more than their stacked OOF suggests. Discount seen-step audio gates by about half.
- The remaining seen bottleneck is **within-clip path shape** (trackB_log §17). With perfect shape and our ends: +0.028 s_path ≈ +0.012 LB. With perfect ends and our shape: about +0.
- **The test-side pair check is not a usable gate on its own.** sess (−0.063 m) and wf0 (−0.10 m) both improved it, and both lost 0.0002–0.0003 on the LB (within clip noise, so read as no gain). The check cannot see lap-common-mode shifts.

## 6. Pipeline (seen circuits), as rebuilt for v5m

**Steps.**
1. **A1.** Fused A1 rows in handoff format.
2. **path_audio, RATE=1.** Audio-shaped path points plus start/end refit, run as `oof`, `holdout` and `build seen`.
   - Outputs: `oof_rows_v4e.csv`, `ho_rows_v4e.csv`, `sub_v4e_pathaudio_ends.csv`.
   - Effect: OOF 0.9269 → 0.9333, holdout 0.9252 → 0.9328.
3. **frame_align.** SEG = 2, 1 and 4 s windows, 60 tasks each.
4. **end_stack.** HGB residual stacker, 600 iters / lr 0.03 / 63 leaves; peak about 1.8 GB.
5. **assemble.** Adds the 638 exact-footage rows and the unseen rows from v4m (`V4J_CSV=sub_v4m_anchor.csv`) → `sub_v5l_raw`.
6. **seam_fix** → `sub_v5l`.
7. **anchor_seen.** Test anchors with `REL=0.02 SB=3 PATH_ANCHOR=0` and the speed file closest to v4m (audio_adapt_test_speed) → `rows_v5l.csv` (519 rows).
8. **merge_anchor_rows**, then **seam_fix** again → `sub_v5m.csv`.

**v5m checks.**
- Unseen rows are identical to v4m.
- 6,470 seen rows changed.
- 2 seam fixes.
- The validator passes.
- Gates: OOF 0.9390 (v4l 0.9386), holdout 0.9387 (v4l 0.9360).

**v5 (v4j recipe).** OOF 0.9389, holdout 0.9383. Not submitted; superseded.

## 7. Ownership (PLAN §0)

- **Me (Track A).** The seen visual localiser: A1 descriptors, kNN/HMM, test↔test chains, any new localiser or fine-tuned descriptors, and local-feature matching. I deliver the A1 handoff, rebuild Track B's seen pipeline on a new A1, and report the gates.
- **Teammate (Track B).** Seen refinement layers (path_audio, alignment, stacker, exact rows, anchors, seam) and unseen circuits plus audio (speed model, test-audio adaptation, open-set, drive matching, yaw lags, unseen stacker, LB attribution).
- **Overlap.** DISK/SIFT/LightGlue end placement stays with the teammate's `f1slam-b7` session until it reports.
- **Shared.** Submit decisions, the report, the ZIP and the declarations. Claim new work in trackB_log "Running now" first.

**Teammate's current work** (trackB_log "Running now"; check it for updates, this list is from 1 Dec):
- LB-shortfall attribution (§24).
- Audio-fix candidates for test-only laps (`f1b_fx_*`, `work/lb_fix/`: adabn shape, §14 affine inverse, half path_audio weights). These are built on v4m and must be ported to v5m.
- SIFT end features in production. They were built on the OLD A1 rows (`oof_rows_v4r.csv`, `ho_rows_v4r1.csv`, `sub_v4r_pa.csv`).
- **The handoff is now committed** (`output/a1_mlpe/`, commits b574741 + 497a1d6) with a note asking them to rebase onto the v5m rows. **The user should tell the teammate to pull.**

## 8. What's next on my plate (proposed, not yet approved by the user)

Done on 2 Dec (all rejected, see §10): test-session adaptation of A1, lap-vote A1, local-feature re-ranking, telemetry path shape, direct span, end refit off.

1. **Visual path points.** Visual localisation of frames at the 6 path times (0.25..0.75 T) on test-only clips, replacing the audio-shaped points that realise only about 50 %.
   - frame_align `QPTS=1` exists, but v4i showed no fold gain. The LB may differ, as with v5m.
2. Any other A1 upgrade the stacker cannot reconstruct. Re-ranking and lap-voting are done (small, real gains of +0.0002–0.0004 that do not clear the bar). Untried: a fine-tuned descriptor, a learned matcher (SuperPoint/LightGlue, needs GPU + install), a wider kNN list with lap-vote.
3. **Optional add-ons for a combined candidate**, each below the gate alone: `SPAN_MODE=2` (+0.0003 OOF, +0.0004 holdout, test-side neutral) and the telemetry path shape at w = 1 (+0.0011 s_path at predicted fractions, positive on every track).
4. **Not started, teammate's area (agree with them first):** the Codex unseen stress-simulation stacker (2–4 A100-h; pass ≥ +0.005 on unseen under stress) and the validation proxy under shift (overlaps their §24 attribution).
5. **Report and code ZIP** (due 16 Dec), with time reserved before then:
   - Method write-up, results tables from holdout_log, and LB history.
   - Declarations for MegaLoc, PE-core and DINOv2, and AI use.
6. **Before 9 Dec.** Agree the final two selections with the teammate. v5m is currently checked.

## 9. Open loose ends

- Local untracked files: `releases/`, `work/`, `sub_a1_overlap.csv`, `sub_v2_a1_overlap_geo.csv`. Keep them uncommitted, since the data rule applies.
- `.gitignore` ignores `*.parquet`. Use `git add -f` for handoff parquet files.
- There may be stale 4-part asplit jobs or locks on burst; check `squeue -u ss20288`. Burst-side cleanup of `rebuild/*/align` parts is optional.
- `work/rerank/pilot/feats/` on burst (~8 GB) can be deleted.
- The Codex session can be resumed for follow-ups: `codex exec resume 01a234e9-b3da-7b40-bff7-487e84862725 -m gpt-6.2-astra -c model_reasoning_effort="medium" -c sandbox_mode="read-only" --json -o <file> - < prompt` (binary `/Applications/ChatGPT.app/Contents/Resources/codex-cli/bin/codex`).

## 10. Results of 2 Dec (Track A)

Nothing beat v5m. All changes are opt-in flags; defaults reproduce v5m.

| Work | Where | Result | Verdict |
|---|---|---|---|
| A1 session adaptation on test-only laps | trackB_log §25 | LB 0.91985 (−0.0003) | rejected |
| Weak-spot scan of v5m, revised after an independent audit | `docs/pipeline_scan.md` | 5,951 non-exact, non-anchored seen test rows carry 0.7355 of LB weight; their aff1 is much lower (median 0.792 vs 0.912 OOF). The LB gap cannot be apportioned from our numbers | diagnostic |
| Codex review (gpt-6.2-astra, medium) + follow-up after the audit | `docs/codex_review.md` | ranked ideas below; flagged held-out telemetry in A1's speed profile and "top K laps" meaning top K clips | input |
| Day-1 checks | `analysis/day1_checks.py`, pipeline_scan §7 | speed-profile leak negligible; 20 ms path-timing mismatch; 18 % of laps have ≥ 2 overlapping database clips | small |
| Path-timing fix (`PATH_TARGET_DT=0`) | holdout_log | OOF 0.9389 → 0.9390, holdout 0.9386 → 0.9386 | neutral, not submitted |
| Path shape from other laps' telemetry | trackB_log §26 | +0.0038 s_path at true fractions, +0.0011 at predicted (≈ +0.0005 LB) | below bar; optional add-on |
| Lap-vote A1 (`LAPDEDUP`) | trackB_log §27 | +0.0002 to +0.0004 OOF (CIs > 0) | no-go |
| Direct span target (`SPAN_MODE`) | trackB_log §27 | mode 1: +0.0004 OOF, +0.0006 holdout, test-side pairs slightly worse; mode 2: +0.0003 / +0.0004, neutral | below gate; mode 2 optional add-on |
| path_audio end refit off (`WF=0`) | trackB_log §27 | OOF ±0, holdout −0.0003, test-side pairs −0.10 m; LB 0.91991 (−0.0002) | rejected |
| Local-feature re-ranking (SIFT + F-matrix, `RRG`) | trackB_log §28 | 600 OOF clips: +0.0004, CI includes 0; frame-level top pick within 10 m 79.4 % → 79.8 % | no-go |

What this says: the global descriptor already finds the right stretch of track (the best of the top 8 candidates is within 10 m 98 % of the time), and none of today's cheap signals adds metre-level position. Seen-side gains left are in the 0.0002–0.0005 range each.
