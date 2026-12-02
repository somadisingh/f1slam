# Session handoff (Track A, Somaditya), as of 2026-12-02

Read this first in a new chat. Then read `PLAN.md` §0, the end of `docs/holdout_log.md`, and `docs/trackB_log.md` §17, §24 and "Running now".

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
  - The last session was job 52087 on `b-10-5`, base `/node/b-10-5/43079`. It is 1 h, so it has probably expired; start a new one.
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
  - JS calls time out at about 45 s, so keep `run(..., ms)` waits short and re-read `tout` afterwards.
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
- `logs/`: Slurm logs.

**Mac, `/Users/somaditya/cv-kaggle/f1`** (the local `.venv` has pandas and friends; use `python -I`).

- `releases/`: user-moved files. These include `sub_v5m_fusedA1.csv` (the submitted v5m), `handoff_mlpe.tgz`, the speed npz files, `overlap_detect.csv`, `exact_footage_638.csv` and `sub_v4j_unseenstack.csv`.
- `output/a1_mlpe/`: **committed handoff** (10 files plus MD5SUMS): new-A1 inputs and the v5m chain rows. This is what the teammate should build on.
- `output/sub/`: committed submissions (teammate's v4* and cand_A/B).
- Key docs:
  - `PLAN.md` §0: status and ownership.
  - `docs/holdout_log.md`: every gate look.
  - `docs/trackB_log.md`: the teammate's full log, §1–§24 + "Running now" + "Next".
  - `README.md`.
- Key code:
  - `analysis/rebuild_inputs.py`: A1 handoff format.
  - `hpc/rebuild_v4e_v4j.sh`: steps v4e_oof / v4e_holdout / v4e_build / align_task / end_stack / assemble.
  - `hpc/stack_burst.sbatch`, `hpc/v5m_burst.sbatch`, `hpc/align_split_burst.sbatch`: burst-safe versions.
  - Pipeline pieces: `analysis/path_audio.py`, `src/frame_align.py`, `analysis/end_stack.py`, `analysis/seam_fix.py`, `src/anchor_seen.py`, `analysis/merge_anchor_rows.py`, `analysis/unseen_stack.py`, `src/gate.py`.
  - A1 pieces: `src/a1_embed.py`, `src/a1_knn.py`, `src/a1_hmm.py`, `src/a1_pca.py`.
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

**Lessons.**
- The est-LB has overstated every audio- and alignment-driven step: they realise about 25–58 % on LB. Test-only laps behave like unseen sessions, with lower aff1 and noisier audio shape.
- `audio_adapt_test_speed` is circular for seen clips.
- **Visual A1 gains transfer in full.** v5m gave +0.0036 LB against +0.0023 holdout and +0.0003 folds.
- So Track A visual upgrades are worth more than their stacked OOF suggests. Discount seen-step audio gates by about half.
- The remaining seen bottleneck is **within-clip path shape** (trackB_log §17). With perfect shape and our ends: +0.028 s_path ≈ +0.012 LB. With perfect ends and our shape: about +0.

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

**Teammate's current work** (trackB_log "Running now"):
- LB-shortfall attribution (§24).
- Audio-fix candidates for test-only laps (`f1b_fx_*`, `work/lb_fix/`: adabn shape, §14 affine inverse, half path_audio weights). These are built on v4m and must be ported to v5m.
- SIFT end features in production. They were built on the OLD A1 rows (`oof_rows_v4r.csv`, `ho_rows_v4r1.csv`, `sub_v4r_pa.csv`).
- **The handoff is now committed** (`output/a1_mlpe/`, commits b574741 + 497a1d6) with a note asking them to rebase onto the v5m rows. **The user should tell the teammate to pull.**

## 8. What's next on my plate (proposed, not yet approved by the user)

1. **Test-session adaptation of A1 (top idea).** Add confidently placed test frames, for example v5m rows with high aff1 or exact/anchored rows, to the kNN database, then re-decode the test-only laps.
   - Why: test-only laps act like unseen sessions, and visual gains transfer in full.
   - Gate by an LB A/B against v5m, because folds cannot measure test-session effects. Rebuild with `hpc/v5m_burst.sbatch` using a new TAG.
2. **Visual path points.** Visual localisation of frames at the 6 path times (0.25..0.75 T) on test-only clips, replacing the audio-shaped points that realise only about 50 %.
   - frame_align `QPTS=1` exists, but v4i showed no fold gain. The LB may differ, as with v5m.
3. Any other A1 upgrade the stacker cannot reconstruct, such as a fine-tuned descriptor, re-ranking, or local-feature verification, delivered through the handoff and rebuilt via v5m_burst.
4. **Report and code ZIP** (due 16 Dec), with time reserved before then:
   - Method write-up, results tables from holdout_log, and LB history.
   - Declarations for MegaLoc, PE-core and DINOv2, and AI use.
5. **Before 9 Dec.** Agree the final two selections with the teammate. v5m is currently checked.

## 9. Open loose ends

- Local untracked files: `releases/`, `work/`, `sub_a1_overlap.csv`, `sub_v2_a1_overlap_geo.csv`. Keep them uncommitted, since the data rule applies.
- `.gitignore` ignores `*.parquet`. Use `git add -f` for handoff parquet files.
- There may be stale 4-part asplit jobs or locks on burst; check `squeue -u ss20288`. Burst-side cleanup of `rebuild/*/align` parts is optional.
