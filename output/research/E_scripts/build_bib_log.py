"""Assemble E_references.bib (verified entries only) and E_search_log.json."""
import json, re
from pathlib import Path
B = Path(__file__).parent / "bib"; R = Path(__file__).parent.parent
arx = """2010.01650 2009.05132 2004.01804 2110.03786 2003.11211 1906.04087 2202.10261 2106.09672 2306.09489
2305.15679 2304.11964 2108.01817 2211.13090 1902.00423 2207.07048 2611.18598 2004.03045 1810.11953 1905.11744
1908.02983 1911.04252 2006.10726 1904.04717 1611.05113 1711.02512 1701.08398 2110.06207 1511.06233 1610.02136
1605.04253 0912.0902 1706.04599 2307.05845 2508.17172 2603.07126 1904.07846 2407.03172 1212.0402 2304.02009
2103.01994 2107.07707 2011.08518 2006.14480 2310.01387""".split()
out = ["% Stream E references. Every entry verified on 2026-11-30 by opening its arXiv abs/bibtex page,",
       "% its Crossref DOI record, or (gray literature) the page itself. arXiv entries from https://arxiv.org/bibtex/<id>.\n"]
for a in arx:
    s = (B / f"{a}.bib").read_text().strip()
    assert s.startswith("@"), a
    out.append(s + "\n")
for f in sorted(B.glob("doi_*.bib")):
    out.append(f.read_text().strip() + "\n")
gray = [
 ("commaai_speedchallenge", "comma.ai speed challenge (repository, deprecated)", "comma.ai", "2017", "https://github.com/commaai/speedchallenge"),
 ("mishkin2022imcrecap", "Image Matching Challenge 2022 Recap (blog post)", "Mishkin, Dmytro", "2022", "https://ducha-aiki.github.io/wide-baseline-stereo-blog/posts/2022-07-05-imc2022-recap.html"),
 ("drivendata_vsc2023", "Meta AI Video Similarity Challenge (competition page)", "DrivenData and Meta AI", "2023", "https://www.drivendata.org/competitions/group/meta-video-similarity/"),
 ("uto2021gsdc18th", "18th place solution in GSDC (slides)", "Uto, Kyohei", "2021", "https://speakerdeck.com/kuto5046/18th-place-solution-in-gsdc"),
 ("ucf101_page", "UCF101 - Action Recognition Data Set (dataset page; group/split note)", "{UCF CRCV}", "2012", "https://www.crcv.ucf.edu/data/UCF101.php"),
 ("singer2020glr_repo", "kaggle-landmark-recognition-2020-1st-place (code repository)", "Singer, Philipp and Henkel, Christof", "2020", "https://github.com/psinger/kaggle-landmark-recognition-2020-1st-place"),
 ("uzh_rpg_traj_eval", "rpg_trajectory_evaluation (toolbox; sim3/se3/posyaw alignment)", "{UZH Robotics and Perception Group}", "2018", "https://github.com/uzh-rpg/rpg_trajectory_evaluation"),
]
for k, t, a, y, u in gray:
    out.append(f"@misc{{{k},\n  title={{{t}}},\n  author={{{a}}},\n  year={{{y}}},\n  howpublished={{\\url{{{u}}}}},\n  note={{Gray literature; page opened 2026-11-30}}\n}}\n")
(R / "E_references.bib").write_text("\n".join(out))
print("bib entries:", sum(1 for x in out if x.startswith("@")))

log = {"stream": "E", "date": "2026-11-30",
       "arxiv_api_paper_search_py": {"tool": "paper_search.py --sources arxiv --date-start 2012-01 --max-results 15",
            "status": "FAILED: every request returned HTTP 429 (export.arxiv.org rate limit, shared with parallel streams); 2 queries attempted with 60 s backoff, loop stopped; not bypassed",
            "queries_attempted": [l.strip() for l in open(Path(__file__).parent / "search_raw/queries.txt")][:2]},
       "arxiv_web_search": {"tool": "E_scripts/arxiv_web_search.py (arxiv.org/search/advanced, abstract field, AND terms, top-50, 2012+ filter local, 4 s between calls)",
            "note": "result lists are date-ordered not relevance-ordered; counts = total hits reported by arXiv", "queries": []},
       "web_search": [], "verification": [], "excluded": []}
for line in open(Path(__file__).parent / "search_raw/web_log.tsv"):
    n, d, tot, kept, q = line.rstrip("\n").split("\t")
    log["arxiv_web_search"]["queries"].append(dict(n=int(n), datetime=d, query=q, total_hits=int(tot), kept_2012plus_top50=int(kept)))
ws = [
 ("Google Smartphone Decimeter Challenge 2022 1st place solution Kaggle", "10 results; led to Suzuki 2023 Sensors paper (verified via MDPI page + Crossref)"),
 ("Image Matching Challenge 2024 1st place solution Kaggle writeup", "10 results; IMC 2024 review arXiv 2407.03172 (verified); no 1st-place writeup found"),
 ("Google Landmark Recognition 2020 1st place solution arXiv", "10 results; arXiv 2010.01650, 2009.05132 (verified)"),
 ("comma.ai speed challenge github predict speed from dashcam video", "20 results; official repo verified"),
 ("Google Smartphone Decimeter Challenge 2021 winning solution snap to ground truth train routes same road kaggle", "10 results; 18th-place slides (verified); 2021 winner sources inconsistent -> not cited"),
 ("Image Matching Challenge 2022 1st place solution ensemble LoFTR SuperGlue DKM kaggle", "10 results; Mishkin IMC2022 recap (verified)"),
 ("Meta AI Video Similarity Challenge 2023 winning solution descriptor track matching track arXiv", "10 results; 2305.15679, 2304.11964, DrivenData page (verified); 2305.12361 descriptor-track claim not checked -> excluded"),
 ("Formula 1 onboard video dataset track localization deep learning", "10 results; VROOM 2508.17172, 2603.07126 verified; CS231N report, personal projects, FormulaTracker excluded (non-archival / unverified)"),
 ("VROOM Visual Reconstruction over Onboard Multiview Formula 1 Monaco arXiv", "10 results; arXiv 2508.17172"),
 ("\"Do we train on test data? Purging CIFAR of near-duplicates\" arXiv", "10 results; arXiv 1902.00423"),
 ("Roberts 2017 Ecography cross-validation strategies ...", "10 results; verified via Wright State portal + Dryad abstract + Crossref"),
 ("Newson Krumm 2009 Hidden Markov map matching through noise and sparseness", "10 results; verified via Microsoft Research page + Crossref"),
 ("Brubaker Geiger Urtasun Lost! Leveraging the crowd ...", "10 results; verified via author project page + Crossref (CVF page 403)"),
 ("Zhang Scaramuzza A Tutorial on Quantitative Trajectory Evaluation ...", "10 results; verified via uzh-rpg repo README + Crossref (EPFL/ZORA pages blocked)"),
 ("Umeyama 1991 Least-squares estimation of transformation parameters ...", "10 results; verified via Crossref record (IEEE/scilit pages blocked)"),
 ("Kaggle Google Smartphone Decimeter Challenge 2021 1st place solution writeup map matching", "10 results; conflicting winner attributions -> nothing cited for GSDC 2021 winner"),
]
for q, r in ws:
    log["web_search"].append(dict(date="2026-11-30", engine="WebSearch", query=q, outcome=r))
log["verification"] = {"arxiv": arx, "method_arxiv": "curl arxiv.org/bibtex/<id> + arxiv.org/abs/<id> (title, comments, abstract saved in E_scripts/bib/*.abs.txt)",
    "doi_crossref": ["10.1109/34.88573", "10.1111/ecog.02881", "10.3390/s23031205", "10.1145/1653771.1653818", "10.1109/IROS.2018.8593941", "10.1109/CVPR.2013.393"],
    "gray_pages_opened": [g[4] for g in gray]}
log["excluded"] = ["Kaggle discussion write-ups (JS-rendered, could not be opened) -> rank claims for GSDC 2021 / IMC 2022-2025 1st place not cited beyond verified sources",
    "arXiv 2305.12361 (VSC descriptor track; winner claim inconsistent with other sources, not opened)",
    "Stanford CS231N F1 Gaussian-splatting report, FormulaTracker repo, personal F1 yaw-rate project (non-archival, not opened)",
    "GPS World interviews (winner attribution inconsistent across sources)"]
(R / "E_search_log.json").write_text(json.dumps(log, indent=1, ensure_ascii=False))
print("log queries:", len(log["arxiv_web_search"]["queries"]), "web:", len(log["web_search"]))
