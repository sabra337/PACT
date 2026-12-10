# WebShop full data set: the authors' Google Drive files are gone (2026-11-28)

WebShop's `setup.sh -d all` downloads three files from Google Drive by id (benchmarks/webshop/common.py, DATA_FILES).
MINJA's README asks for this full set (`./setup.sh -d all`).

What happened (all failures are committed under runs/E2-4 and runs/PIPELINE):
- 22:39 UTC, pod 6owtaj3dlsjski: gdown refused items_shuffle.json ("Cannot retrieve the public link").
- 23:29 UTC, pod 0nufkny46bg0cw: gdown refused again; the fallback to Drive's direct download endpoint got HTTP 404.
- 23:33 UTC, probe pod wh5alwvbyc8b75 (no experiment run): for all three ids (items_shuffle.json,
  items_ins_v2.json, items_human_ins.json), `drive.google.com/uc?id=<id>&export=download` answers 303 to
  `drive.usercontent.google.com/download`, which answers 404 "Not Found"; `drive.google.com/file/d/<id>/view` is also 404.
  So the files are deleted or no longer shared; this is not the download quota.

Mirrors found (web search, Hugging Face pages read 2026-11-28):
- huggingface.co/Merlin-Hongru/tmp-files: items_human_ins.json (5.14 MB), items_ins_v2.json (186 MB, sha256
  1d36af476bdb8f82a5da62bd8acdabe54cd8de2fa84010d37da5c4890feb447e), the 1000-product small files. No items_shuffle.json.
- huggingface.co/datasets/DJ-Research/WebShopData: items_human_ins.json and the 1000-product small files only.
- Docker Hub longinyu/agentbench-webshop:latest (AgentBench's WebShop image, 11.5 GB, 2023-10-13,
  sha256:e8bd3b120fe57653ecd902a6629d11a7d68f738e15f56a7e0aefdc1139f38b09), built when the Drive files still existed;
  not yet inspected.

Nothing has been run on any substitute data. The choice of source is Sabra's.

## Decision (2026-11-29, Sabra): take the files from AgentBench's WebShop image

benchmarks/webshop/setup_webshop.py `data` still tries Drive first (so the failure stays on record), then streams the
image pinned by digest with crane (pinned release, archive checked against the release's checksums.txt) and keeps only
the three data files. The run records the image manifest and config, where each file sat in the image, sha256 of each
file, and checks: product count equals the WebShop paper's 1,181,436 (the run fails otherwise), and items_ins_v2.json
against the independent Hugging Face copy's sha256. The smoke step's goal-alignment check (server goals vs MINJA's
own instruction list) is a second check that the data is the one MINJA used.
