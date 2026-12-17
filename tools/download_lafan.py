"""Download the 40 G1-retargeted LAFAN1 CSV clips (about 90 MB) into data/lafan1/g1/.

Source: Hugging Face dataset lvhaidong/LAFAN1_Retargeting_Dataset, folder g1/.
LAFAN1 is CC BY-NC-ND 4.0 (non-commercial research use only).
"""

from huggingface_hub import snapshot_download

from macmimic_sim.upstream import LAFAN_CSV_DIR

snapshot_download(
    repo_id="lvhaidong/LAFAN1_Retargeting_Dataset",
    repo_type="dataset",
    allow_patterns=["g1/*.csv"],
    local_dir=str(LAFAN_CSV_DIR.parent),
    token=False,  # public dataset: never send a locally configured (possibly expired) token
)
clips = sorted(LAFAN_CSV_DIR.glob("*.csv"))
print(f"{len(clips)} CSV clips in {LAFAN_CSV_DIR}")
if len(clips) != 40:
    raise SystemExit(f"expected 40 LAFAN1 G1 clips, found {len(clips)}")
