from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="Novel-BioMedAI/Medical_Segmentation_Decathlon",
    repo_type="dataset",
    allow_patterns=["*Lung*"],   # sadece akciğer görevini indir
    local_dir="data/raw"
)