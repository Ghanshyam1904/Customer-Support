"""Simple local model registry: copy model artifact into models/registry with a versioned name and metadata JSON."""
from pathlib import Path
import json
import shutil
import datetime

MODELS_DIR = Path(__file__).resolve().parents[0] / "models"
MODEL_PATH = MODELS_DIR / 'tfidf_model.joblib'
REG_DIR = MODELS_DIR / 'registry'

REG_DIR.mkdir(parents=True, exist_ok=True)

if not MODEL_PATH.exists():
    print("Model not found. Run train.py first.")
    raise SystemExit(1)

ver = datetime.datetime.utcnow().strftime('%Y%m%d%H%M%S')
new_name = f"tfidf_{ver}.joblib"
shutil.copy(MODEL_PATH, REG_DIR / new_name)
meta = {
    'name': 'tfidf',
    'version': ver,
    'artifact': new_name,
    'created_at': ver,
}
with open(REG_DIR / (new_name + '.json'), 'w', encoding='utf-8') as f:
    json.dump(meta, f, indent=2)

print('Registered model:', new_name)
