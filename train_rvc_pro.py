import os, sys, re, json, glob, time, random, shutil, zipfile, subprocess
from collections import Counter, defaultdict

def get_secret(name, default=""):
    try:
        from kaggle_secrets import UserSecretsClient
        return (UserSecretsClient().get_secret(name) or "").strip()
    except Exception:
        return os.environ.get(name, default).strip()

RAW_ZIP_URL  = get_secret("RAW_ZIP_URL")
NGROK_TOKEN  = get_secret("NGROK_TOKEN")
for pfx in ["ngrok config add-authtoken ", "https://", "http://"]:
    if NGROK_TOKEN.startswith(pfx):
        NGROK_TOKEN = NGROK_TOKEN[len(pfx):].strip()
NGROK_DOMAIN = re.sub(r'^.*?(?:https?://|--url=)', '', get_secret("NGROK_DOMAIN")).split('/')[0].split(':')[0].strip()

gpu_lines = [l for l in subprocess.getoutput("nvidia-smi -L").splitlines() if l.strip().startswith("GPU ")]
assert len(gpu_lines) >= 1, "❌ No GPU detected! Turn on GPU T4 x2 in Settings."
GPU_ARG = "0-1" if len(gpu_lines) >= 2 else "0"
print(f"✅ Detected {len(gpu_lines)} GPU(s)! Training on --gpu {GPU_ARG}", flush=True)

# 1. Setup Applio Python 3.12 + audio tools (~2 mins)
env_base = os.environ.copy()
env_base["PATH"] = f"{os.path.expanduser('~')}/.local/bin:{os.path.expanduser('~')}/.cargo/bin:" + env_base.get("PATH", "")
env_base["DEBIAN_FRONTEND"] = "noninteractive"

setup_sh = r"""#!/usr/bin/env bash
set -e
export DEBIAN_FRONTEND=noninteractive
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"

echo "⏳ [1/6] Installing Applio 48kHz RVC + tools (~2 mins)..."
apt-get -qq update >/dev/null 2>&1 || true
apt-get -qq install -y -qq ffmpeg portaudio19-dev sox >/dev/null 2>&1 || true
command -v uv >/dev/null 2>&1 || { curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null 2>&1; export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"; }

[ -d "/tmp/Applio" ] || git clone --depth 1 -q https://github.com/IAHispano/Applio.git /tmp/Applio
cd /tmp/Applio
if [ ! -f "/tmp/Applio/.venv/bin/python" ]; then
  uv venv .venv --python 3.12 --seed -q
  uv pip install -q -r requirements.txt \
    --extra-index-url https://download.pytorch.org/whl/cu128 \
    --index-strategy unsafe-best-match \
    --python /tmp/Applio/.venv/bin/python
  uv pip install -q gdown fastapi uvicorn pyngrok soundfile --python /tmp/Applio/.venv/bin/python
  /tmp/Applio/.venv/bin/python core.py prerequisites --models --pretraineds-hifigan || /tmp/Applio/.venv/bin/python core.py prerequisites
else
  uv pip install -q gdown fastapi uvicorn pyngrok soundfile --python /tmp/Applio/.venv/bin/python
fi

echo 'import os' > /tmp/Applio/.venv/lib/python3.12/site-packages/sitecustomize.py
echo 'os.environ["MPLBACKEND"] = "Agg"' >> /tmp/Applio/.venv/lib/python3.12/site-packages/sitecustomize.py
echo "✅ Applio ready!"
"""
open("/tmp/setup_pro_rvc.sh", "w").write(setup_sh)
subprocess.run(["bash", "/tmp/setup_pro_rvc.sh"], env=env_base, check=True)

# Patch Applio's upstream extract_model.py bug so intermediate & final .pth ALWAYS export cleanly!
em_p = "/tmp/Applio/rvc/train/process/extract_model.py"
src = open(em_p).read()
bug_old = "        else:\n            dataset_length = None\n"
bug_new = '        else:\n            dataset_length = None\n            embedder_model = "contentvec"\n            speakers_id = 1\n'
if 'embedder_model = "contentvec"' not in src and bug_old in src:
    open(em_p, "w").write(src.replace(bug_old, bug_new, 1))
    print("✅ Patched extract_model.py!", flush=True)

# 2. Download English Expressive Speech Pretrain: TITAN-Medium 48k (fallback: KLM 4.9 48k -> stock)
PRE_DIR = "/tmp/pretrains"
os.makedirs(PRE_DIR, exist_ok=True)
G_PRE, D_PRE = f"{PRE_DIR}/G_PRO_48k.pth", f"{PRE_DIR}/D_PRO_48k.pth"

pre_sh = r"""#!/usr/bin/env bash
set -e
mkdir -p /tmp/pretrains
if [ ! -s "/tmp/pretrains/G_PRO_48k.pth" ] || [ ! -s "/tmp/pretrains/D_PRO_48k.pth" ]; then
  echo "⏳ [2/6] Downloading TITAN-Medium 48k (100% English Expressive Speech Pretrain)..."
  if curl -fL --retry 3 -o /tmp/pretrains/G_PRO_48k.pth "https://huggingface.co/blaise-tk/TITAN/resolve/main/models/medium/48k/pretrained/G-f048k-TITAN-Medium.pth" && \
     curl -fL --retry 3 -o /tmp/pretrains/D_PRO_48k.pth "https://huggingface.co/blaise-tk/TITAN/resolve/main/models/medium/48k/pretrained/D-f048k-TITAN-Medium.pth"; then
    echo "✅ Downloaded TITAN-Medium 48k!"
  else
    echo "⚠️ TITAN unavailable — falling back to KLM 4.9 48k..."
    curl -fL --retry 3 -o /tmp/pretrains/G_PRO_48k.pth "https://huggingface.co/SeoulStreamingStation/KLM49_HFG/resolve/main/G_KLM_HFG_48k.pth"
    curl -fL --retry 3 -o /tmp/pretrains/D_PRO_48k.pth "https://huggingface.co/SeoulStreamingStation/KLM49_HFG/resolve/main/D_KLM_HFG_48k.pth"
    echo "✅ Downloaded KLM 4.9 48k!"
  fi
fi
ls -lh /tmp/pretrains/
"""
open("/tmp/dl_pretrain.sh", "w").write(pre_sh)
subprocess.run(["bash", "/tmp/dl_pretrain.sh"], check=True)
USE_CUSTOM_PRE = os.path.exists(G_PRE) and os.path.getsize(G_PRE) > 50_000_000 and os.path.exists(D_PRE) and os.path.getsize(D_PRE) > 50_000_000

# 3. Download snow_raw_wavs_all5ep.zip from RAW_ZIP_URL (~5s!)
LOCAL_ZIP = "/tmp/snow_raw_wavs_all5ep.zip"
if not (os.path.exists(LOCAL_ZIP) and os.path.getsize(LOCAL_ZIP) > 100_000_000):
    assert RAW_ZIP_URL and "drive.google.com" in RAW_ZIP_URL, \
        "❌ Missing RAW_ZIP_URL secret! Add your snow_raw_wavs_all5ep.zip Google Drive link in Kaggle Add-ons -> Secrets and tick it ON."
    m = re.search(r'(?:/d/|id=)([a-zA-Z0-9_-]{20,})', RAW_ZIP_URL)
    assert m, "❌ Could not read Drive ID from RAW_ZIP_URL!"
    print("⏳ [3/6] Pulling 5-Episode Erin Yvette archive from Drive (~5s)...", flush=True)
    subprocess.run(["/tmp/Applio/.venv/bin/python", "-c", f"import gdown; gdown.download('https://drive.google.com/uc?id={m.group(1)}', {LOCAL_ZIP!r}, quiet=False)"], check=True)
assert os.path.exists(LOCAL_ZIP) and os.path.getsize(LOCAL_ZIP) > 100_000_000, "❌ RAW_ZIP_URL download failed! Check Drive sharing is 'Anyone with the link'."

# 4. Curate 24 minutes of SPOTLESS peak-normalized (-1 dBFS) 44.1kHz Erin Yvette dialogue across ALL 5 Episodes!
curate_py = r"""import os, re, json, random, shutil, zipfile
import numpy as np, soundfile as sf
from collections import Counter, defaultdict

DS_DIR = "/tmp/snow_rvc_pro_ds"
shutil.rmtree(DS_DIR, ignore_errors=True)
os.makedirs(DS_DIR, exist_ok=True)

bad_dirs = {
    "phone", "on phone", "intercom", "radio", "megaphone", "distant",
    "screaming", "scream", "crying", "sobbing", "whisper", "laugh", "grunt", "gasp"
}
def mood_b(dirs):
    s = " ".join(dirs).lower()
    if any(k in s for k in ["happy", "fluster", "smile", "warm", "sincere"]): return "warm_soft"
    if any(k in s for k in ["angry", "stern", "annoy", "glare", "furious"]): return "firm"
    if any(k in s for k in ["sad", "worr", "fear", "tired"]): return "worried"
    return "calm"

pools, seen_txt = defaultdict(list), set()
with zipfile.ZipFile("/tmp/snow_raw_wavs_all5ep.zip", "r") as zf:
    rows = [json.loads(l) for l in zf.open("metadata.jsonl").read().decode("utf8").splitlines()]
    for r in rows:
        if not (2.2 <= r["dur"] <= 9.5): continue
        if any(b in " ".join(r.get("directions", [])).lower() for b in bad_dirs): continue
        norm = re.sub(r'[^a-z0-9 ]', '', r["text"].lower()).strip()
        if len(norm) < 12 or norm in seen_txt: continue
        seen_txt.add(norm)
        pools[(r["episode"], mood_b(r.get("directions", [])))].append(r)

    rng = random.Random(42)
    for k in pools: rng.shuffle(pools[k])
    eps = sorted({r["episode"] for r in rows})
    moods = ["warm_soft", "calm", "worried", "firm"]
    ordered = []
    for i in range(max((len(v) for v in pools.values()), default=0)):
        for ep in eps:
            for m in moods:
                if i < len(pools[(ep, m)]): ordered.append((m, pools[(ep, m)][i]))

    ep_sec, ep_cnt, mood_cnt, saved = Counter(), Counter(), Counter(), 0
    TARGET_PER_EP_SEC = 290.0  # ~4.8 min/ep × 5 = ~24 min total!

    for m, r in ordered:
        ep = r["episode"]
        if ep_sec[ep] >= TARGET_PER_EP_SEC: continue
        open("/tmp/_p.wav", "wb").write(zf.read(r["wav"]))
        audio, sr = sf.read("/tmp/_p.wav", dtype="float32")
        if audio.ndim > 1: audio = np.mean(audio, axis=1)
        peak = float(np.max(np.abs(audio)))
        if peak >= 0.985 or peak < 0.05: continue
        win = max(1, int(sr * 0.02))
        env = np.sqrt(np.convolve(audio**2, np.ones(win)/win, mode="same") + 1e-12)
        act = np.where(env > 10**(-45 / 20))[0]
        if len(act) == 0 or float(np.sqrt(np.mean(audio[act]**2))) < 0.022: continue

        # Clean 120ms edge cushion + studio -1 dBFS peak normalization (0.89)
        pad = int(0.12 * sr)
        trimmed = audio[max(0, int(act[0]) - pad):min(len(audio), int(act[-1]) + pad)].copy()
        dur = len(trimmed) / float(sr)
        if dur < 2.0 or dur > 9.5: continue
        tp = float(np.max(np.abs(trimmed)) + 1e-8)
        trimmed = trimmed * (0.89 / tp)

        sf.write(f"{DS_DIR}/snow_{saved:04d}_{ep}_{m}.wav", np.clip(trimmed * 32767.0, -32768, 32767).astype(np.int16), sr, subtype="PCM_16")
        saved += 1; ep_sec[ep] += dur; ep_cnt[ep] += 1; mood_cnt[m] += 1

print(f"🎉 [4/6] CURATED PRO DATASET: {saved} spotless clips ({sum(ep_sec.values())/60:.1f} min, -1 dBFS, 44.1kHz)!", flush=True)
print("  Episodes:", dict(sorted(ep_cnt.items())), "| Moods:", dict(sorted(mood_cnt.items())), flush=True)
"""
open("/tmp/curate_pro.py", "w").write(curate_py)
subprocess.run(["/tmp/Applio/.venv/bin/python", "-u", "/tmp/curate_pro.py"], check=True)

# 5. Preprocess -> Extract (RMVPE + ContentVec) -> Index (Faiss) -> Train 200 Epochs on Dual T4!
OUT_DIR = "/kaggle/working/SnowWhiteRVC_PRO"
os.makedirs(OUT_DIR, exist_ok=True)

pre_flags = f'--custom-pretrained --g-pretrained-path "{G_PRE}" --d-pretrained-path "{D_PRE}"' if USE_CUSTOM_PRE else ""
train_sh = f"""#!/usr/bin/env bash
set -e
export MPLBACKEND="Agg"
cd /tmp/Applio
PY="/tmp/Applio/.venv/bin/python"
MODEL="SnowWhiteRVC_PRO"
OUT_DIR="{OUT_DIR}"
mkdir -p "$OUT_DIR"
rm -rf "/tmp/Applio/logs/$MODEL"

echo ""
echo "⏳ [5/6] Preprocessing 48kHz + RMVPE Pitch + ContentVec + Faiss Index (~2 mins)..."
$PY -u core.py preprocess \
  --model-name "$MODEL" --dataset-path /tmp/snow_rvc_pro_ds \
  --sample-rate 48000 --cpu-cores 4 --cut-preprocess Automatic \
  --chunk-len 3.0 --overlap-len 0.3 --normalization-mode post

$PY -u core.py extract \
  --model-name "$MODEL" --f0-method rmvpe --cpu-cores 4 \
  --gpu 0 --sample-rate 48000 --embedder-model contentvec --include-mutes 2

$PY -u core.py index --model-name "$MODEL" --index-algorithm Faiss
cp -f /tmp/Applio/logs/$MODEL/*.index "$OUT_DIR/SnowWhiteRVC_PRO.index"

sync_out() {{
  for dir in "/tmp/Applio/logs/$MODEL" "/tmp/Applio/assets/weights"; do
    [ -d "$dir" ] || continue
    find "$dir" -maxdepth 2 -type f -name "*${{MODEL}}*.pth" ! -name "G_*.pth" ! -name "D_*.pth" 2>/dev/null | while read -r f; do
      cp -f "$f" "$OUT_DIR/$(basename "$f")" 2>/dev/null || true
    done
  done
}}
( while true; do sleep 45; sync_out; done ) &
SYNC_PID=$!
trap "kill $SYNC_PID 2>/dev/null || true; sync_out" EXIT

echo ""
echo "🔥 [6/6] TRAINING PRO SNOW WHITE RVC (TITAN 48k, 24 min, 200 epochs, --gpu {GPU_ARG})..."
echo "   Takes ~75-90 mins on Dual T4 (saving checkpoints to $OUT_DIR every 50 epochs)!"
if ! $PY -u core.py train \
  --model-name "$MODEL" --vocoder "HiFi-GAN" \
  --save-every-epoch 50 --save-only-latest --save-every-weights \
  --total-epoch 200 --sample-rate 48000 --batch-size 8 \
  --gpu "{GPU_ARG}" --pretrained {pre_flags} \
  --cache-data-in-gpu --index-algorithm Faiss; then
  echo "⚠️ Dual-GPU DDP exited early — falling back cleanly to single GPU 0..."
  $PY -u core.py train \
    --model-name "$MODEL" --vocoder "HiFi-GAN" \
    --save-every-epoch 50 --save-only-latest --save-every-weights \
    --total-epoch 200 --sample-rate 48000 --batch-size 12 \
    --gpu "0" --pretrained {pre_flags} \
    --cache-data-in-gpu --index-algorithm Faiss
fi

kill $SYNC_PID 2>/dev/null || true
sync_out
cp -f /tmp/Applio/logs/$MODEL/*.index "$OUT_DIR/SnowWhiteRVC_PRO.index" 2>/dev/null || true
echo ""
echo "=== SAVED PRO MODELS IN /kaggle/working/SnowWhiteRVC_PRO ==="
ls -lh "$OUT_DIR/"
"""
open("/tmp/run_pro_train.sh", "w").write(train_sh)
t0 = time.time()
subprocess.run(["bash", "/tmp/run_pro_train.sh"], check=True)
print(f"\n🎉 PRO RVC TRAINING FINISHED IN {(time.time()-t0)/60.0:.1f} MINUTES!", flush=True)

# 6. Safety export of final G_2333333.pth -> SnowWhiteRVC_PRO_200e_FINAL.pth
export_py = r"""import os, sys, json, shutil, torch
os.environ["MPLBACKEND"] = "Agg"
os.chdir("/tmp/Applio")
sys.path.insert(0, "/tmp/Applio")
from rvc.train.process.extract_model import extract_model

class AttrDict(dict):
    def __getattr__(self, k):
        try: return self[k]
        except KeyError: raise AttributeError(k)
def to_attr(o):
    if isinstance(o, dict): return AttrDict({k: to_attr(v) for k, v in o.items()})
    if isinstance(o, list): return [to_attr(x) for x in o]
    return o

g_path = "/tmp/Applio/logs/SnowWhiteRVC_PRO/G_2333333.pth"
if os.path.exists(g_path):
    ck = torch.load(g_path, map_location="cpu", weights_only=False)
    lp = "/tmp/Applio/logs/SnowWhiteRVC_PRO/SnowWhiteRVC_PRO_200e_FINAL.pth"
    dp = "/kaggle/working/SnowWhiteRVC_PRO/SnowWhiteRVC_PRO_200e_FINAL.pth"
    extract_model(
        ckpt=ck.get("model", ck), sr=48000, name="SnowWhiteRVC_PRO", model_path=lp,
        epoch=200, step=int(ck.get("iteration", 8000)),
        hps=to_attr(json.load(open("logs/SnowWhiteRVC_PRO/config.json"))),
        vocoder="HiFi-GAN", pitch_guidance=True, version="v2"
    )
    if os.path.exists(lp):
        shutil.copy2(lp, dp)
        print(f"✅ Final PRO voice verified: {dp} ({os.path.getsize(dp)/1e6:.1f} MB)", flush=True)
"""
open("/tmp/export_pro_final.py", "w").write(export_py)
subprocess.run(["/tmp/Applio/.venv/bin/python", "-u", "/tmp/export_pro_final.py"], check=True)

# 7. Open Mobile Download & Test Page right on your permanent ngrok link!
open("/tmp/pro_dl_cfg.json", "w").write(json.dumps({"token": NGROK_TOKEN, "domain": NGROK_DOMAIN, "out_dir": OUT_DIR}))
web_py = r"""import os, glob, json
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, FileResponse
import uvicorn
from pyngrok import ngrok, conf

CFG = json.load(open("/tmp/pro_dl_cfg.json"))
OUT = CFG["out_dir"]
files = sorted(os.listdir(OUT))

rows = []
for fn in files:
    sz = os.path.getsize(os.path.join(OUT, fn)) / 1e6
    rows.append(
        '<div class="item">'
        f'<div><b>{fn}</b><div class="sub">{sz:.1f} MB</div></div>'
        f'<a class="btn" href="/dl/{fn}" download="{fn}">⬇️ Download</a>'
        '</div>'
    )

HTML = (
    '<!DOCTYPE html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
    '<title>SnowWhiteRVC PRO Download</title>'
    '<style>'
    'body{margin:0;background:#0b0a12;color:#f3f1fa;font-family:system-ui,sans-serif;padding:18px;max-width:580px;margin-inline:auto}'
    'h2{color:#38d9ff;margin:0 0 8px}p{color:#9c96b3;font-size:13px;line-height:1.45}'
    '.item{display:flex;justify-content:space-between;align-items:center;gap:10px;background:#141221;border:1px solid rgba(255,255,255,.12);border-radius:14px;padding:12px 14px;margin-top:10px}'
    '.sub{font-size:11.5px;color:#9c96b3;margin-top:2px}'
    '.btn{text-decoration:none;background:linear-gradient(135deg,#8b3dff,#d938c7);color:#fff;padding:8px 14px;border-radius:999px;font-weight:700;font-size:12.5px;white-space:nowrap}'
    '</style></head><body>'
    '<h2>❄️ SnowWhiteRVC PRO Ready!</h2>'
    '<p>Download your best <b>.pth</b> (55 MB) and <b>SnowWhiteRVC_PRO.index</b> (~220 MB), upload both to Google Drive, and paste their links into Kaggle Secrets <code>RVC_PTH_URL</code> &amp; <code>RVC_INDEX_URL</code>!</p>'
    + "".join(rows)
    + '</body></html>'
)

app = FastAPI()
@app.get("/")
def home(): return HTMLResponse(HTML)
@app.get("/dl/{fn}")
def dl(fn: str):
    p = os.path.join(OUT, os.path.basename(fn))
    if not os.path.exists(p): raise HTTPException(404)
    return FileResponse(p, filename=os.path.basename(fn), media_type="application/octet-stream")

ngrok.kill()
conf.get_default().auth_token = CFG["token"]
try: tun = ngrok.connect(7876, domain=CFG["domain"]) if CFG["domain"] else ngrok.connect(7876)
except Exception: tun = ngrok.connect(7876)

print("\n" + "="*58, flush=True)
print("🎉❄️ SnowWhiteRVC PRO TRAINING COMPLETE!", flush=True)
print(f"👉 Open in Chrome to download your PRO .pth & .index: {tun.public_url}", flush=True)
print("   (Tap Stop in Kaggle Active Events once downloaded!)", flush=True)
print("="*58, flush=True)
uvicorn.run(app, host="127.0.0.1", port=7876, log_level="warning")
"""
open("/tmp/pro_dl_web.py", "w").write(web_py)
subprocess.run(["/tmp/Applio/.venv/bin/python", "-u", "/tmp/pro_dl_web.py"], check=True)
