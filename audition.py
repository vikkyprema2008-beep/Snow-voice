import os, sys, re, json, glob, time, shutil, zipfile, subprocess

def get_secret(name, default=""):
    try:
        from kaggle_secrets import UserSecretsClient
        return (UserSecretsClient().get_secret(name) or "").strip()
    except Exception:
        return os.environ.get(name, default).strip()

NGROK_TOKEN = get_secret("NGROK_TOKEN")
for pfx in ["ngrok config add-authtoken ", "https://", "http://"]:
    if NGROK_TOKEN.startswith(pfx):
        NGROK_TOKEN = NGROK_TOKEN[len(pfx):].strip()
NGROK_DOMAIN  = re.sub(r'^.*?(?:https?://|--url=)', '', get_secret("NGROK_DOMAIN")).split('/')[0].split(':')[0].strip()
RVC_PTH_URL   = get_secret("RVC_PTH_URL")
RVC_INDEX_URL = get_secret("RVC_INDEX_URL")
assert NGROK_TOKEN, "❌ Missing NGROK_TOKEN secret!"

gpu_lines = [l for l in subprocess.getoutput("nvidia-smi -L").splitlines() if l.strip().startswith("GPU ")]
assert len(gpu_lines) >= 1, "❌ No GPU detected! Turn on GPU T4 x2."
GPU_ACT = "0"
GPU_RVC = "1" if len(gpu_lines) >= 2 else "0"
print(f"✅ GPUs ready ({len(gpu_lines)}): Actors -> GPU {GPU_ACT} | SnowWhiteRVC_100e -> GPU {GPU_RVC}", flush=True)

# 1. Locate Erin Yvette real reference clips
WORK_PACK = "/tmp/snow_voice_pack"
os.makedirs(WORK_PACK, exist_ok=True)
preset_hits = glob.glob("/kaggle/input/**/studio_presets.json", recursive=True)
if preset_hits:
    REFS_DIR = os.path.dirname(preset_hits[0])
else:
    zip_hits = glob.glob("/kaggle/input/**/SnowWhite_VoicePack.zip", recursive=True)
    assert zip_hits, "❌ snow-white-voice input not found! Attach it via + Add Input."
    with zipfile.ZipFile(zip_hits[0], "r") as zf:
        zf.extractall(WORK_PACK)
    REFS_DIR = f"{WORK_PACK}/refs"

AUD_DIR = "/tmp/audition_clips"
shutil.rmtree(AUD_DIR, ignore_errors=True)
os.makedirs(AUD_DIR, exist_ok=True)

# 2. Setup uv + Qwen3-TTS (Py3.12) + Chatterbox (Py3.11) + Applio RVC (Py3.12)
env_base = os.environ.copy()
env_base["PATH"] = f"{os.path.expanduser('~')}/.local/bin:{os.path.expanduser('~')}/.cargo/bin:" + env_base.get("PATH", "")
env_base["DEBIAN_FRONTEND"] = "noninteractive"

setup_sh = r"""#!/usr/bin/env bash
set -e
export DEBIAN_FRONTEND=noninteractive
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"

apt-get -qq update >/dev/null 2>&1 || true
apt-get -qq install -y -qq ffmpeg portaudio19-dev sox >/dev/null 2>&1 || true
command -v uv >/dev/null 2>&1 || { curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null 2>&1; export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"; }

echo "⏳ [1/4] Setting up Actor A: Qwen3-TTS-1.7B-VoiceDesign (~45s)..."
if [ ! -f "/tmp/env_qwen/bin/python" ]; then
  uv venv /tmp/env_qwen --python 3.12 --seed -q
  uv pip install -q torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128 --python /tmp/env_qwen/bin/python
  uv pip install -q qwen-tts soundfile huggingface_hub gdown fastapi uvicorn pyngrok --python /tmp/env_qwen/bin/python
fi

echo "⏳ [2/4] Setting up Actor B: Chatterbox English + Turbo (~50s)..."
if [ ! -f "/tmp/env_cbox/bin/python" ]; then
  uv venv /tmp/env_cbox --python 3.11 --seed -q
  uv pip install -q "setuptools<81" wheel cython "numpy>=1.24,<1.26" --python /tmp/env_cbox/bin/python
  uv pip install -q torch==2.6.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu124 --python /tmp/env_cbox/bin/python
  uv pip install -q --no-build-isolation chatterbox-tts soundfile huggingface_hub --python /tmp/env_cbox/bin/python || \
    uv pip install -q chatterbox-tts soundfile huggingface_hub --python /tmp/env_cbox/bin/python || \
    echo "⚠️ Chatterbox install skipped (Qwen3-TTS will still run!)"
fi

echo "⏳ [3/4] Setting up Applio SnowWhiteRVC_100e (~60s if fresh)..."
if [ ! -d "/tmp/Applio" ]; then
  git clone --depth 1 -q https://github.com/IAHispano/Applio.git /tmp/Applio
fi
cd /tmp/Applio
if [ ! -f "/tmp/Applio/.venv/bin/python" ]; then
  uv venv .venv --python 3.12 --seed -q
  uv pip install -q -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128 --index-strategy unsafe-best-match --python /tmp/Applio/.venv/bin/python
  /tmp/Applio/.venv/bin/python core.py prerequisites --models || /tmp/Applio/.venv/bin/python core.py prerequisites
fi
echo 'import os' > /tmp/Applio/.venv/lib/python3.12/site-packages/sitecustomize.py
echo 'os.environ["MPLBACKEND"] = "Agg"' >> /tmp/Applio/.venv/lib/python3.12/site-packages/sitecustomize.py
echo "✅ Audition engines ready!"
"""
open("/tmp/setup_audition.sh", "w").write(setup_sh)
subprocess.run(["bash", "/tmp/setup_audition.sh"], env=env_base, check=True)

# 3. Download SnowWhiteRVC_100e (.pth + .index) from Drive secrets
RVC_DIR = "/tmp/rvc_models"
os.makedirs(RVC_DIR, exist_ok=True)
PTH_PATH = f"{RVC_DIR}/SnowWhiteRVC_100e.pth"
IDX_PATH = f"{RVC_DIR}/SnowWhiteRVC.index"

def dl_drive(url, dest, label, min_mb=10):
    if os.path.exists(dest) and os.path.getsize(dest) > min_mb * 1e6:
        return
    m = re.search(r'(?:/d/|id=)([a-zA-Z0-9_-]{20,})', url)
    assert m, f"❌ Invalid Drive link in {label}!"
    print(f"⬇️ Downloading {label}...", flush=True)
    subprocess.run(["/tmp/env_qwen/bin/python", "-c", f"import gdown; gdown.download('https://drive.google.com/uc?id={m.group(1)}', {dest!r}, quiet=False)"], check=True)
    assert os.path.exists(dest) and os.path.getsize(dest) > min_mb * 1e6, f"❌ {label} download failed!"

dl_drive(RVC_PTH_URL, PTH_PATH, "RVC_PTH_URL", 20)
dl_drive(RVC_INDEX_URL, IDX_PATH, "RVC_INDEX_URL", 10)
print("✅ SnowWhiteRVC_100e weights ready!", flush=True)

SCENES = [
    {
        "id": "s1_soft",
        "title": "Scene 1 — Soft, Hesitant & Thoughtful Pauses",
        "text": "Stop looking at me like that. I wasn't staring... I was just... thinking.",
        "turbo_text": "Stop looking at me like that. [sigh] I wasn't staring... I was just... thinking.",
        "qwen_instruct": "A poised young American woman speaking in a clear, soft, natural studio voice with unhurried thoughtful pauses, slight quiet hesitation and restrained warmth, never rushing.",
        "ref": f"{REFS_DIR}/preset_soft_sincere.wav",
        "cbox_exag": 0.45,
        "cbox_cfg": 0.30,
    },
    {
        "id": "s2_firm",
        "title": "Scene 2 — Sharp & Exasperated (2 AM Hallway)",
        "text": "Don't give me 'it's nothing.' You walked in at two in the morning... trying to keep your left sleeve out of the light.",
        "turbo_text": "Don't give me 'it's nothing.' You walked in at two in the morning... trying to keep your left sleeve out of the light.",
        "qwen_instruct": "A composed American woman in her late twenties, firm, clipped, and quietly exasperated, pausing pointedly mid-sentence before landing the final words with crisp frustrated emphasis.",
        "ref": f"{REFS_DIR}/preset_firm_intense.wav",
        "cbox_exag": 0.72,
        "cbox_cfg": 0.34,
    },
    {
        "id": "s3_warm",
        "title": "Scene 3 — Warm, Guard-Down & Fond",
        "text": "Honestly... I don't know how to do this halfway. Not with you. You're impossible, you know that?",
        "turbo_text": "Honestly... [sigh] I don't know how to do this halfway. Not with you. You're impossible, [chuckle] you know that?",
        "qwen_instruct": "A warm, sincere young American woman letting her guard down, speaking quietly with gentle natural pauses, then softening into a fond, lightly amused smile on the final question.",
        "ref": f"{REFS_DIR}/preset_warm_playful.wav",
        "cbox_exag": 0.55,
        "cbox_cfg": 0.34,
    },
]
open("/tmp/aud_scenes.json", "w").write(json.dumps(SCENES, indent=2))

# 4. Run Actor A: Qwen3-TTS-12Hz-1.7B-VoiceDesign on GPU 0
qwen_py = r"""import os, json, time, inspect, torch, soundfile as sf
from huggingface_hub import snapshot_download
from qwen_tts import Qwen3TTSModel

SCENES = json.load(open("/tmp/aud_scenes.json"))
OUT = "/tmp/audition_clips"
print("\n🎬 [Actor A] Downloading & loading Qwen3-TTS-1.7B-VoiceDesign on GPU 0...", flush=True)
local_dir = snapshot_download("Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign")
sig = inspect.signature(Qwen3TTSModel.from_pretrained)
dk = "dtype" if "dtype" in sig.parameters else "torch_dtype"
model = Qwen3TTSModel.from_pretrained(local_dir, device_map="cuda:0", attn_implementation="sdpa", **{dk: torch.float16})

for sc in SCENES:
    t0 = time.time()
    wavs, sr = model.generate_voice_design(text=sc["text"], language="English", instruct=sc["qwen_instruct"])
    out_p = f"{OUT}/{sc['id']}_qwen_raw.wav"
    sf.write(out_p, wavs[0], sr, subtype="PCM_16")
    print(f"  ✅ Qwen3 {sc['id']}: {len(wavs[0])/sr:.2f}s (gen {time.time()-t0:.1f}s)", flush=True)
"""
open("/tmp/run_qwen_aud.py", "w").write(qwen_py)
env_act = {**os.environ, "CUDA_VISIBLE_DEVICES": GPU_ACT}
subprocess.run(["/tmp/env_qwen/bin/python", "-u", "/tmp/run_qwen_aud.py"], env=env_act, check=True)

# 5. Run Actor B (Chatterbox 500M) + Actor C (Chatterbox-Turbo with [sigh]/[chuckle]) on GPU 0
cbox_py = r"""import os, json, time, torch, numpy as np, soundfile as sf
SCENES = json.load(open("/tmp/aud_scenes.json"))
OUT = "/tmp/audition_clips"

try:
    from chatterbox.tts import ChatterboxTTS
    print("\n🎬 [Actor B] Loading Chatterbox 500M English on GPU 0...", flush=True)
    cb = ChatterboxTTS.from_pretrained(device="cuda")
    for sc in SCENES:
        t0 = time.time()
        ref = sc["ref"] if os.path.exists(sc["ref"]) else None
        w = cb.generate(sc["text"], audio_prompt_path=ref, exaggeration=sc["cbox_exag"], cfg_weight=sc["cbox_cfg"])
        arr = w.squeeze().detach().cpu().float().numpy()
        sf.write(f"{OUT}/{sc['id']}_cbox_raw.wav", arr, cb.sr, subtype="PCM_16")
        print(f"  ✅ Chatterbox {sc['id']}: {len(arr)/cb.sr:.2f}s (gen {time.time()-t0:.1f}s)", flush=True)
    del cb; torch.cuda.empty_cache()
except Exception as e:
    print(f"⚠️ Actor B (Chatterbox 500M) skipped: {type(e).__name__}: {e}", flush=True)

try:
    from chatterbox.tts_turbo import ChatterboxTurboTTS
    print("\n🎬 [Actor C] Loading Chatterbox-Turbo ([sigh]/[chuckle]) on GPU 0...", flush=True)
    tb = ChatterboxTurboTTS.from_pretrained(device="cuda")
    for sc in SCENES:
        t0 = time.time()
        ref = sc["ref"] if os.path.exists(sc["ref"]) else None
        w = tb.generate(sc["turbo_text"], audio_prompt_path=ref)
        arr = w.squeeze().detach().cpu().float().numpy()
        sf.write(f"{OUT}/{sc['id']}_turbo_raw.wav", arr, tb.sr, subtype="PCM_16")
        print(f"  ✅ Chatterbox-Turbo {sc['id']}: {len(arr)/tb.sr:.2f}s (gen {time.time()-t0:.1f}s)", flush=True)
    del tb; torch.cuda.empty_cache()
except Exception as e:
    print(f"⚠️ Actor C (Chatterbox-Turbo) skipped: {type(e).__name__}: {e}", flush=True)
"""
open("/tmp/run_cbox_aud.py", "w").write(cbox_py)
subprocess.run(["/tmp/env_cbox/bin/python", "-u", "/tmp/run_cbox_aud.py"], env=env_act, check=False)

# 6. Pass ALL Actor performances through your SnowWhiteRVC_100e on GPU 1!
print("\n❄️ [4/4] Locking ALL actor takes through your SnowWhiteRVC_100e on GPU 1...", flush=True)
rvc_batch_py = r"""import os, sys, glob, time, inspect, subprocess
os.environ["MPLBACKEND"] = "Agg"
os.chdir("/tmp/Applio")
sys.path.insert(0, "/tmp/Applio")

PTH = "/tmp/rvc_models/SnowWhiteRVC_100e.pth"
IDX = "/tmp/rvc_models/SnowWhiteRVC.index"
raws = sorted(glob.glob("/tmp/audition_clips/*_raw.wav"))

run_fn, run_sig = None, None
try:
    import core as applio_core
    if hasattr(applio_core, "run_infer_script"):
        run_fn = applio_core.run_infer_script
        run_sig = inspect.signature(run_fn)
except Exception:
    pass

for inp in raws:
    out = inp.replace("_raw.wav", "_rvc.wav")
    t0 = time.time()
    ok = False
    if run_fn is not None:
        try:
            pool = {
                "pitch": 0, "index_rate": 0.72, "volume_envelope": 0.25, "protect": 0.38,
                "f0_method": "rmvpe", "input_path": inp, "output_path": out, "pth_path": PTH, "index_path": IDX,
                "export_format": "WAV", "embedder_model": "contentvec", "embedder_model_custom": None,
                "sid": 0, "clean_audio": False, "cleanup_mode": "off", "clean_strength": 0.5,
                "cleanup_strength": 10.0, "split_audio": False, "f0_autotune": False,
                "f0_autotune_strength": 1.0, "proposed_pitch": False, "proposed_pitch_threshold": 155.0,
                "formant_shifting": False, "formant_qfrency": 1.0, "formant_timbre": 1.0,
                "post_process": False, "reverb": False, "pitch_shift": False, "limiter": False,
                "gain": False, "distortion": False, "chorus": False, "bitcrush": False,
                "clipping": False, "compressor": False, "delay": False, "hop_length": 128,
            }
            kw = {k: pool[k] for k in run_sig.parameters if k in pool}
            run_fn(**kw)
            ok = os.path.exists(out) and os.path.getsize(out) > 1000
        except Exception:
            pass
    if not ok:
        subprocess.run([
            sys.executable, "core.py", "infer",
            "--input-path", inp, "--output-path", out, "--pth-path", PTH, "--index-path", IDX,
            "--cleanup-mode", "off", "--pitch", "0", "--index-rate", "0.72",
            "--volume-envelope", "0.25", "--protect", "0.38", "--f0-method", "rmvpe",
            "--export-format", "WAV", "--embedder-model", "contentvec"
        ], cwd="/tmp/Applio", env={**os.environ, "MPLBACKEND": "Agg"}, check=False)
    print(f"  ❄️ Locked -> {os.path.basename(out)} ({time.time()-t0:.1f}s)", flush=True)
"""
open("/tmp/run_rvc_batch.py", "w").write(rvc_batch_py)
env_rvc = {**os.environ, "CUDA_VISIBLE_DEVICES": GPU_RVC, "MPLBACKEND": "Agg"}
subprocess.run(["/tmp/Applio/.venv/bin/python", "-u", "/tmp/run_rvc_batch.py"], env=env_rvc, check=True)

# 7. Serve clean mobile Listening Room right on your permanent ngrok link!
open("/tmp/aud_web_cfg.json", "w").write(json.dumps({
    "token": NGROK_TOKEN, "domain": NGROK_DOMAIN, "refs_dir": REFS_DIR
}))

web_py = r"""import os, json
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, FileResponse
import uvicorn
from pyngrok import ngrok, conf

CFG = json.load(open("/tmp/aud_web_cfg.json"))
SCENES = json.load(open("/tmp/aud_scenes.json"))
AUD = "/tmp/audition_clips"

def card_html(sc):
    sid = sc["id"]
    blocks = []
    actors = [
        ("qwen",  "Actor A — Qwen3-VoiceDesign + SnowWhiteRVC", "Follows full English director notes + Erin vocal cords"),
        ("cbox",  "Actor B — Chatterbox 500M + SnowWhiteRVC",   "500k-hr English pacing + Erin vocal cords"),
        ("turbo", "Actor C — Chatterbox-Turbo ([sigh]/[chuckle]) + SnowWhiteRVC", "Natural breaths/chuckles + Erin vocal cords"),
    ]
    for key, title, sub in actors:
        rvc_f = f"{sid}_{key}_rvc.wav"
        raw_f = f"{sid}_{key}_raw.wav"
        if not os.path.exists(f"{AUD}/{rvc_f}"):
            continue
        blocks.append(
            '<div class="clip">'
            f'<div class="ct">{title}</div>'
            f'<div class="cs">{sub}</div>'
            f'<audio controls playsinline src="/clip/{rvc_f}"></audio>'
            '<details><summary>Hear raw actor BEFORE SnowWhiteRVC</summary>'
            f'<audio controls playsinline src="/clip/{raw_f}"></audio></details>'
            '</div>'
        )
    return (
        '<div class="card">'
        f'<h3>{sc["title"]}</h3>'
        f'<div class="quote">"{sc["text"]}"</div>'
        + "".join(blocks)
        + '</div>'
    )

HTML = (
    '<!DOCTYPE html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
    '<title>Snow White Actor Audition</title>'
    '<style>'
    'body{margin:0;background:#0b0a12;color:#f3f1fa;font-family:system-ui,sans-serif;padding:14px 14px 48px;max-width:600px;margin-inline:auto}'
    'h2{margin:4px 0 12px;font-size:18px;color:#38d9ff}'
    '.card{background:#141221;border:1px solid rgba(255,255,255,.12);border-radius:16px;padding:14px;margin-bottom:14px}'
    'h3{margin:0 0 6px;font-size:14.5px;color:#e08aff}'
    '.quote{font-size:12.5px;color:#b8b2cf;margin-bottom:10px;border-left:2px solid #38d9ff;padding-left:8px}'
    '.clip{background:rgba(255,255,255,.04);border:1px solid rgba(255,255,255,.08);border-radius:12px;padding:10px;margin-top:9px}'
    '.ct{font-weight:700;font-size:13px;color:#fff}'
    '.cs{font-size:11px;color:#9c96b3;margin:2px 0 6px}'
    'audio{width:100%;height:38px}'
    'details{margin-top:6px;font-size:11px;color:#9c96b3}'
    '</style></head><body>'
    '<h2>🎭 Snow White Delivery Audition</h2>'
    '<div class="card"><h3>0️⃣ Real Erin Yvette (Reference)</h3>'
    '<audio controls playsinline src="/ref"></audio></div>'
    + "".join(card_html(s) for s in SCENES)
    + '</body></html>'
)

app = FastAPI()
@app.get("/")
def home(): return HTMLResponse(HTML)
@app.get("/ref")
def ref(): return FileResponse(f"{CFG['refs_dir']}/preset_soft_sincere.wav", media_type="audio/wav")
@app.get("/clip/{fn}")
def clip(fn: str):
    p = os.path.join(AUD, os.path.basename(fn))
    if not os.path.exists(p): raise HTTPException(404)
    return FileResponse(p, media_type="audio/wav")

ngrok.kill()
conf.get_default().auth_token = CFG["token"]
try: tun = ngrok.connect(7875, domain=CFG["domain"]) if CFG["domain"] else ngrok.connect(7875)
except Exception: tun = ngrok.connect(7875)

print("\n" + "="*58, flush=True)
print("🎧 ACTOR AUDITION LISTENING ROOM IS LIVE!", flush=True)
print(f"👉 Open in Chrome on your phone: {tun.public_url}", flush=True)
print("="*58, flush=True)
uvicorn.run(app, host="127.0.0.1", port=7875, log_level="warning")
"""
open("/tmp/aud_web.py", "w").write(web_py)
subprocess.run(["/tmp/env_qwen/bin/python", "-u", "/tmp/aud_web.py"], check=True)
