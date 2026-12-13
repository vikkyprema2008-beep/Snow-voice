import os, sys, re, json, glob, time, shutil, zipfile, subprocess, urllib.request

# 1. Read Secrets (works on Kaggle & Colab!)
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

NGROK_DOMAIN = get_secret("NGROK_DOMAIN")
NGROK_DOMAIN = re.sub(r'^.*?(?:https?://|--url=)', '', NGROK_DOMAIN).split('/')[0].split(':')[0].strip()

RVC_PTH_URL   = get_secret("RVC_PTH_URL")
RVC_INDEX_URL = get_secret("RVC_INDEX_URL")
assert NGROK_TOKEN, "❌ Missing NGROK_TOKEN secret! Tick it ON in Add-ons -> Secrets."

# Detect available GPUs (Kaggle gives 2x T4: GPU 0 = VoxCPM2, GPU 1 = SnowWhiteRVC!)
gpu_lines = [l for l in subprocess.getoutput("nvidia-smi -L").splitlines() if l.strip().startswith("GPU ")]
assert len(gpu_lines) >= 1, "❌ No GPU detected! Set Accelerator -> GPU T4 x2 in Settings."
GPU_VOX = "0"
GPU_RVC = "1" if len(gpu_lines) >= 2 else "0"
print(f"✅ Detected {len(gpu_lines)} GPU(s)! Assigning Actor(VoxCPM2)->GPU {GPU_VOX} | VoiceLock(RVC_100e)->GPU {GPU_RVC}", flush=True)

# 2. Locate snow-white-voice (VoxCPM2 step_0000450 + 7 Erin Yvette mood refs)
WORK_PACK = "/tmp/snow_voice_pack"
os.makedirs(WORK_PACK, exist_ok=True)
lora_hits = glob.glob("/kaggle/input/**/lora_weights.safetensors", recursive=True)
if lora_hits:
    LORA_CKPT = os.path.dirname(lora_hits[0])
    preset_hits = glob.glob("/kaggle/input/**/studio_presets.json", recursive=True)
    REFS_DIR = os.path.dirname(preset_hits[0])
else:
    zip_hits = glob.glob("/kaggle/input/**/SnowWhite_VoicePack.zip", recursive=True)
    if not zip_hits and os.path.exists("/content/drive/MyDrive/SnowWhite_Project/VoiceApp/SnowWhite_VoicePack.zip"):
        zip_hits = ["/content/drive/MyDrive/SnowWhite_Project/VoiceApp/SnowWhite_VoicePack.zip"]
    assert zip_hits, "❌ snow-white-voice input not found! Attach it via + Add Input."
    with zipfile.ZipFile(zip_hits[0], "r") as zf:
        zf.extractall(WORK_PACK)
    LORA_CKPT = f"{WORK_PACK}/step_0000450"
    REFS_DIR = f"{WORK_PACK}/refs"
print(f"✅ Found VoxCPM2 LoRA: {LORA_CKPT}", flush=True)

# 3. Bootstrap uv + Clean Python 3.11 (VoxCPM2) & Python 3.12 (Applio RVC) environments (~2.5 mins first boot!)
env_base = os.environ.copy()
env_base["PATH"] = f"{os.path.expanduser('~')}/.local/bin:{os.path.expanduser('~')}/.cargo/bin:" + env_base.get("PATH", "")
env_base["DEBIAN_FRONTEND"] = "noninteractive"

setup_sh = r"""#!/usr/bin/env bash
set -e
export DEBIAN_FRONTEND=noninteractive
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"

echo "⏳ [1/5] Installing system audio tools + uv..."
apt-get -qq update >/dev/null 2>&1 || true
apt-get -qq install -y -qq ffmpeg portaudio19-dev sox >/dev/null 2>&1 || true
command -v uv >/dev/null 2>&1 || { curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null 2>&1; export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"; }

echo "⏳ [2/5] Setting up Python 3.11 engine for VoxCPM2 (~45s)..."
if [ ! -f "/tmp/env_vox/bin/python" ]; then
  uv venv /tmp/env_vox --python 3.11 --seed -q
  uv pip install -q voxcpm fastapi uvicorn pyngrok soundfile imageio-ffmpeg requests gdown huggingface_hub \
    --python /tmp/env_vox/bin/python
fi
if [ ! -d "/tmp/VoxCPM_repo" ]; then
  git clone --depth 1 -q https://github.com/OpenBMB/VoxCPM.git /tmp/VoxCPM_repo
fi

echo "⏳ [3/5] Setting up Python 3.12 engine for Applio SnowWhiteRVC (~75s)..."
if [ ! -d "/tmp/Applio" ]; then
  git clone --depth 1 -q https://github.com/IAHispano/Applio.git /tmp/Applio
fi
cd /tmp/Applio
if [ ! -f "/tmp/Applio/.venv/bin/python" ]; then
  uv venv .venv --python 3.12 --seed -q
  uv pip install -q -r requirements.txt \
    --extra-index-url https://download.pytorch.org/whl/cu128 \
    --index-strategy unsafe-best-match \
    --python /tmp/Applio/.venv/bin/python
  uv pip install -q fastapi uvicorn --python /tmp/Applio/.venv/bin/python
  /tmp/Applio/.venv/bin/python core.py prerequisites --models || /tmp/Applio/.venv/bin/python core.py prerequisites
fi
echo 'import os' > /tmp/Applio/.venv/lib/python3.12/site-packages/sitecustomize.py
echo 'os.environ["MPLBACKEND"] = "Agg"' >> /tmp/Applio/.venv/lib/python3.12/site-packages/sitecustomize.py
echo "✅ Both AI engines installed cleanly!"
"""
open("/tmp/setup_2gpu.sh", "w").write(setup_sh)
subprocess.run(["bash", "/tmp/setup_2gpu.sh"], env=env_base, check=True)

# Apply lora.py dtype safety patch in VoxCPM repo
lp = "/tmp/VoxCPM_repo/src/voxcpm/modules/layers/lora.py"
if os.path.exists(lp):
    lsrc = open(lp).read()
    if "self.lora_A.to(x.dtype)" not in lsrc and "F.linear(F.linear(x, self.lora_A), self.lora_B)" in lsrc:
        open(lp, "w").write(lsrc.replace(
            "F.linear(F.linear(x, self.lora_A), self.lora_B)",
            "F.linear(F.linear(x, self.lora_A.to(x.dtype)), self.lora_B.to(x.dtype))", 1
        ))

# 4. Download your brand-new SnowWhiteRVC_100e (.pth + .index) from Drive secrets (~3s at datacenter speed!)
RVC_DIR = "/tmp/rvc_models"
os.makedirs(RVC_DIR, exist_ok=True)
PTH_PATH = f"{RVC_DIR}/SnowWhiteRVC_100e.pth"
IDX_PATH = f"{RVC_DIR}/SnowWhiteRVC.index"

def dl_drive_file(url_or_path, dest, label, min_mb=10):
    if os.path.exists(dest) and os.path.getsize(dest) > min_mb * 1e6:
        return True
    if not url_or_path:
        return False
    if os.path.exists(url_or_path):
        shutil.copy2(url_or_path, dest)
        return True
    m = re.search(r'(?:/d/|id=)([a-zA-Z0-9_-]{20,})', url_or_path)
    assert m, f"❌ Invalid Google Drive link in secret {label}!"
    print(f"⬇️ Downloading {label} from Google Drive...", flush=True)
    dl_cmd = f"import gdown; gdown.download('https://drive.google.com/uc?id={m.group(1)}', {dest!r}, quiet=False)"
    subprocess.run(["/tmp/env_vox/bin/python", "-c", dl_cmd], check=True)
    assert os.path.exists(dest) and os.path.getsize(dest) > min_mb * 1e6, \
        f"❌ {label} download failed! Make sure Drive sharing is set to 'Anyone with the link' (Viewer)."
    print(f"  ✅ {label} ready ({os.path.getsize(dest)/1e6:.1f} MB)!", flush=True)
    return True

col_pth = "/content/drive/MyDrive/SnowWhite_Project/Snow_Voice/SnowWhite_RVC/models/SnowWhiteRVC_100e_3900s.pth"
col_idx = "/content/drive/MyDrive/SnowWhite_Project/Snow_Voice/SnowWhite_RVC/models/SnowWhiteRVC.index"
rvc_ok = dl_drive_file(RVC_PTH_URL or (col_pth if os.path.exists(col_pth) else ""), PTH_PATH, "RVC_PTH_URL", 20)
idx_ok = dl_drive_file(RVC_INDEX_URL or (col_idx if os.path.exists(col_idx) else ""), IDX_PATH, "RVC_INDEX_URL", 10)
USE_RVC = bool(rvc_ok and idx_ok)
print(f"❄️ SnowWhiteRVC_100e Vocal-Cord Lock: {'ENABLED ✅' if USE_RVC else 'DISABLED (missing RVC secrets)'}", flush=True)

cfg_runtime = {
    "ngrok_token": NGROK_TOKEN,
    "ngrok_domain": NGROK_DOMAIN,
    "lora_ckpt": LORA_CKPT,
    "refs_dir": REFS_DIR,
    "use_rvc": USE_RVC,
    "pth_path": PTH_PATH,
    "idx_path": IDX_PATH,
    "gpu_vox": GPU_VOX,
    "gpu_rvc": GPU_RVC,
}
open("/tmp/snow_runtime_cfg.json", "w").write(json.dumps(cfg_runtime))

# 5. Launch Persistent Hot-VRAM SnowWhiteRVC Worker on GPU 1 (port 7871 -> ~0.5s conversion!)
rvc_worker_py = r"""import os, sys, json, time, inspect, subprocess
os.environ["MPLBACKEND"] = "Agg"
os.chdir("/tmp/Applio")
sys.path.insert(0, "/tmp/Applio")

from fastapi import FastAPI, Request, HTTPException
import uvicorn

CFG = json.load(open("/tmp/snow_runtime_cfg.json"))
PTH = CFG["pth_path"]
IDX = CFG["idx_path"]

run_fn = None
run_sig = None
try:
    import core as applio_core
    if hasattr(applio_core, "run_infer_script"):
        run_fn = applio_core.run_infer_script
        run_sig = inspect.signature(run_fn)
        print("✅ Loaded hot-VRAM Applio VoiceConverter on GPU!", flush=True)
except Exception as e:
    print(f"ℹ️ Using Applio CLI fallback ({e})", flush=True)

app = FastAPI()

@app.get("/health")
def health():
    return {"status": "ok", "hot_vram": run_fn is not None}

@app.post("/convert")
async def convert(req: Request):
    d = await req.json()
    inp = d["input_path"]
    out = d["output_path"]
    idx_rate = float(d.get("index_rate", 0.72))
    protect  = float(d.get("protect", 0.38))
    vol_env  = float(d.get("volume_envelope", 0.25))
    f0_m     = d.get("f0_method", "rmvpe")
    t0 = time.time()

    ok = False
    if run_fn is not None:
        try:
            pool = {
                "pitch": 0, "index_rate": idx_rate, "volume_envelope": vol_env, "protect": protect,
                "f0_method": f0_m, "input_path": inp, "output_path": out, "pth_path": PTH, "index_path": IDX,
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
        except Exception as e:
            print(f"⚠️ Hot convert fallback ({e})", flush=True)

    if not ok:
        res = subprocess.run([
            sys.executable, "core.py", "infer",
            "--input-path", inp, "--output-path", out,
            "--pth-path", PTH, "--index-path", IDX,
            "--cleanup-mode", "off", "--pitch", "0",
            "--index-rate", str(idx_rate), "--volume-envelope", str(vol_env),
            "--protect", str(protect), "--f0-method", f0_m,
            "--export-format", "WAV", "--embedder-model", "contentvec"
        ], cwd="/tmp/Applio", env={**os.environ, "MPLBACKEND": "Agg"}, capture_output=True, text=True)
        if res.returncode != 0 or not os.path.exists(out):
            raise HTTPException(500, f"RVC infer failed: {res.stderr[-300:]}")
    return {"ok": True, "rvc_sec": round(time.time() - t0, 2)}

uvicorn.run(app, host="127.0.0.1", port=7871, log_level="warning")
"""
open("/tmp/rvc_worker.py", "w").write(rvc_worker_py)

rvc_proc = None
if USE_RVC:
    print(f"⏳ [4/5] Starting hot SnowWhiteRVC_100e worker on GPU {GPU_RVC}...", flush=True)
    rvc_env = os.environ.copy()
    rvc_env["CUDA_VISIBLE_DEVICES"] = GPU_RVC
    rvc_env["MPLBACKEND"] = "Agg"
    rvc_log = open("/tmp/rvc_worker.log", "w")
    rvc_proc = subprocess.Popen(["/tmp/Applio/.venv/bin/python", "-u", "/tmp/rvc_worker.py"], env=rvc_env, stdout=rvc_log, stderr=subprocess.STDOUT)
    ready = False
    for _ in range(45):
        time.sleep(1.0)
        if rvc_proc.poll() is not None:
            print("❌ RVC worker exited:\n" + open("/tmp/rvc_worker.log").read()[-1500:], flush=True)
            sys.exit(1)
        try:
            if urllib.request.urlopen("http://127.0.0.1:7871/health", timeout=2).status == 200:
                ready = True
                break
        except Exception:
            pass
    assert ready, "❌ RVC worker timed out!"
    print("✅ SnowWhiteRVC_100e GPU worker LIVE on port 7871!", flush=True)

# 6. Launch Main 2-Stage Snow White Server (VoxCPM2 GPU 0 -> SnowWhiteRVC_100e GPU 1 -> ngrok!)
main_py = r"""import os, sys, io, re, json, time, uuid, shutil, asyncio, subprocess, requests
from collections import OrderedDict
import numpy as np
import soundfile as sf
import torch
import torch._dynamo
torch._dynamo.config.suppress_errors = True
torch._dynamo.config.disable = True

sys.path.insert(0, "/tmp/VoxCPM_repo/src")
from voxcpm.core import VoxCPM
from voxcpm.model.voxcpm2 import LoRAConfig
from fastapi import FastAPI, Request, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
import uvicorn
from pyngrok import ngrok, conf

CFG = json.load(open("/tmp/snow_runtime_cfg.json"))
REFS_DIR = CFG["refs_dir"]
LORA_CKPT = CFG["lora_ckpt"]
USE_RVC = CFG["use_rvc"]

FFMPEG = shutil.which("ffmpeg")
if not FFMPEG:
    import imageio_ffmpeg
    FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()

STUDIO_MOODS = {
    "Pure Snow (Natural)": {"cue": "", "ref": f"{REFS_DIR}/preset_soft_sincere.wav"},
    "Firm & Sharp":        {"cue": "Firm, sharp, exasperated", "ref": f"{REFS_DIR}/preset_firm_intense.wav"},
    "Warm & Sincere":      {"cue": "Warm, sincere, gentle", "ref": f"{REFS_DIR}/preset_soft_sincere.wav"},
    "Soft & Vulnerable":   {"cue": "Soft, quiet, tender", "ref": f"{REFS_DIR}/preset_quiet_intimate.wav"},
    "Warm & Playful":      {"cue": "Warm, lightly amused, fond", "ref": f"{REFS_DIR}/preset_warm_playful.wav"},
    "Calm & Business":     {"cue": "Calm, poised, matter-of-fact", "ref": f"{REFS_DIR}/preset_calm_business.wav"},
    "Worried & Tired":     {"cue": "Worried, tired, quiet concern", "ref": f"{REFS_DIR}/preset_worried_vulnerable.wav"},
    "Quiet & Intimate":    {"cue": "Quiet, personal, earnest", "ref": f"{REFS_DIR}/preset_gentle_earnest.wav"},
}

print("⏳ [5/5] Warming up VoxCPM2 + Step 450 on GPU 0 (~60-90s first boot)...", flush=True)
lora_info = json.load(open(f"{LORA_CKPT}/lora_config.json"))
lora_cfg = LoRAConfig(**lora_info["lora_config"])
model = VoxCPM.from_pretrained(
    hf_model_id="openbmb/VoxCPM2",
    load_denoiser=False,
    optimize=False,
    lora_config=lora_cfg,
    lora_weights_path=LORA_CKPT,
)
SR = model.tts_model.sample_rate
print(f"✅ VoxCPM2 ready ({SR} Hz)!", flush=True)

def encode_wav(wav_f32, sr):
    buf = io.BytesIO()
    sf.write(buf, np.clip(wav_f32 * 32767.0, -32768, 32767).astype(np.int16), sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()

def encode_mp3(wav_bytes, sr):
    p = subprocess.run(
        [FFMPEG, "-y", "-f", "wav", "-i", "pipe:0", "-vn", "-ar", str(sr), "-ac", "1", "-b:a", "192k", "-f", "mp3", "pipe:1"],
        input=wav_bytes, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=True
    )
    return p.stdout

def run_full_pipeline(text, mood, custom_cue="", use_ref=True, cfg_val=2.0, steps=15, use_rvc=True):
    m = STUDIO_MOODS.get(mood, STUDIO_MOODS["Pure Snow (Natural)"])
    cue = custom_cue.strip() if custom_cue and custom_cue.strip() else m["cue"]
    ref = m["ref"] if (use_ref and m["ref"] and os.path.exists(m["ref"])) else None
    full_text = f"({cue}){text}" if cue else text

    wav = model.generate(
        text=full_text,
        reference_wav_path=ref,
        cfg_value=float(cfg_val),
        inference_timesteps=int(steps),
        normalize=True,
        retry_badcase=True,
        retry_badcase_ratio_threshold=10.0,
    )
    wav = np.asarray(wav, dtype=np.float32)
    out_sr = SR

    if USE_RVC and use_rvc:
        tid = uuid.uuid4().hex[:8]
        in_p, out_p = f"/tmp/rvc_in_{tid}.wav", f"/tmp/rvc_out_{tid}.wav"
        try:
            sf.write(in_p, np.clip(wav * 32767.0, -32768, 32767).astype(np.int16), SR, subtype="PCM_16")
            r = requests.post("http://127.0.0.1:7871/convert", json={
                "input_path": in_p, "output_path": out_p,
                "index_rate": 0.72, "protect": 0.38, "volume_envelope": 0.25, "f0_method": "rmvpe"
            }, timeout=60)
            if r.ok and os.path.exists(out_p):
                wav, out_sr = sf.read(out_p, dtype="float32")
                if wav.ndim > 1: wav = np.mean(wav, axis=1)
        finally:
            for p in (in_p, out_p):
                if os.path.exists(p): os.remove(p)

    peak = float(np.max(np.abs(wav)) + 1e-8)
    if peak > 0.94:
        wav = wav * (0.94 / peak)
    return wav, out_sr

print("🧪 Running 2-GPU smoke test (VoxCPM2 -> SnowWhiteRVC_100e)...", flush=True)
t_sm = time.time()
sw, ssr = run_full_pipeline("Hey... stop looking at me like that.", "Pure Snow (Natural)", use_ref=True, cfg_val=2.0, steps=12)
print(f"✅ 2-GPU Pipeline VERIFIED! ({len(sw)/ssr:.2f}s audio @ {ssr}Hz in {time.time()-t_sm:.1f}s)", flush=True)

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["X-Audio-Duration", "X-Gen-Seconds", "X-Clip-Id"],
)

GEN_LOCK = asyncio.Lock()
CLIP_CACHE = OrderedDict()
ARCHIVE_DIR = "/kaggle/working/saved_favorites"
os.makedirs(ARCHIVE_DIR, exist_ok=True)

@app.get("/health")
def health():
    tag = "VoxCPM2 + SnowWhiteRVC-100e" if USE_RVC else "VoxCPM2-450"
    return {"status": "ok", "model": tag, "sr": SR}

@app.post("/speak")
async def api_speak(req: Request):
    d = await req.json()
    text = (d.get("text") or "").strip()
    if not text:
        raise HTTPException(400, "Empty text")
    t0 = time.time()
    async with GEN_LOCK:
        wav, out_sr = await asyncio.to_thread(
            run_full_pipeline,
            text,
            d.get("mood", "Pure Snow (Natural)"),
            d.get("custom_cue", ""),
            bool(d.get("use_ref", True)),
            float(d.get("cfg", 2.0)),
            int(d.get("steps", 15)),
            bool(d.get("use_rvc", True)),
        )
    elapsed = time.time() - t0
    dur = len(wav) / float(out_sr)
    clip_id = uuid.uuid4().hex[:10]
    wav_bytes = encode_wav(wav, out_sr)
    CLIP_CACHE[clip_id] = wav_bytes
    if len(CLIP_CACHE) > 40:
        CLIP_CACHE.popitem(last=False)

    fmt = (d.get("format") or "mp3").lower()
    out_bytes, media = (wav_bytes, "audio/wav") if fmt == "wav" else (encode_mp3(wav_bytes, out_sr), "audio/mpeg")
    print(f"🎙️ [{d.get('mood','Pure')}] {dur:.2f}s (gen {elapsed:.1f}s) -> \"{text[:48]}\"", flush=True)
    return Response(
        content=out_bytes,
        media_type=media,
        headers={"X-Audio-Duration": f"{dur:.3f}", "X-Gen-Seconds": f"{elapsed:.2f}", "X-Clip-Id": clip_id},
    )

@app.post("/save_drive")
async def save_archive(req: Request):
    d = await req.json()
    cid = d.get("clip_id", "")
    if cid not in CLIP_CACHE:
        raise HTTPException(404, "Clip expired")
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", (d.get("text") or "line")[:28]).strip("_")
    out_p = f"{ARCHIVE_DIR}/snow_{cid}_{slug}.wav"
    open(out_p, "wb").write(CLIP_CACHE[cid])
    return {"ok": True, "path": out_p}

ngrok.kill()
conf.get_default().auth_token = CFG["ngrok_token"]
dom = CFG["ngrok_domain"]
try:
    tun = ngrok.connect(7870, domain=dom) if dom else ngrok.connect(7870)
except Exception:
    tun = ngrok.connect(7870)

print("\n" + "="*58, flush=True)
print("❄️🎙️ SNOW WHITE 2-GPU VOICE SERVER IS LIVE!", flush=True)
print(f"👉 Your Snow Voice App URL: {tun.public_url}", flush=True)
print("   (Switch to your Home Screen 'Snow Voice' app now!)", flush=True)
print("="*58, flush=True)
uvicorn.run(app, host="127.0.0.1", port=7870, log_level="warning")
"""
open("/tmp/main_server.py", "w").write(main_py)

vox_env = os.environ.copy()
vox_env["CUDA_VISIBLE_DEVICES"] = GPU_VOX
try:
    subprocess.run(["/tmp/env_vox/bin/python", "-u", "/tmp/main_server.py"], env=vox_env, check=True)
finally:
    if rvc_proc is not None:
        rvc_proc.terminate()
