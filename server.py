import os, sys, io, re, json, glob, time, uuid, shutil, zipfile, subprocess
from collections import OrderedDict

# 1. Load ngrok secrets (works on both Kaggle & Colab)
NGROK_TOKEN, NGROK_DOMAIN = "", ""
try:
    from kaggle_secrets import UserSecretsClient
    _sec = UserSecretsClient()
    NGROK_TOKEN = _sec.get_secret("NGROK_TOKEN").strip()
    try: NGROK_DOMAIN = _sec.get_secret("NGROK_DOMAIN").strip()
    except Exception: pass
except Exception:
    NGROK_TOKEN = os.environ.get("NGROK_TOKEN", "").strip()
    NGROK_DOMAIN = os.environ.get("NGROK_DOMAIN", "").strip()

for pfx in ["ngrok config add-authtoken ", "https://", "http://"]:
    if NGROK_TOKEN.startswith(pfx):
        NGROK_TOKEN = NGROK_TOKEN[len(pfx):].strip()
NGROK_DOMAIN = re.sub(r'^.*?(?:https?://|--url=)', '', NGROK_DOMAIN).split('/')[0].split(':')[0].strip()

assert NGROK_TOKEN, "Missing NGROK_TOKEN secret!"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

# 2. Install deps + clone VoxCPM src cleanly
print(f"[1/4] Setting up Snow White voice engine (Python {sys.version.split()[0]})...", flush=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "voxcpm", "fastapi", "uvicorn", "pyngrok", "soundfile", "imageio-ffmpeg"], check=True)
if not os.path.exists("/tmp/VoxCPM_repo"):
    subprocess.run(["git", "clone", "--depth", "1", "-q", "https://github.com/OpenBMB/VoxCPM.git", "/tmp/VoxCPM_repo"], check=True)
sys.path.insert(0, "/tmp/VoxCPM_repo/src")

FFMPEG = shutil.which("ffmpeg")
if not FFMPEG:
    import imageio_ffmpeg
    FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()

# 3. Locate snow-white-voice files
print("[2/4] Finding your trained Snow White Step 450 voice pack...", flush=True)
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
    assert zip_hits, "snow-white-voice input not found! Attach it via + Add Input."
    with zipfile.ZipFile(zip_hits[0], "r") as zf:
        zf.extractall(WORK_PACK)
    LORA_CKPT = f"{WORK_PACK}/step_0000450"
    REFS_DIR = f"{WORK_PACK}/refs"

STUDIO_MOODS = {
    "Pure Snow (Natural)": {"cue": "", "ref": None},
    "Firm & Sharp":        {"cue": "Firm, sharp, exasperated", "ref": None},
    "Warm & Sincere":      {"cue": "Warm, sincere, gentle", "ref": f"{REFS_DIR}/preset_soft_sincere.wav"},
    "Soft & Vulnerable":   {"cue": "Soft, quiet, tender", "ref": None},
    "Warm & Playful":      {"cue": "Warm, lightly amused, fond", "ref": f"{REFS_DIR}/preset_warm_playful.wav"},
    "Calm & Business":     {"cue": "Calm, poised, matter-of-fact", "ref": f"{REFS_DIR}/preset_calm_business.wav"},
    "Worried & Tired":     {"cue": "Worried, tired, quiet concern", "ref": None},
    "Quiet & Intimate":    {"cue": "Quiet, personal, earnest", "ref": f"{REFS_DIR}/preset_gentle_earnest.wav"},
}

import torch, numpy as np, soundfile as sf
import torch._dynamo
torch._dynamo.config.suppress_errors = True
torch._dynamo.config.disable = True
assert torch.cuda.is_available(), "GPU is OFF! Set Accelerator -> GPU T4 x2 in Notebook Settings!"

from voxcpm.core import VoxCPM
from voxcpm.model.voxcpm2 import LoRAConfig

print("[3/4] Downloading base VoxCPM2 & warming Snow White on T4 GPU (~90s first run)...", flush=True)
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
print(f"Snow White Voice Brain Ready! ({SR} Hz)", flush=True)

from fastapi import FastAPI, Request, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
import uvicorn
from pyngrok import ngrok, conf

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["X-Audio-Duration", "X-Gen-Seconds", "X-Clip-Id"],
)

CLIP_CACHE = OrderedDict()
ARCHIVE_DIR = "/kaggle/working/saved_favorites"
os.makedirs(ARCHIVE_DIR, exist_ok=True)

def encode_wav(wav_f32, sr):
    buf = io.BytesIO()
    sf.write(buf, np.clip(wav_f32 * 32767.0, -32768, 32767).astype(np.int16), sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()

def encode_mp3(wav_f32, sr):
    p = subprocess.run(
        [FFMPEG, "-y", "-f", "wav", "-i", "pipe:0", "-vn", "-ar", str(sr), "-ac", "1", "-b:a", "192k", "-f", "mp3", "pipe:1"],
        input=encode_wav(wav_f32, sr), stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=True
    )
    return p.stdout

@app.get("/health")
def health():
    return {"status": "ok", "model": "VoxCPM2-SnowWhite-450", "sr": SR}

@app.post("/speak")
async def api_speak(req: Request):
    d = await req.json()
    text = (d.get("text") or "").strip()
    if not text:
        raise HTTPException(400, "Empty text")
    m = STUDIO_MOODS.get(d.get("mood", "Pure Snow (Natural)"), STUDIO_MOODS["Pure Snow (Natural)"])
    custom_cue = (d.get("custom_cue") or "").strip()
    cue = custom_cue if custom_cue else m["cue"]
    use_ref = bool(d.get("use_ref", True))
    ref = m["ref"] if (use_ref and m["ref"] and os.path.exists(m["ref"])) else None
    full_text = f"({cue}){text}" if cue else text

    t0 = time.time()
    wav = model.generate(
        text=full_text,
        reference_wav_path=ref,
        cfg_value=float(d.get("cfg", 1.9)),
        inference_timesteps=int(d.get("steps", 15)),
        normalize=True,
        retry_badcase=True,
        retry_badcase_ratio_threshold=10.0,
    )
    wav = np.asarray(wav, dtype=np.float32)
    peak = float(np.max(np.abs(wav)) + 1e-8)
    if peak > 0.96:
        wav = wav * (0.96 / peak)

    elapsed = time.time() - t0
    dur = len(wav) / float(SR)
    clip_id = uuid.uuid4().hex[:10]
    wav_bytes = encode_wav(wav, SR)
    CLIP_CACHE[clip_id] = wav_bytes
    if len(CLIP_CACHE) > 40:
        CLIP_CACHE.popitem(last=False)

    fmt = (d.get("format") or "mp3").lower()
    out_bytes, media = (wav_bytes, "audio/wav") if fmt == "wav" else (encode_mp3(wav, SR), "audio/mpeg")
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

print("[4/4] Opening permanent ngrok tunnel...", flush=True)
ngrok.kill()
conf.get_default().auth_token = NGROK_TOKEN
try:
    tun = ngrok.connect(7870, domain=NGROK_DOMAIN) if NGROK_DOMAIN else ngrok.connect(7870)
except Exception:
    tun = ngrok.connect(7870)

print("\n" + "="*56, flush=True)
print("SNOW WHITE VOICE SERVER IS LIVE!", flush=True)
print(f"URL: {tun.public_url}", flush=True)
print("="*56, flush=True)
uvicorn.run(app, host="127.0.0.1", port=7870, log_level="warning")
