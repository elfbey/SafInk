"""SafInk SDNQ worker: stdin'den JSON satırları okur, stdout'a JSON satırları yazar.

Komutlar:
  {"cmd":"load","dir":..., "pipeline":"Flux2KleinPipeline"|"FluxKontextPipeline", "low_vram":bool, "prompt":"..."}
  {"cmd":"edit","image":..., "out":..., "prompt":..., "steps":4, "guidance":1.0, "seed":1}
  {"cmd":"quit"}
Yanıtlara isteğe bağlı ölçüm alanları eklenir (Rust yok sayar): "peak_mb" (torch en yüksek ayrılan VRAM), "dtype", "secs".

Klein yolu MangaTranslator'ın `_load_flux_klein` akışıdır:
  * Ampere öncesi CUDA'da (cc < 8) SDNQ Triton/compile çekirdekleri kapatılır, dtype float16 (VAE ve metin kodlayıcı float32);
    Ampere+ GPU'da bfloat16.
  * Sabit metin YÜKLEMEDE bir kez kodlanır, gömme CPU'da saklanır, metin kodlayıcı ve tokenizer bellekten atılır
    (gelen "prompt" farklıysa metin kodlayıcı yeniden yüklenip yeniden kodlanır).
  * SDNQ çalışma seçenekleri (INT8 matmul yalnızca Triton + Ampere+ GPU'da).
  * low_vram=false: DiT + VAE doğrudan GPU'da; true: DiT yaprak düzeyi grup boşaltma (CUDA akışlı), VAE GPU'da.
  * fp16 + float32 VAE: output_type="latent" ile üretilip VAE elle çözülür (diffusers latent'i VAE dtype'ına çevirmez).
Maske bu worker'da kullanılmaz; geri yazımı Rust tarafı yalnızca maskeli piksellere yapar.
Geliştirme anahtarları: SAFINK_FORCE_FP16=1 -> Ampere öncesi GPU'yu taklit eder (fp16 yolu testi); SAFINK_NO_QMM=1 -> INT8 matmul kapalı.
INT8 matmul çalışma anında hata verirse (_with_qmm_fallback) kapatılır ve işlem INT8'siz bir kez daha denenir.
"""
import gc
import json
import os
import sys
import time
import traceback


def reply(obj):
    sys.stderr.write("[stats] " + json.dumps(obj) + "\n")
    sys.stderr.flush()
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()


S = {}  # durum: pipe, device, dtype, fp16, dir, low_vram, embeds, prompt, klein, te_dtype, legacy


def _pre_ampere(torch):
    if os.environ.get("SAFINK_FORCE_FP16") == "1":
        return True
    return torch.cuda.is_available() and not torch.version.hip and torch.cuda.get_device_capability()[0] < 8


def _empty_cache(torch):
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _apply_sdnq_options(torch, models, dtype, pre_ampere):
    from sdnq.common import use_torch_compile as triton_ok
    from sdnq.loader import apply_sdnq_options_to_model

    has_gpu = S["device"] == "cuda" and torch.cuda.is_available()
    qmm = bool(triton_ok and has_gpu and not pre_ampere and not S.get("qmm_off") and os.environ.get("SAFINK_NO_QMM") != "1")
    for m in models:
        apply_sdnq_options_to_model(m, dtype=dtype, use_quantized_matmul=qmm)
        S.setdefault("qmm_models", []).append((m, dtype))
    S["qmm"] = qmm


def _disable_qmm(torch, why):
    """INT8 matmul (Triton) çalışma anında patladı: açık modellerde kapat, bir daha açma."""
    from sdnq.loader import apply_sdnq_options_to_model

    sys.stderr.write(f"[qmm] disabled: {why}\n")
    for m, dt in S.get("qmm_models", []):
        try:
            apply_sdnq_options_to_model(m, dtype=dt, use_quantized_matmul=False)
        except Exception:  # noqa: BLE001
            traceback.print_exc(file=sys.stderr)
    S.update(qmm=False, qmm_off=True)
    _empty_cache(torch)


def _with_qmm_fallback(torch, fn):
    """fn()'i çalıştırır; INT8 matmul açıkken (bellek dışı olmayan) hata olursa matmul'ı kapatıp bir kez daha dener."""
    why = None
    try:
        return fn()
    except Exception as e:  # noqa: BLE001
        if not S.get("qmm") or isinstance(e, torch.cuda.OutOfMemoryError):
            raise
        why = f"{type(e).__name__}: {e}"
    # except bloğunun dışında: istisna/traceback çerçeveleri (yarım yüklenmiş modeller) serbest kalsın
    _disable_qmm(torch, why)
    return fn()


def _group_offload(torch, *modules):
    from diffusers.hooks import apply_group_offloading

    for m in modules:
        apply_group_offloading(
            m,
            onload_device=torch.device(S["device"]),
            offload_device=torch.device("cpu"),
            offload_type="leaf_level",
            use_stream=S["device"] == "cuda",
        )


def _place(torch, modules, low_vram):
    if S["device"] == "cpu":
        return
    if low_vram:
        _group_offload(torch, *modules)
    else:
        for m in modules:
            m.to(S["device"])


def _sub(name):
    return os.path.join(S["dir"], name)


def _encode_prompt(prompt):
    """Metin kodlayıcıyı + tokenizer'ı yükler, sabit metni kodlar, gömmeyi CPU'ya alır ve kodlayıcıyı atar."""
    import torch
    from diffusers import Flux2KleinPipeline
    from transformers import AutoTokenizer, Qwen3ForCausalLM

    te = Qwen3ForCausalLM.from_pretrained(_sub("text_encoder"), dtype=S["te_dtype"])
    tok = AutoTokenizer.from_pretrained(_sub("tokenizer"))
    _apply_sdnq_options(torch, (te,), S["te_dtype"], S["pre_ampere"])
    _place(torch, (te,), S["low_vram"])
    tp = Flux2KleinPipeline(scheduler=None, vae=None, text_encoder=te, tokenizer=tok, transformer=None, is_distilled=True)
    with torch.inference_mode():
        emb, *_ = tp.encode_prompt(prompt=prompt, device=torch.device(S["device"]))
    if S["fp16"]:
        emb = emb.to(dtype=S["dtype"])
    S["embeds"] = emb.detach().to("cpu")
    S["prompt"] = prompt
    del tp, te, tok, emb
    _empty_cache(torch)


def load_klein(msg):
    import torch
    from diffusers import AutoencoderKLFlux2, Flux2KleinPipeline, Flux2Transformer2DModel, FlowMatchEulerDiscreteScheduler

    low_vram = bool(msg.get("low_vram", False))
    S.update(low_vram=low_vram, klein=True)
    t0 = time.time()
    _with_qmm_fallback(torch, lambda: _encode_prompt(msg.get("prompt") or ""))
    t1 = time.time()

    vae_dtype = torch.float32 if S["fp16"] else S["dtype"]
    transformer = Flux2Transformer2DModel.from_pretrained(_sub("transformer"), dtype=S["dtype"])
    vae = AutoencoderKLFlux2.from_pretrained(_sub("vae"), dtype=vae_dtype)
    sched = FlowMatchEulerDiscreteScheduler.from_pretrained(_sub("scheduler"))
    _apply_sdnq_options(torch, (transformer,), S["dtype"], S["pre_ampere"])
    pipe = Flux2KleinPipeline(scheduler=sched, vae=vae, text_encoder=None, tokenizer=None, transformer=transformer, is_distilled=True)
    if S["device"] == "cuda":
        if low_vram:
            _group_offload(torch, pipe.transformer)
        else:
            pipe.transformer.to("cuda")
        pipe.vae.to("cuda")
    S["pipe"] = pipe
    _empty_cache(torch)
    return {"te_secs": round(t1 - t0, 1), "dit_secs": round(time.time() - t1, 1)}


def load_legacy(msg):
    """Klein dışı boru hatları (örn. FluxKontextPipeline): eski davranış, her çağrıda metin."""
    import torch
    import diffusers

    cls = getattr(diffusers, msg["pipeline"])
    pipe = cls.from_pretrained(msg["dir"], torch_dtype=S["dtype"])
    if S["device"] == "cuda":
        if msg.get("low_vram", True):
            pipe.enable_sequential_cpu_offload()
        else:
            pipe.enable_model_cpu_offload()
    S.update(pipe=pipe, klein=False)
    return {}


def load(msg):
    import torch

    # Ampere öncesinde SDNQ'nun Triton/compile çekirdekleri kapatılmalı; sdnq içe aktarılmadan ÖNCE.
    S["pre_ampere"] = _pre_ampere(torch)
    if S["pre_ampere"]:
        os.environ.setdefault("SDNQ_USE_TRITON_MM", "0")
        os.environ.setdefault("SDNQ_USE_TORCH_COMPILE", "0")
    import logging

    logging.getLogger("sdnq").setLevel(logging.ERROR)
    from sdnq import SDNQConfig  # noqa: F401  (SDNQ'yu diffusers/transformers'a kaydeder)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        fp16 = S["pre_ampere"] or not torch.cuda.is_bf16_supported(including_emulation=False)
        dtype = torch.float16 if fp16 else torch.bfloat16
        te_dtype = torch.float32 if fp16 else dtype
    else:
        fp16, dtype, te_dtype = False, torch.bfloat16, torch.bfloat16
    S.update(device=device, dtype=dtype, te_dtype=te_dtype, fp16=fp16, dir=msg["dir"], embeds=None, prompt=None)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    if msg.get("pipeline", "Flux2KleinPipeline") == "Flux2KleinPipeline":
        extra = load_klein(msg)
    else:
        extra = load_legacy(msg)
    out = {"dtype": str(dtype).replace("torch.", ""), "fp16_path": fp16, "secs": round(time.time() - t0, 1), "qmm": S.get("qmm", False), **extra}
    if device == "cuda":
        out["peak_mb"] = round(torch.cuda.max_memory_allocated() / 2**20)
    return out


def edit(msg):
    import torch
    from PIL import Image

    img = Image.open(msg["image"]).convert("RGB")
    w, h = img.size
    if w % 16 or h % 16:
        raise ValueError(f"image size {w}x{h} must be a multiple of 16 (Rust side pads; no resizing)")
    pipe = S["pipe"]
    if S["device"] == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()

    def run():
        with torch.inference_mode():
            gen = torch.Generator(device="cpu").manual_seed(int(msg.get("seed", 1)))
            kw = dict(
                image=img,
                height=h,
                width=w,
                num_inference_steps=int(msg.get("steps", 4)),
                guidance_scale=float(msg.get("guidance", 1.0)),
                generator=gen,
            )
            if not S["klein"]:
                res = pipe(prompt=msg["prompt"], **kw).images[0]
            else:
                want = msg.get("prompt")
                if want and want != S["prompt"]:
                    _encode_prompt(want)  # metin değişti: yeniden kodla
                emb = S["embeds"].to(device=S["device"], dtype=S["dtype"])
                vae = pipe.vae
                if vae.dtype == torch.float32 and emb.dtype != torch.float32:
                    # diffusers latent'i VAE dtype'ına çevirmeden vae.decode'a verir: elle çöz
                    lat = pipe(prompt_embeds=emb, output_type="latent", **kw).images
                    lat = lat.to(device=vae.device, dtype=vae.dtype)
                    dec = vae.decode(lat, return_dict=False)[0]
                    res = pipe.image_processor.postprocess(dec, output_type="pil")[0]
                else:
                    res = pipe(prompt_embeds=emb, **kw).images[0]
        return res

    res = _with_qmm_fallback(torch, run)
    res.save(msg["out"])
    out = {"secs": round(time.time() - t0, 2), "qmm": S.get("qmm", False)}
    if S["device"] == "cuda":
        out["peak_mb"] = round(torch.cuda.max_memory_allocated() / 2**20)
    return out


for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    try:
        msg = json.loads(line)
        if msg["cmd"] == "load":
            reply({"ok": True, **load(msg)})
        elif msg["cmd"] == "edit":
            reply({"ok": True, **edit(msg)})
        elif msg["cmd"] == "quit":
            break
    except Exception as e:  # noqa: BLE001
        traceback.print_exc(file=sys.stderr)
        reply({"ok": False, "error": f"{type(e).__name__}: {e}"})
