"""
Notation de la justice organisationnelle par PLUSIEURS modèles IA, avec
sauvegarde incrémentale et reprise, pour comparaison inter-modèles.

Modèles pris en charge (un à la fois, choisi via --model) :
  - gemma      : google/gemma-4-26B-A4B-it        (transformers, API multimodale)
  - nemotron   : nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16 (transformers, causal LM)
  - qwen       : DavidAU/Qwen3-30B-A1.5B-64K-...-gguf        (llama-cpp-python, GGUF)

Le prompt V4 est importé de prompt_justice.py (source unique de vérité).

Sortie : un SEUL fichier long-format `--out` avec une colonne `model`.
  colonnes : ID expérience, model, distributive, procedurale, interactionnelle, raw
La reprise est automatique : les couples (model, ID) déjà présents sont sautés,
et le fichier est sauvegardé tous les CHECKPOINT_EVERY textes.

Méthode B (data-parallel) intégrée : par défaut, le script détecte tous les GPU,
lance UN worker par GPU (chacun sur 1/N des lignes), puis FUSIONNE automatiquement
les fichiers de shard en un seul `--out`. Un seul lancement suffit :

  pip install -U transformers torch accelerate pandas openpyxl          # gemma / nemotron
  pip install -U llama-cpp-python                                       # qwen (GGUF)

  # Utilise automatiquement les 4 GPU, puis fusionne :
  python justice_multimodel_scoring.py --model gemma --input JDMA_emotions_echantillon_10000.csv

  # Choisir les GPU explicitement :
  python justice_multimodel_scoring.py --model gemma --gpus 0,1,2,3 --input ...

Chaque worker reprend où il s'était arrêté ; relancer la même commande complète la
suite. Les fichiers intermédiaires …_shard0.csv … _shardN.csv sont conservés.
"""

import argparse
import glob
import json
import os
import re
import subprocess
import sys

import pandas as pd

from prompt_justice import DIMS, build_messages

# ---------------------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------------------
INPUT_PATH_DEFAULT = "JDMA_emotions_echantillon_10000.csv"
OUTPUT_PATH_DEFAULT = "JDMA_justice_multimodel.csv"
TEXT_COL = "Description"
ID_COL = "ID expérience"
CHECKPOINT_EVERY = 25          # sauvegarde tous les N textes (plus court = moins à refaire)
MAX_NEW_TOKENS = 96            # thinking OFF -> réponse courte ; marge de sécurité
MAX_CHARS = 6000              # tronque les descriptions extrêmes (queue de distribution)

MODELS = {
    "gemma": {
        "backend": "hf_gemma",
        "model_id": "google/gemma-4-26B-A4B-it",
    },
    "nemotron": {
        "backend": "hf_causal",
        "model_id": "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16",
        "trust_remote_code": True,
    },
    "qwen": {
        "backend": "llama_gguf",
        "repo_id": "DavidAU/Qwen3-30B-A1.5B-64K-High-Speed-NEO-Imatrix-MAX-gguf",
        # nom de fichier GGUF : motif glob ; --gguf-quant permet de changer le quant
        "gguf_filename_tpl": "*{quant}*.gguf",
        "no_think_suffix": " /no_think",  # Qwen3 : désactive le raisonnement
    },
}

# ---------------------------------------------------------------------------
# PARSING ROBUSTE DE LA RÉPONSE
# ---------------------------------------------------------------------------
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_JSON_RE = re.compile(r"\{[^{}]*\}", re.DOTALL)


def _clip(v):
    try:
        return max(-1, min(1, int(v)))
    except (TypeError, ValueError):
        return None


def parse_reply(reply: str) -> dict:
    """Extrait {dist, proc, inter} d'une réponse potentiellement bruitée."""
    if not reply:
        return {d: None for d in DIMS}
    reply = _THINK_RE.sub(" ", reply)                 # retire les blocs de raisonnement
    matches = _JSON_RE.findall(reply)
    for m in reversed(matches):                       # le dernier JSON est le plus fiable
        try:
            data = json.loads(m)
        except json.JSONDecodeError:
            continue
        if any(k in data for k in DIMS):
            return {d: _clip(data.get(d)) for d in DIMS}
    return {d: None for d in DIMS}


# ---------------------------------------------------------------------------
# BACKENDS
# ---------------------------------------------------------------------------
class HFTransformersBackend:
    """Backend transformers pour Gemma (processor) et Nemotron (causal LM)."""

    def __init__(self, cfg):
        import torch
        self.torch = torch
        kind = cfg["backend"]
        model_id = cfg["model_id"]
        trc = cfg.get("trust_remote_code", False)

        if kind == "hf_gemma":
            from transformers import AutoProcessor, AutoModelForMultimodalLM
            self.tok = AutoProcessor.from_pretrained(model_id, trust_remote_code=trc)
            self.model = AutoModelForMultimodalLM.from_pretrained(
                model_id, dtype=torch.bfloat16, device_map="auto", trust_remote_code=trc,
            )
        else:  # hf_causal (Nemotron et tout autre causal LM)
            from transformers import AutoTokenizer, AutoModelForCausalLM
            self.tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=trc)
            self.model = AutoModelForCausalLM.from_pretrained(
                model_id, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=trc,
            )
        self.model.eval()

    def generate(self, text: str) -> str:
        messages = build_messages(text)
        # enable_thinking=False : les deux modèles le supportent dans leur chat template
        try:
            inputs = self.tok.apply_chat_template(
                messages, tokenize=True, return_dict=True, return_tensors="pt",
                add_generation_prompt=True, enable_thinking=False,
            )
        except TypeError:
            # chat template sans le kwarg enable_thinking
            inputs = self.tok.apply_chat_template(
                messages, tokenize=True, return_dict=True, return_tensors="pt",
                add_generation_prompt=True,
            )
        inputs = {k: v.to(self.model.device) for k, v in inputs.items()}
        input_len = inputs["input_ids"].shape[-1]
        with self.torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
        return self.tok.decode(out[0][input_len:], skip_special_tokens=True)


class LlamaGGUFBackend:
    """Backend llama-cpp-python pour le Qwen3 30B-A1.5B en GGUF."""

    def __init__(self, cfg, quant, n_gpu_layers):
        from llama_cpp import Llama
        filename = cfg["gguf_filename_tpl"].format(quant=quant)
        self.no_think = cfg.get("no_think_suffix", "")
        self.llm = Llama.from_pretrained(
            repo_id=cfg["repo_id"],
            filename=filename,          # motif glob : télécharge le bon quant
            n_ctx=8192,                 # suffisant : prompt (~3k) + texte long tronqué
            n_gpu_layers=n_gpu_layers,  # -1 = tout sur GPU ; 0 = CPU only
            verbose=False,
        )

    def generate(self, text: str) -> str:
        messages = build_messages(text)
        if self.no_think:              # force la désactivation du raisonnement
            messages[-1]["content"] += self.no_think
        resp = self.llm.create_chat_completion(
            messages=messages, temperature=0.0, max_tokens=MAX_NEW_TOKENS,
        )
        return resp["choices"][0]["message"]["content"]


def load_backend(key, cfg, args):
    if cfg["backend"] in ("hf_gemma", "hf_causal"):
        return HFTransformersBackend(cfg)
    if cfg["backend"] == "llama_gguf":
        return LlamaGGUFBackend(cfg, args.gguf_quant, args.n_gpu_layers)
    raise ValueError(f"Backend inconnu : {cfg['backend']}")


# ---------------------------------------------------------------------------
# BOUCLE PRINCIPALE AVEC REPRISE + CHECKPOINT
# ---------------------------------------------------------------------------
def already_done(out_path, model_key):
    """Renvoie l'ensemble des IDs déjà notés pour ce modèle (reprise).

    Lecture tolérante : si le crash a laissé une dernière ligne tronquée dans le
    CSV en mode append, on ignore les lignes corrompues au lieu d'échouer.
    """
    if not os.path.exists(out_path):
        return set()
    try:
        df = pd.read_csv(out_path, on_bad_lines="skip")
    except Exception:
        try:
            df = pd.read_csv(out_path, on_bad_lines="skip", engine="python")
        except Exception:
            print(f"[avertissement] impossible de lire {out_path} pour la reprise ; on repart de zéro.")
            return set()
    if "model" not in df.columns:
        return set()
    sub = df.loc[df["model"] == model_key]
    # une ligne en erreur (raw commence par __ERROR__) N'EST PAS considérée faite :
    # elle sera réessayée au prochain lancement.
    if "raw" in sub.columns:
        sub = sub[~sub["raw"].astype(str).str.startswith("__ERROR__")]
    return set(sub[ID_COL].astype(str))


def append_rows(out_path, rows):
    df = pd.DataFrame(rows)
    header = not os.path.exists(out_path)
    df.to_csv(out_path, mode="a", header=header, index=False, encoding="utf-8")


def _empty_cuda_cache():
    """Vide le cache CUDA si torch/GPU disponibles (sans échouer sinon)."""
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def free_backend(backend):
    """Libère la mémoire GPU entre deux modèles (indispensable : 30B chacun)."""
    import gc
    try:
        del backend
    except Exception:
        pass
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def run_model(model_key, df, args):
    """Note tout le dataset avec UN modèle, puis libère la mémoire."""
    cfg = MODELS[model_key]
    done = already_done(args.out, model_key)
    todo = df[~df[ID_COL].astype(str).isin(done)]
    print(f"[{model_key}] {len(df)} lignes | déjà faites : {len(done)} | à traiter : {len(todo)}")
    if len(todo) == 0:
        print(f"[{model_key}] rien à faire."); return

    print(f"[{model_key}] chargement du modèle…", flush=True)
    backend = load_backend(model_key, cfg, args)

    buffer, n = [], 0
    for _, row in todo.iterrows():
        text = row.get(TEXT_COL)
        text = ("" if pd.isna(text) else str(text))[:MAX_CHARS]
        try:
            reply = backend.generate(text) if text.strip() else ""
            scores = parse_reply(reply)
        except Exception as e:                        # ne jamais perdre le run sur une ligne
            import traceback
            tb = traceback.format_exc().splitlines()[-1]
            reply, scores = f"__ERROR__ {type(e).__name__}: {e} | {tb}", {d: None for d in DIMS}
            _empty_cuda_cache()                       # une ligne OOM ne poisonne pas la suite
        buffer.append({
            ID_COL: row[ID_COL], "model": model_key,
            **scores, "raw": (reply or "")[:300],
        })
        n += 1
        if len(buffer) >= CHECKPOINT_EVERY:
            append_rows(args.out, buffer); buffer = []
            _empty_cuda_cache()                       # limite la fragmentation VRAM
            print(f"[{model_key}] {n}/{len(todo)} traités (sauvegardé)", flush=True)

    if buffer:
        append_rows(args.out, buffer)
    print(f"[{model_key}] TERMINÉ — {n} lignes ajoutées à {args.out}")
    free_backend(backend)


def resolve_model_keys(model_arg):
    keys = list(MODELS) if model_arg == "all" else [m.strip() for m in model_arg.split(",") if m.strip()]
    unknown = [m for m in keys if m not in MODELS]
    if unknown:
        sys.exit(f"Modèle(s) inconnu(s) : {unknown}. Choix : {list(MODELS)} ou 'all'.")
    return keys


def resolve_gpus(spec):
    """Liste des GPU à utiliser. --gpus explicite, sinon auto-détection."""
    if spec:
        return [g.strip() for g in spec.split(",") if g.strip() != ""]
    try:
        import torch
        n = torch.cuda.device_count()
        if n > 0:
            return [str(i) for i in range(n)]
    except Exception:
        pass
    try:
        out = subprocess.check_output(["nvidia-smi", "-L"]).decode()
        n = sum(1 for l in out.splitlines() if l.strip().startswith("GPU "))
        if n > 0:
            return [str(i) for i in range(n)]
    except Exception:
        pass
    return ["0"]


def worker_run(args):
    """Exécuté dans chaque processus : note sa part des lignes avec les modèles."""
    model_keys = resolve_model_keys(args.model)
    df = pd.read_excel(args.input) if args.input.endswith((".xlsx", ".xls")) else pd.read_csv(args.input)
    if args.limit:
        df = df.head(args.limit)

    # chaque worker ne traite que sa part des lignes et écrit dans SON fichier.
    if args.num_shards > 1:
        df = df.reset_index(drop=True)
        df = df[df.index % args.num_shards == args.shard]
        base, ext = os.path.splitext(args.out)
        args.out = f"{base}_shard{args.shard}{ext}"
        print(f"Shard {args.shard}/{args.num_shards} : {len(df)} lignes -> {args.out}")

    print(f"Modèles à traiter (séquentiel) : {model_keys}")
    for key in model_keys:
        try:
            run_model(key, df, args)
        except Exception as e:                        # un modèle qui plante n'arrête pas les autres
            print(f"[{key}] ÉCHEC du modèle : {e}", file=sys.stderr)


def merge_shards(out_path, num_shards):
    """Fusionne …_shard0.csv … _shardN.csv en un seul fichier out_path."""
    base, ext = os.path.splitext(out_path)
    parts = []
    for f in sorted(glob.glob(f"{base}_shard*{ext}")):
        try:
            parts.append(pd.read_csv(f, on_bad_lines="skip"))
        except Exception as e:
            print(f"[fusion] {f} illisible : {e}", file=sys.stderr)
    if not parts:
        print("[fusion] aucun fichier de shard trouvé."); return
    merged = pd.concat(parts, ignore_index=True).drop_duplicates(
        subset=[ID_COL, "model"], keep="last")   # garde la dernière version (succès > erreur)
    merged.to_csv(out_path, index=False, encoding="utf-8")
    print(f"[fusion] {len(merged)} lignes -> {out_path}")


def orchestrate(args, gpus):
    """Méthode B : lance un worker par GPU, attend, puis fusionne."""
    n = len(gpus)
    procs = []
    for i, gpu in enumerate(gpus):
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = gpu
        env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        cmd = [
            sys.executable, os.path.abspath(__file__),
            "--model", args.model, "--input", args.input, "--out", args.out,
            "--num-shards", str(n), "--shard", str(i),
            "--gguf-quant", args.gguf_quant, "--n-gpu-layers", str(args.n_gpu_layers),
        ]
        if args.limit:
            cmd += ["--limit", str(args.limit)]
        print(f"→ shard {i} sur GPU physique {gpu}")
        procs.append(subprocess.Popen(cmd, env=env))
    codes = [p.wait() for p in procs]
    print(f"Codes de retour des workers : {codes}")
    merge_shards(args.out, n)
    print("Méthode B terminée.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="all",
                    help="'all' (défaut, enchaîne les 3), un modèle, "
                         "ou une liste séparée par des virgules (ex: gemma,qwen)")
    ap.add_argument("--input", default=INPUT_PATH_DEFAULT)
    ap.add_argument("--out", default=OUTPUT_PATH_DEFAULT)
    ap.add_argument("--limit", type=int, default=0, help="ne traiter que N lignes (test)")
    ap.add_argument("--gguf-quant", default="IQ4_XS", help="quant GGUF pour qwen (ex: Q4_K_M)")
    ap.add_argument("--n-gpu-layers", type=int, default=-1, help="-1=GPU complet, 0=CPU only")
    ap.add_argument("--gpus", default="",
                    help="liste des GPU pour la méthode B (ex: 0,1,2,3). Vide = auto-détection.")
    # --num-shards / --shard sont internes : renseignés automatiquement par l'orchestrateur.
    ap.add_argument("--num-shards", type=int, default=1, help=argparse.SUPPRESS)
    ap.add_argument("--shard", type=int, default=-1, help=argparse.SUPPRESS)
    args = ap.parse_args()

    # --shard >= 0  -> processus worker (lancé par l'orchestrateur ou à la main)
    if args.shard >= 0:
        worker_run(args)
        return

    # sinon : orchestrateur (méthode B automatique)
    gpus = resolve_gpus(args.gpus)
    print(f"GPU détectés/demandés : {gpus}")
    if len(gpus) <= 1:                                # un seul GPU : pas de sous-processus
        args.num_shards, args.shard = 1, 0
        worker_run(args)
    else:
        orchestrate(args, gpus)


if __name__ == "__main__":
    main()
