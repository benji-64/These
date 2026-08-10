#!/usr/bin/env bash
# Annotation emotionnelle JDMA - 41 labels - RunPod multi-GPU
# Usage : bash run.sh prep | run | status | merge
set -euo pipefail

WORKDIR=/workspace
IN="$WORKDIR/verbatims.csv"
OUT="$WORKDIR/emotions_41"
LOGS="$OUT/logs"
CFG="$OUT/run_config.json"
WORKER="$WORKDIR/emotions41_worker.py"
SHA_REF=69b0f486b0c36d9f6ec8a4ae5245039edb3281fb7fd1e2738503ae452ecc21a3
ROWS_REF=160962
MODEL=MoritzLaurer/deberta-v3-large-zeroshot-v2.0
REV=cf44676c28ba7312e5c5f8f8d2c22b3e0c9cdae2
export HF_HOME=/root/.cache/huggingface
export TOKENIZERS_PARALLELISM=false
mkdir -p "$LOGS"
NG=$(nvidia-smi -L | wc -l)

# ---------------------------------------------------------------- worker
write_worker() {
cat > "$WORKER" <<'PYEOF'
import os, json, time, sys
import numpy as np, pandas as pd, torch
from transformers import pipeline

CFG = json.load(open(os.environ["RUN_CONFIG"]))
SHARD_ID = int(os.environ["SHARD_ID"]); BENCH = int(os.environ.get("BENCH", "0"))
ID_COL, TEXT_COL = CFG["id_col"], CFG["text_col"]
LABELS = CFG["labels"]; DEB, FIN = CFG["ranges"][SHARD_ID]
OUT = os.path.join(CFG["output_dir"], f"emotions41.shard{SHARD_ID}.csv")
log = lambda m: print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)

df = pd.read_csv(CFG["input_path"], usecols=[ID_COL, TEXT_COL], dtype={ID_COL: str})
df[TEXT_COL] = df[TEXT_COL].fillna("").astype(str)
part = df.iloc[DEB:FIN].copy(); part["_ordre"] = range(DEB, FIN); del df
if BENCH: part = part.head(BENCH).copy()
log(f"tranche {SHARD_ID} : lignes {DEB}..{FIN-1} ({len(part):,} verbatims)")

deja = pd.DataFrame()
if not BENCH and os.path.exists(OUT):
    deja = pd.read_csv(OUT, dtype={ID_COL: str}); log(f"reprise : {len(deja):,} deja annotes")
faits = set(deja[ID_COL]) if len(deja) else set()
reste = part[~part[ID_COL].isin(faits)]
if len(reste) == 0: log("tranche deja complete"); sys.exit(0)
log(f"a traiter : {len(reste):,}")

dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}[CFG["dtype"]]
pair_batch = CFG["pair_batch"]
kw = dict(task="zero-shot-classification", model=CFG["model_id"], revision=CFG["revision"],
          device=0, batch_size=pair_batch)
try: clf = pipeline(dtype=dtype, **kw)
except TypeError: clf = pipeline(torch_dtype=dtype, **kw)
clf.tokenizer.model_max_length = CFG["max_length"]
log(f"modele charge ({sum(p.numel() for p in clf.model.parameters())/1e6:.0f} M param., {dtype})")

textes = reste[TEXT_COL].str.slice(0, CFG["max_chars"]).tolist()
ids = reste[ID_COL].tolist(); ordres = reste["_ordre"].tolist()
tri = sorted(range(len(textes)), key=lambda i: len(textes[i]))

def annoter(lot):
    global pair_batch
    while True:
        try:
            o = clf([textes[i] for i in lot], candidate_labels=LABELS,
                    hypothesis_template=CFG["hypothesis_template"], multi_label=True)
            return [o] if isinstance(o, dict) else o
        except torch.cuda.OutOfMemoryError:
            if pair_batch <= 16: raise
            pair_batch //= 2; clf._batch_size = pair_batch
            torch.cuda.empty_cache(); log(f"OOM -> pair_batch reduit a {pair_batch}")

lignes = deja.to_dict("records") if len(deja) else []
n, t0, chunk = len(tri), time.time(), CFG["text_chunk"]
for b in range(0, n, chunk):
    lot = tri[b:b + chunk]
    for i, o in zip(lot, annoter(lot)):
        s = dict(zip(o["labels"], o["scores"]))
        r = {ID_COL: ids[i], "_ordre": ordres[i]}
        r.update({e: round(float(s.get(e, np.nan)), 5) for e in LABELS})
        lignes.append(r)
    fait = b + len(lot)
    if not BENCH and (fait % CFG["checkpoint"] < chunk or fait == n):
        pd.DataFrame(lignes).to_csv(OUT, index=False, encoding="utf-8-sig")
        d = fait / max(time.time() - t0, 1e-9)
        log(f"{fait:>7,}/{n:,}  {d:6.2f} txt/s  reste ~{(n-fait)/max(d,1e-9)/60:5.1f} min")
if BENCH:
    d = n / (time.time() - t0); print(f"BENCH {d:.2f} txt/s", flush=True)
else:
    pd.DataFrame(lignes).to_csv(OUT, index=False, encoding="utf-8-sig")
    log(f"tranche {SHARD_ID} terminee en {(time.time()-t0)/60:.1f} min")
PYEOF
}

# ---------------------------------------------------------------- config
write_config() {
NG="$NG" OUT="$OUT" IN="$IN" MODEL="$MODEL" REV="$REV" CFG="$CFG" \
ROWS_REF="$ROWS_REF" SHA_REF="$SHA_REF" python3 <<'PYEOF'
import json, os, hashlib, datetime, pandas as pd, transformers, sys
IN, OUT, CFG = os.environ["IN"], os.environ["OUT"], os.environ["CFG"]
NG, ROWS_REF = int(os.environ["NG"]), int(os.environ["ROWS_REF"])

h = hashlib.sha256()
with open(IN, "rb") as f:
    while (b := f.read(1 << 20)): h.update(b)
sha = h.hexdigest()
if sha != os.environ["SHA_REF"]:
    sys.exit(f"ARRET - empreinte du corpus incorrecte.\n  taille  : {os.path.getsize(IN):,} o"
             f"\n  attendu : {os.environ['SHA_REF']}\n  obtenu  : {sha}\n  -> transfert incomplet.")

df = pd.read_csv(IN, usecols=["id_experience", "description"], dtype={"id_experience": str})
assert len(df) == ROWS_REF, f"{len(df)} lignes pour {ROWS_REF} attendues"
assert df.id_experience.duplicated().sum() == 0, "identifiants dupliques"

LABELS = ["Angoisse","Anxiété","Apaisement","Appréhension","Bonheur","Calme","Colère",
"Confiance","Confusion","Découragement","Déception","Dégoût","Dépit","Désespoir",
"Détermination","Détresse","Doute","Enthousiasme","Étonnement","Frustration","Gratitude",
"Honte","Impuissance","Incertitude","Incompréhension","Indignation","Inquiétude",
"Insatisfaction","Lassitude","Persévérance","Plaisir","Rassurance","Regret","Réjouissance",
"Renoncement","Résignation","Satisfaction","Sentiment d'abandon","Sentiment d'injustice",
"Surprise","Tranquillité"]
assert len(LABELS) == 41 and len(set(LABELS)) == 41

base, reste = divmod(len(df), NG); ranges, d = [], 0
for i in range(NG):
    t = base + (1 if i < reste else 0); ranges.append([d, d + t]); d += t

cfg = dict(model_id=os.environ["MODEL"], revision=os.environ["REV"],
           hypothesis_template="The emotions of this text are {}", labels=LABELS,
           dtype="bfloat16", max_length=512, max_chars=4000, multi_label=True,
           text_chunk=64, pair_batch=256, checkpoint=2000,
           corpus_sha256=sha, n_rows=len(df), input_path=IN, output_dir=OUT,
           id_col="id_experience", text_col="description", n_shards=NG, ranges=ranges,
           transformers=transformers.__version__,
           created_at=datetime.datetime.utcnow().isoformat() + "Z")

VOL = {"created_at","output_dir","input_path","text_chunk","pair_batch","checkpoint"}
if os.path.exists(CFG):
    old = json.load(open(CFG))
    diff = {k: (old.get(k), v) for k, v in cfg.items() if k not in VOL and old.get(k) != v}
    if diff:
        sys.exit("ARRET - configuration divergente :\n" +
                 "\n".join(f"  {k} : {str(a)[:60]} -> {str(n)[:60]}" for k,(a,n) in diff.items()))
    cfg = {**old, **{k: cfg[k] for k in VOL}}
json.dump(cfg, open(CFG, "w"), ensure_ascii=False, indent=2)
print(f"corpus {len(df):,} verbatims | sha {sha[:16]}... OK")
print(f"{NG} tranches : " + ", ".join(f"{a}-{b-1}" for a, b in ranges))
print(f"{len(df)*41:,} passages avant")
PYEOF
}

# ---------------------------------------------------------------- commandes
case "${1:-run}" in

prep)
  python3 -m pip install -q "transformers==4.44.2" "tokenizers==0.19.1" \
      "sentencepiece==0.2.0" "protobuf<5" pandas numpy hf_transfer
  python3 -c "import torch; print('torch', torch.__version__, '| GPU', torch.cuda.device_count(), '| bf16', torch.cuda.is_bf16_supported())"
  write_worker; echo "worker -> $WORKER"
  write_config
  python3 -c "from huggingface_hub import snapshot_download; print('modele en cache :', snapshot_download('$MODEL', revision='$REV'))"
  echo; echo "Etalonnage sur 1 GPU..."
  RUN_CONFIG="$CFG" SHARD_ID=0 CUDA_VISIBLE_DEVICES=0 BENCH=192 PYTHONUNBUFFERED=1 \
    python3 "$WORKER" 2>&1 | tail -3
  echo; echo "Si le debit est coherent (>10 txt/s), lancez :  bash run.sh run"
  ;;

run)
  [ -f "$CFG" ] || { echo "Lancez d'abord : bash run.sh prep"; exit 1; }
  for k in $(seq 0 $((NG-1))); do
    RUN_CONFIG="$CFG" SHARD_ID=$k CUDA_VISIBLE_DEVICES=$k PYTHONUNBUFFERED=1 \
      nohup python3 "$WORKER" >> "$LOGS/shard$k.log" 2>&1 &
    echo "tranche $k -> GPU $k  PID $!"
  done
  echo; echo "Lance. Suivi :  bash run.sh status"
  ;;

status)
  python3 - "$CFG" <<'PYEOF'
import json, os, subprocess, sys
c = json.load(open(sys.argv[1])); OUT = c["output_dir"]; tot = 0
print(f"{'tr':>3} {'etat':>10} {'annotes':>9} {'/ cible':>9} {'%':>6}")
print("-"*42)
for k, (a, b) in enumerate(c["ranges"]):
    f = os.path.join(OUT, f"emotions41.shard{k}.csv")
    n = sum(1 for _ in open(f, encoding="utf-8-sig")) - 1 if os.path.exists(f) else 0
    tot += n
    etat = "termine" if n >= b-a else ("en cours" if n else "-")
    print(f"{k:>3} {etat:>10} {n:>9,} {b-a:>9,} {100*n/(b-a):>5.1f}%")
print("-"*42); print(f"{'TOTAL':>14} {tot:>9,} {c['n_rows']:>9,} {100*tot/c['n_rows']:>5.1f}%")
PYEOF
  echo "workers vivants : $(pgrep -fc emotions41_worker.py 2>/dev/null || true) / $NG"
  for f in "$LOGS"/shard*.log; do echo "  $(basename $f): $(tail -1 $f)"; done
  ;;

merge)
  python3 - "$CFG" <<'PYEOF'
import json, os, sys, datetime, pandas as pd
c = json.load(open(sys.argv[1])); OUT = c["output_dir"]; L = c["labels"]; ID = c["id_col"]
morceaux = []
for k, (a, b) in enumerate(c["ranges"]):
    f = os.path.join(OUT, f"emotions41.shard{k}.csv")
    if not os.path.exists(f): sys.exit(f"tranche {k} absente")
    m = pd.read_csv(f, dtype={ID: str})
    if len(m) != b - a: sys.exit(f"tranche {k} incomplete : {len(m)} / {b-a}")
    morceaux.append(m)
final = (pd.concat(morceaux, ignore_index=True).sort_values("_ordre")
           .drop(columns=["_ordre"]).reset_index(drop=True))[[ID] + L]
src = pd.read_csv(c["input_path"], usecols=[ID], dtype={ID: str})
assert len(final) == c["n_rows"] and set(final[ID]) == set(src[ID])
assert final[L].isna().sum().sum() == 0
p = os.path.join(OUT, "emotions41_full.csv")
final.to_csv(p, index=False, encoding="utf-8-sig")
json.dump({**c, "merged_at": datetime.datetime.utcnow().isoformat()+"Z"},
          open(os.path.join(OUT, "emotions41_full.manifest.json"), "w"),
          ensure_ascii=False, indent=2)
print(f"{len(final):,} lignes x {len(L)} labels -> {p}\n")
import numpy as np
d = pd.DataFrame({"moyenne": final[L].mean(), "ecart-type": final[L].std(),
                  "part>0.30": (final[L] > .30).mean(), "part>0.50": (final[L] > .50).mean()})
d["regle 5%"] = np.where(d["part>0.30"] >= .05, "ok", "SOUS SEUIL")
print(d.sort_values("part>0.30", ascending=False).round(3).to_string())
sous = d.index[d["regle 5%"] == "SOUS SEUIL"].tolist()
print(f"\nsous le seuil des 5% : {sous or '-'}")
R = final[L].corr()
pr = R.where(np.triu(np.ones(R.shape), 1).astype(bool)).stack().sort_values(ascending=False)
print(f"\n10 paires les plus correlees :\n{pr.head(10).round(3).to_string()}")
print(f"\npaires r>0.95 : {int((pr>.95).sum())} | r>0.90 : {int((pr>.90).sum())}")
PYEOF
  tar -czf "$WORKDIR/emotions41_livraison.tar.gz" -C "$OUT" \
      emotions41_full.csv emotions41_full.manifest.json run_config.json logs
  echo; ls -lh "$WORKDIR/emotions41_livraison.tar.gz"
  echo "A rapatrier AVANT d'arreter le pod."
  ;;

*) echo "usage: bash run.sh prep|run|status|merge"; exit 1 ;;
esac
