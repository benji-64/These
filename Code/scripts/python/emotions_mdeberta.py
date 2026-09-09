"""
JDMA — annotation des verbatims par 16 emotions (zero-shot, DeBERTa-v3-large).

Reprend l'architecture data-parallele de Analyse justice/JDMA_justice_V1.py,
mais avec un classifieur NLI (transformers) au lieu d'un LLM generatif (vLLM).

EXECUTION DATA-PARALLELE SUR 4 GPU
----------------------------------
Le script se lance en un seul clic (PyCharm : Run). Deux modes, choisis
automatiquement selon la variable d'environnement SHARD_ID :

  * SHARD_ID absent  -> mode ORCHESTRATEUR
        Lit le CSV, le decoupe en N_SHARDS tranches contiguës, relance
        N_SHARDS fois CE MEME fichier en sous-processus, chacun avec
        CUDA_VISIBLE_DEVICES=k, puis fusionne les sorties partielles.

  * SHARD_ID = k     -> mode WORKER
        Ne voit qu'un seul GPU, y charge une replique complete du modele
        et ne traite que la tranche k. Ecrit emotions_mdeberta.shard0.csv, etc.

Pourquoi data-parallele ? deberta-v3-large fait 435 M de parametres (~1,7 Go
en bf16). Le modele tient largement sur un seul GPU : 4 repliques independantes
eliminent toute communication inter-GPU. Le tensor-parallelisme n'aurait ici
aucun sens.

COUT DE L'INFERENCE — a lire avant de lancer
--------------------------------------------
La classification zero-shot par NLI n'est PAS un passage avant par texte : le
modele evalue une paire (texte, hypothese) par label. Avec 16 emotions et
160 962 verbatims, cela fait 2 575 392 passages avant. C'est le facteur 16 qui
domine tout le reste — d'ou les deux optimisations ci-dessous :

  * tri par longueur : les textes de taille voisine sont regroupes dans un meme
    batch, ce qui reduit fortement le remplissage (padding) inutile. L'ordre
    d'origine est restaure a l'ecriture.
  * checkpoint / reprise : chaque shard sauvegarde son avancement. Un shard
    interrompu repart ou il s'etait arrete au lieu de tout recalculer.

NOTE : le modele est anglophone, applique a des textes francais avec des labels
francais et un template d'hypothese anglais. C'est contre-intuitif mais c'est la
configuration qui donne les meilleurs resultats sur ce corpus (essais anterieurs
+ validation contre le "Ressenti usager"). Le fp16 fonctionne ici, contrairement
a mDeBERTa ; DTYPE=bfloat16 est le meilleur choix sur A100/H100.

Le modele etant 5x plus gros que mDeBERTa-v3-base, compter environ 5x le temps
de calcul (ordre de grandeur : 1 a 2 h sur 4 H100 pour 160 962 verbatims).

Prerequis :
    pip install -U transformers torch pandas sentencepiece
Lancer :
    python emotions_mdeberta.py                  # 4 GPU, corpus complet
    DTYPE=bfloat16 python emotions_mdeberta.py   # recommande sur A100/H100
    LIMIT=2000 python emotions_mdeberta.py       # essai rapide sur 2000 lignes
"""

import math
import os
import subprocess
import sys
import threading
import time

import pandas as pd

# ---------------------------------------------------------------------------
# 0. REPERTOIRE DE TRAVAIL
# ---------------------------------------------------------------------------
# PyCharm ne lance pas forcement le script depuis son propre dossier. On ancre
# tous les chemins sur la racine Code/ (deux niveaux au-dessus de ce fichier)
# pour que data/processed/... resolve toujours correctement.
SCRIPT_PATH = os.path.abspath(__file__)
SCRIPT_DIR = os.path.dirname(SCRIPT_PATH)
RACINE = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))   # .../Code
os.chdir(RACINE)

# ---------------------------------------------------------------------------
# 1. CONFIGURATION
# ---------------------------------------------------------------------------
# deberta-v3-large-zeroshot-v2.0 (435 M param., specialise zero-shot) et non
# mDeBERTa-v3-base : sur ce corpus, valide contre le "Ressenti usager" declare,
# le grand modele anglophone l'emporte sur 14 emotions sur 16 (AUC 0,967 contre
# 0,943 pour l'indice synthetique) et produit des scores bien mieux etales.
MODEL_ID    = os.environ.get(
    "MODEL_ID", "MoritzLaurer/deberta-v3-large-zeroshot-v2.0")
INPUT_PATH  = os.environ.get("INPUT_PATH",  "data/processed/verbatims.csv")
OUTPUT_PATH = os.environ.get("OUTPUT_PATH", "data/processed/emotions_large.csv")
TEXT_COL    = "description"
ID_COL      = "id_experience"

# Template d'hypothese EN ANGLAIS sur des labels francais, conformement aux
# essais deja menes (l'anglais donne de meilleurs resultats que le francais sur
# ce corpus) et a l'identique de scripts/python/quick_deberta.py, pour que les
# deux annotations restent comparables. Le modele a ete entraine avec 10 % de
# paires hypothese-anglaise / premisse-etrangere : ce mode est prevu.
HYPOTHESE   = os.environ.get("HYPOTHESE", "The emotions of this text are {}")

MAX_CHARS   = int(os.environ.get("MAX_CHARS", "4000"))   # avant tokenisation
MAX_LENGTH  = int(os.environ.get("MAX_LENGTH", "512"))   # limite de mDeBERTa
BATCH_SIZE  = int(os.environ.get("BATCH_SIZE", "32"))    # en TEXTES, pas en paires
DTYPE       = os.environ.get("DTYPE", "float32")         # float32 | bfloat16 | float16
CHECKPOINT  = int(os.environ.get("CHECKPOINT", "2000"))  # sauvegarde tous les N textes

# Parallelisme
N_SHARDS    = int(os.environ.get("N_SHARDS", "4"))       # 1 shard = 1 GPU
GPU_IDS     = os.environ.get("GPU_IDS", "")              # ex. "0,1,2,3" ; vide = 0..N-1
LIMIT       = int(os.environ.get("LIMIT", "0"))          # 0 = tout le fichier

# Rempli automatiquement par l'orchestrateur ; None => on EST l'orchestrateur.
SHARD_ID    = os.environ.get("SHARD_ID")

# ---------------------------------------------------------------------------
# 2. LES 16 EMOTIONS
# ---------------------------------------------------------------------------
# Liste identique a celle de scripts/python/quick_deberta.py : les deux
# annotations restent comparables label a label.
EMOTIONS = [
    "Angoisse", "Anxiété", "Bonheur", "Colère", "Déception", "Dégoût",
    "Dépit", "Enthousiasme", "Gratitude", "Indignation", "Inquiétude",
    "Plaisir", "Regret", "Réjouissance", "Tranquillité", "Sentiment d'injustice",
]

# L'hypothese est construite par simple format() : le template ci-dessus donne
# "The emotions of this text are Angoisse". Le template est volontairement
# identique pour les 16 labels — un template different par emotion rendrait les
# scores non comparables entre eux.

# ---------------------------------------------------------------------------
# 3. DECOUPAGE EN SHARDS
# ---------------------------------------------------------------------------
def bornes_shards(n_lignes, n_shards):
    """Decoupe [0, n_lignes) en n_shards tranches contiguës de taille aussi
    egale que possible. Le reste est reparti sur les premiers shards (jamais
    de shard vide tant que n_lignes >= n_shards)."""
    base, reste = divmod(n_lignes, n_shards)
    bornes, debut = [], 0
    for k in range(n_shards):
        taille = base + (1 if k < reste else 0)
        bornes.append((debut, debut + taille))
        debut += taille
    return bornes


def chemin_shard(k):
    racine, ext = os.path.splitext(OUTPUT_PATH)
    return f"{racine}.shard{k}{ext}"


def charger_corpus():
    """Lecture du CSV commune a l'orchestrateur et aux workers, pour que le
    decoupage soit calcule exactement de la meme facon des deux cotes.
    Les verbatims contiennent des retours a la ligne : parser CSV obligatoire."""
    df = pd.read_csv(INPUT_PATH, usecols=[ID_COL, TEXT_COL], dtype={ID_COL: str})
    if LIMIT:
        df = df.head(LIMIT).copy()
    return df


# ---------------------------------------------------------------------------
# 4. MODE WORKER — un seul GPU, une seule tranche
# ---------------------------------------------------------------------------
def run_worker(shard_id):
    # Import ici et pas en tete de fichier : torch initialise CUDA a l'import,
    # or CUDA_VISIBLE_DEVICES doit deja etre positionne. Dans le processus
    # orchestrateur, cet import ne doit jamais avoir lieu.
    import torch
    from transformers import pipeline

    df_total = charger_corpus()
    debut, fin = bornes_shards(len(df_total), N_SHARDS)[shard_id]
    df = df_total.iloc[debut:fin].copy()
    df["_ordre"] = range(debut, fin)          # position d'origine, pour la fusion

    gpu_physique = os.environ.get("CUDA_VISIBLE_DEVICES", "?")
    print(f"shard {shard_id} : lignes {debut}..{fin - 1} ({len(df)} verbatims) "
          f"sur GPU physique {gpu_physique}", flush=True)

    # --- reprise sur checkpoint --------------------------------------------
    deja = {}
    chemin = chemin_shard(shard_id)
    if os.path.exists(chemin):
        anciens = pd.read_csv(chemin, dtype={ID_COL: str})
        deja = {r[ID_COL]: r for _, r in anciens.iterrows()}
        print(f"shard {shard_id} : reprise, {len(deja)} verbatims deja annotes",
              flush=True)

    a_faire = df[~df[ID_COL].isin(deja)].copy()
    if a_faire.empty:
        print(f"shard {shard_id} : rien a faire", flush=True)
        return

    # --- modele -------------------------------------------------------------
    if not torch.cuda.is_available():
        raise SystemExit("Aucun GPU visible dans ce worker.")
    # CUDA_VISIBLE_DEVICES remappe : le GPU alloue est toujours vu comme le 0.
    device = 0
    dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16,
             "float16": torch.float16}[DTYPE]
    # Le fp16 est casse sur mDeBERTa uniquement (microsoft/DeBERTa#77).
    if DTYPE == "float16" and "mdeberta" in MODEL_ID.lower():
        raise SystemExit("mDeBERTa ne supporte pas le fp16 : utiliser float32 ou bfloat16.")

    # transformers a renomme torch_dtype -> dtype ; on accepte les deux pour
    # ne pas dependre de la version installee.
    kw = dict(task="zero-shot-classification", model=MODEL_ID, device=device,
              batch_size=BATCH_SIZE * len(EMOTIONS))   # le pipeline batche des PAIRES
    try:
        classifieur = pipeline(dtype=dtype, **kw)
    except TypeError:
        classifieur = pipeline(torch_dtype=dtype, **kw)
    classifieur.tokenizer.model_max_length = MAX_LENGTH

    # --- tri par longueur ---------------------------------------------------
    # Les batches homogenes en longueur reduisent le padding. On travaille sur
    # une copie triee, l'ordre d'origine etant porte par la colonne _ordre.
    textes = [("" if pd.isna(t) else str(t))[:MAX_CHARS] for t in a_faire[TEXT_COL]]
    ids = a_faire[ID_COL].tolist()
    ordres = a_faire["_ordre"].tolist()
    tri = sorted(range(len(textes)), key=lambda i: len(textes[i]))

    resultats = list(deja.values())
    n_total = len(tri)
    t0 = time.time()

    for b_debut in range(0, n_total, BATCH_SIZE):
        lot = tri[b_debut:b_debut + BATCH_SIZE]
        sorties = classifieur(
            [textes[i] for i in lot],
            candidate_labels=EMOTIONS,
            hypothesis_template=HYPOTHESE,
            multi_label=True,       # les emotions ne sont pas exclusives :
        )                           # chaque score est un entailment independant
        if isinstance(sorties, dict):          # cas d'un lot d'un seul texte
            sorties = [sorties]

        for i, sortie in zip(lot, sorties):
            scores = dict(zip(sortie["labels"], sortie["scores"]))
            ligne = {ID_COL: ids[i], "_ordre": ordres[i]}
            ligne.update({e: round(scores.get(e, float("nan")), 5) for e in EMOTIONS})
            resultats.append(ligne)

        fait = b_debut + len(lot)
        if fait % CHECKPOINT < BATCH_SIZE or fait == n_total:
            pd.DataFrame(resultats).to_csv(chemin, index=False, encoding="utf-8-sig")
            debit = fait / max(time.time() - t0, 1e-9)
            reste = (n_total - fait) / max(debit, 1e-9)
            print(f"shard {shard_id} : {fait}/{n_total} "
                  f"({debit:.1f} textes/s, reste ~{reste / 60:.0f} min)", flush=True)

    pd.DataFrame(resultats).to_csv(chemin, index=False, encoding="utf-8-sig")
    print(f"shard {shard_id} termine en {(time.time() - t0) / 60:.1f} min -> {chemin}",
          flush=True)


# ---------------------------------------------------------------------------
# 5. MODE ORCHESTRATEUR — lance et surveille les N workers
# ---------------------------------------------------------------------------
def _relais_sortie(proc, prefixe):
    """Recopie la sortie d'un sous-processus dans la console, prefixee par le
    numero de shard, afin de suivre les 4 GPU dans un seul flux."""
    for ligne in proc.stdout:
        print(f"{prefixe} {ligne.rstrip()}", flush=True)


def precharger_modele():
    """Telecharge le modele UNE SEULE FOIS avant de lancer les workers.

    Sans cela, les 4 workers demarrent ensemble et tentent de telecharger le
    meme modele simultanement : collision sur le cache Hugging Face et/ou
    limitation de debit cote serveur (requetes non authentifiees). C'est la
    cause classique d'echec au tout premier lancement d'un nouveau modele.
    huggingface_hub n'initialise pas CUDA : cet import est sans danger dans
    le processus orchestrateur."""
    from huggingface_hub import snapshot_download
    print(f"verification du cache local pour {MODEL_ID}…", flush=True)
    chemin = snapshot_download(MODEL_ID)
    print(f"modele disponible : {chemin}", flush=True)


def run_orchestrateur():
    precharger_modele()
    df_total = charger_corpus()
    n = len(df_total)
    bornes = bornes_shards(n, N_SHARDS)

    gpus = [g.strip() for g in GPU_IDS.split(",") if g.strip()] \
        or [str(k) for k in range(N_SHARDS)]
    if len(gpus) != N_SHARDS:
        raise SystemExit(f"GPU_IDS={GPU_IDS!r} ne fournit pas {N_SHARDS} GPU.")

    print(f"{n} verbatims x {len(EMOTIONS)} emotions = "
          f"{n * len(EMOTIONS):,} passages avant", flush=True)
    print(f"{N_SHARDS} shards : "
          + ", ".join(f"GPU {gpus[k]}={b - a}" for k, (a, b) in enumerate(bornes)),
          flush=True)

    procs, threads = [], []
    for k in range(N_SHARDS):
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = gpus[k]   # le worker ne verra qu'un GPU
        env["SHARD_ID"] = str(k)
        env["N_SHARDS"] = str(N_SHARDS)
        env["INPUT_PATH"] = INPUT_PATH
        env["OUTPUT_PATH"] = OUTPUT_PATH
        env["LIMIT"] = str(LIMIT)
        env["TOKENIZERS_PARALLELISM"] = "false"  # evite un warning et des forks inutiles
        env["PYTHONUNBUFFERED"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"

        p = subprocess.Popen(
            [sys.executable, SCRIPT_PATH],
            cwd=RACINE,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            encoding="utf-8",
            errors="replace",
        )
        procs.append(p)
        t = threading.Thread(target=_relais_sortie, args=(p, f"[shard {k}]"), daemon=True)
        t.start()
        threads.append(t)

    codes_retour = []
    try:
        for p in procs:
            codes_retour.append(p.wait())
    except KeyboardInterrupt:
        print("Interruption : arrêt des shards…", flush=True)
        for p in procs:
            p.terminate()
        raise
    for t in threads:
        t.join(timeout=5)

    echecs = [k for k, c in enumerate(codes_retour) if c != 0]
    if echecs:
        raise SystemExit(
            f"Shards en échec : {echecs} (codes {codes_retour}). "
            f"Sortie finale NON écrite ; les checkpoints restent sur disque, "
            f"relancer le script reprendra ou les shards se sont arrêtés."
        )

    fusionner()


def fusionner():
    """Recolle les tranches dans l'ordre d'origine et ecrit OUTPUT_PATH."""
    morceaux = []
    for k in range(N_SHARDS):
        chemin = chemin_shard(k)
        if not os.path.exists(chemin):
            raise SystemExit(f"Fichier de shard manquant : {chemin}")
        morceaux.append(pd.read_csv(chemin, dtype={ID_COL: str}))

    df = pd.concat(morceaux, ignore_index=True)
    df = df.sort_values("_ordre").drop(columns=["_ordre"]).reset_index(drop=True)
    df = df[[ID_COL] + EMOTIONS]
    df.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")

    print(f"\nFusion : {len(df)} lignes -> {OUTPUT_PATH}", flush=True)
    print(f"scores manquants : {int(df[EMOTIONS].isna().any(axis=1).sum())}", flush=True)
    print("\nscore moyen par emotion :", flush=True)
    for e, v in df[EMOTIONS].mean().sort_values(ascending=False).items():
        print(f"  {e:24s} {v:.3f}", flush=True)


# ---------------------------------------------------------------------------
# 6. POINT D'ENTREE
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    if SHARD_ID is None:
        run_orchestrateur()
    else:
        run_worker(int(SHARD_ID))
