#!/usr/bin/env bash
#
# Lancement de JDMA_couts_gemma.py sur proliant-4h100 (4 x H100 NVL).
#
# POURQUOI CE SCRIPT PLUTOT QU'UN SIMPLE « python JDMA_couts_gemma.py » ?
#
# Parce qu'une campagne sur le corpus complet (160 962 verbatims x 3
# dimensions) dure plusieurs heures, et qu'un processus lance directement dans
# un terminal SSH meurt avec la connexion : Wi-Fi qui saute, Mac qui se met en
# veille, VPN de la fac qui coupe au bout de N heures. tmux detache le
# processus du terminal : il continue sur le serveur, tu peux fermer ton
# portable et revenir le lendemain.
#
# AVANT DE LANCER : copie verbatims.csv (Code/data/processed/verbatims.csv,
# ~91 Mo) A COTE de ce script sur le serveur — JDMA_couts_gemma.py le cherche
# dans son propre dossier, pas ailleurs. Le préflight du script refuse de
# demarrer si le fichier est absent ou si ses colonnes ne correspondent pas.
#
# USAGE (sur le serveur, apres ssh) :
#
#   ./run_gemma_fac.sh test     # 40 verbatims, ~20 min : valide la chaine
#   ./run_gemma_fac.sh full     # campagne complete (des heures)
#   ./run_gemma_fac.sh suivi    # se rattacher a la session en cours
#   ./run_gemma_fac.sh etat     # coup d'oeil sans se rattacher
#
# Toujours passer par « test » avant « full ». Le test charge reellement le
# modele : il revele en vingt minutes ce qui, sinon, echouerait a la troisieme
# heure de la campagne. Sa duree donne aussi un ordre de grandeur du debit
# reel sur cette machine, pour estimer la duree de la campagne complete.
#
# REPRISE APRES INCIDENT : JDMA_couts_gemma.py sauvegarde chaque shard apres
# chaque bloc de verbatims (pas seulement en fin de dimension) et, par
# defaut (RESUME=1), relit au demarrage ce qu'un run precedent a deja ecrit.
# Si la session tmux ou le serveur meurent en cours de campagne, il suffit de
# relancer :
#
#   ./run_gemma_fac.sh full
#
# La reprise est automatique : les verbatims deja codes ne sont pas retraites,
# seuls les blocs manquants ou dont le parsing avait echoue le sont. Pour
# forcer un recodage complet malgre des shards existants :
#
#   RESUME=0 ./run_gemma_fac.sh full

set -euo pipefail

SESSION="couts_gemma"
SCRIPT="JDMA_couts_gemma.py"

cd "$(dirname "$0")"

# Le nom du modele est fixe dans le .py ; on ne l'expose pas ici pour eviter
# deux sources de verite qui divergeraient.
usage() {
    echo "Usage : $0 {test|full|suivi|etat|stop}"
    exit 1
}

[ $# -eq 1 ] || usage

verifier_environnement() {
    if ! command -v tmux >/dev/null 2>&1; then
        echo "tmux est introuvable sur cette machine."
        echo "Sans lui, la campagne mourra a la premiere deconnexion SSH."
        echo "Repli acceptable :"
        echo "    nohup env LIMIT=0 python $SCRIPT > campagne.log 2>&1 &"
        echo "    tail -f campagne.log"
        exit 1
    fi

    if [ ! -f "$SCRIPT" ]; then
        echo "$SCRIPT introuvable dans $(pwd)."
        exit 1
    fi

    if tmux has-session -t "$SESSION" 2>/dev/null; then
        echo "Une session tmux '$SESSION' tourne deja."
        echo "  Voir     : $0 suivi"
        echo "  Arreter  : $0 stop"
        exit 1
    fi
}

lancer() {
    local limite="$1"
    local libelle="$2"

    verifier_environnement

    echo "Etat des GPU avant lancement :"
    nvidia-smi --query-gpu=index,name,memory.used,memory.total \
               --format=csv || true
    echo

    # PYTHONUNBUFFERED : sans lui, la sortie Python est mise en tampon quand
    # elle n'est pas branchee sur un terminal, et « tmux attach » affiche un
    # ecran vide pendant de longues minutes — on croit le script plante.
    tmux new-session -d -s "$SESSION" \
        "PYTHONUNBUFFERED=1 LIMIT=$limite python $SCRIPT 2>&1 | tee ${SESSION}_${libelle}.log; \
         echo; echo '--- Termine. Fenetre laissee ouverte pour lecture. ---'; \
         exec bash"

    echo "Lance : $libelle (LIMIT=$limite), session tmux '$SESSION'."
    echo "Journal : ${SESSION}_${libelle}.log"
    echo
    echo "  Suivre en direct   : $0 suivi   (puis Ctrl-b d pour detacher)"
    echo "  Coup d'oeil rapide : $0 etat"
    echo
    echo "Tu peux fermer ta session SSH : le calcul continue sur le serveur."
}

case "$1" in
    test)
        lancer 40 test
        ;;
    full)
        lancer 0 full
        ;;
    suivi)
        tmux attach -t "$SESSION"
        ;;
    etat)
        if ! tmux has-session -t "$SESSION" 2>/dev/null; then
            echo "Aucune session '$SESSION' en cours."
            echo "Derniers journaux disponibles :"
            ls -lht ./*.log 2>/dev/null | head -5 || echo "  (aucun)"
            exit 0
        fi
        echo "--- 30 dernieres lignes ---"
        tmux capture-pane -p -t "$SESSION" | tail -30
        echo
        echo "--- GPU ---"
        nvidia-smi --query-gpu=index,utilization.gpu,memory.used \
                   --format=csv
        ;;
    stop)
        # Arret propre : on tue la session tmux, donc l'orchestrateur, donc
        # ses workers. Les shards deja ecrits restent sur le disque et seront
        # effaces au prochain lancement (voir nettoyer_shards).
        tmux kill-session -t "$SESSION" 2>/dev/null \
            && echo "Session '$SESSION' arretee." \
            || echo "Aucune session '$SESSION' a arreter."
        pkill -f "$SCRIPT" 2>/dev/null || true
        ;;
    *)
        usage
        ;;
esac
