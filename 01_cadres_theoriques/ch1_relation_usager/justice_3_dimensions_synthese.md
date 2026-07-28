# Justice organisationnelle et ses trois dimensions — synthèse de travail

> Document de contexte destiné à être importé dans un autre projet.
> État au 27 juillet 2026. Objet : cadre conceptuel retenu, sources fondatrices,
> et prompt d'annotation automatique (LLM) avec ses échelles.
> Terrain : réclamations d'usagers de l'administration (base JDMA).

---

## 1. Cadre conceptuel

### 1.1 Définition générale

La **justice** est le jugement de ce qui est **dû / équitable** selon une norme
(mérité, impartial, honnête). C'est l'exigence morale de respecter les droits de chacun.

La **justice organisationnelle** désigne la perception qu'ont les individus de l'équité
au sein d'une organisation. Elle se décompose en trois dimensions **non exclusives** :
un même énoncé peut en activer plusieurs, qui doivent être codées indépendamment.

### 1.2 Les trois dimensions

| Dimension | Objet | Question test | Formule courte |
|---|---|---|---|
| **Distributive** | Le **résultat** obtenu une fois la décision prise | « Ce que j'ai obtenu (ou qu'on m'a refusé) est-il équitable ? » | le **quoi** |
| **Procédurale** | Le **processus** de décision, indépendamment du résultat | « La décision a-t-elle été prise selon des règles justes ? » | le **comment décisionnel** |
| **Interactionnelle** | Le **traitement** reçu dans la relation | « Ai-je été traité avec respect et correctement informé sur MA situation ? » | le **comment relationnel** |

**Justice distributive.** Porte sur le fond : montant accordé/refusé, remboursement,
sanction, droit ouvert ou fermé, répartition entre catégories d'usagers. Le référent est
la comparaison entre ce que je reçois et ce qui m'est dû (ou ce que reçoivent les autres).
*Ne relèvent pas de la distributive : les délais, les lenteurs, les bugs.*

**Justice procédurale.** Porte sur la cohérence des règles d'un usager à l'autre,
l'impartialité, la possibilité de s'exprimer et d'être entendu (*voice*), l'existence d'un
recours accessible et traité, la correction des erreurs, la clarté et la prévisibilité des
étapes. Un processus peut être juste même si le résultat déplaît.
*Point tranché : l'absence de réponse, de recours ou de rendez-vous relève de la
procédurale, jamais de l'interactionnelle.*

**Justice interactionnelle.** Deux facettes :

- *interpersonnelle* — respect, politesse, dignité, empathie, absence de mépris ;
- *informationnelle* — explications et justifications adressées à la personne (pourquoi
  cette décision, quoi faire ensuite), honnêteté de la communication.

Elle **suppose une interaction humaine effective** dont on juge le ton, le respect, la
transparence ou l'effort fourni. La transparence générale des règles relève, elle, de la
procédurale : il s'agit du contact concret, pas de l'architecture du dispositif.

### 1.3 Modèle à 3 ou à 4 dimensions

Le modèle « à 3 » devient « à 4 » quand la justice interactionnelle est scindée en
**interpersonnelle** et **informationnelle** (Greenberg 1993, validé par Colquitt 2001,
aujourd'hui le standard). **Choix retenu ici : le modèle à 3 dimensions**, avec la
justice interactionnelle conservée comme dimension unique à deux facettes.

*Limite assumée* : cette fusion importe une ambiguïté réelle (Colquitt sépare les deux
précisément parce qu'elles ne se comportent pas de la même façon empiriquement). Elle se
paie par un risque de confusion accru côté annotation.

### 1.4 Frontière justice / qualité de service

Distinction structurante pour le terrain, car les deux portent sur le *processus* :

- **Justice procédurale** : évalue l'**équité** d'une procédure au regard d'une norme
  morale de ce qui est *juste* (cohérence, impartialité, voix, corrigibilité).
  Née de la relation d'**autorité** — l'usager subit une décision et ne peut pas partir.
- **Qualité de service** (SERVQUAL : fiabilité, assurance, tangibilité, empathie,
  réactivité) : évalue la **conformité** d'une prestation à une *attente*, au regard de ce
  qui est *satisfaisant*. Relation **marchande** — le client peut sortir de la relation.

Test de séparation : une procédure peut être parfaitement juste et le service médiocre
(refus motivé, impartial, contestable, mais lent et froid) ; et un service peut être
excellent et pourtant injuste (guichet rapide et aimable appliquant une règle
discriminatoire).

**Règle d'or opérationnelle** : si l'énoncé parle d'équité / de ce qui est dû → justice ;
s'il parle de performance / efficacité / ergonomie → qualité de service, donc **hors
justice** (0 partout).

*Nuance* : la frontière s'estompe avec la justice interactionnelle, dont le respect,
l'écoute et la transparence recoupent l'empathie et l'assurance de SERVQUAL. Ce ne sont pas
deux concepts étanches mais deux **lectures d'un même vécu relationnel** — l'une par une
grille morale, l'autre par une grille transactionnelle.

### 1.5 Arbitrages retenus (points de doctrine)

Ces décisions ont été prises pour lever les recouvrements et rendre le codage reproductible.

1. **Délai / lenteur** → *pas* distributif. Un délai ne devient procédural que s'il entrave
   l'accès effectif à un droit ; sinon, qualité de service (0).
2. **Silence administratif, injoignabilité, absence de recours** → **procédural**, jamais
   interactionnel (on ne peut pas être mal traité dans un échange qui n'a jamais eu lieu).
3. **Défaillance technique** (site qui plante, bug, page blanche) → hors justice (0 partout),
   *sauf* si une norme de procédure est invoquée (aucune réponse malgré relances, aucun
   recours, incohérence entre usagers, erreur non corrigée).
4. **Confort d'usage** (« simple », « intuitif », « bien déroulé ») → 0 : ce n'est pas un
   jugement de justice.
5. **Suggestion, question, étonnement** → 0, sauf contestation explicite d'un traitement injuste.
6. **Explication manquante** : adressée à *ma* situation → interactionnelle (informationnelle) ;
   opacité des *règles* en général → procédurale.
7. **Défaut = 0.** Ne pas déduire une injustice du seul caractère négatif de l'expérience.
8. Le **0 encode l'absence** (dimension non établie), *pas* un point neutre.

---

## 2. Sources

**Le champ**

- **Greenberg, J. (1987).** A taxonomy of organizational justice theories. *Academy of Management Review.* — forge le terme.
- **Greenberg, J. (1990).** Organizational justice: Yesterday, today, and tomorrow. *Journal of Management.* — panorama de référence.

**Justice distributive**

- **Adams, J. S. (1965).** Inequity in social exchange. *Advances in Experimental Social Psychology.* — théorie de l'équité (ratio contributions/rétributions). Référence centrale.
- **Homans, G. (1961)** — justice distributive dans l'échange social.
- **Deutsch, M. (1975)** — normes d'allocation : équité, égalité, besoin.

**Justice procédurale**

- **Thibaut, J. & Walker, L. (1975).** *Procedural Justice: A Psychological Analysis.* — origine juridique ; *process control* et effet **voice**.
- **Leventhal, G. S. (1980).** What should be done with equity theory? — les **six règles** : cohérence, absence de biais, exactitude, **corrigibilité**, représentativité, éthicité. **Référence-pivot pour un terrain de réclamations administratives.**

**Justice interactionnelle**

- **Bies, R. J. & Moag, J. S. (1986).** Interactional justice: Communication criteria of fairness. — isole la qualité du traitement relationnel pendant la mise en œuvre.
- **Greenberg, J. (1993).** — scission interpersonnelle / informationnelle.

**Validation du modèle et échelle de mesure**

- **Colquitt, J. A. (2001).** On the dimensionality of organizational justice: A construct validation of a measure. *Journal of Applied Psychology, 86*(3), 386–400. — teste et confirme les quatre facteurs ; fournit l'échelle la plus utilisée. **Référence d'ancrage à citer pour justifier la grille.**

**Qualité de service (frontière)**

- **Parasuraman, A., Zeithaml, V. & Berry, L. (1988).** SERVQUAL. *Journal of Retailing.*

**Terrain / application aux réclamations**

- **Baillergeau, D. & Benavent, C. (2005).** *La lettre de réclamation : une expérience de justice.* Communication au 4ᵉ Congrès International sur les Tendances du Marketing (Marketing Trends Congress), Paris. [Conference Proceedings]
  URL : http://archives.marketing-trends-congress.com/2005/Materiali/Paper/Fr/Baillergau_Benavent.pdf
  *(Analyse herméneutique d'un corpus de lettres de réclamation mobilisant les trois justices. Attention : le nom de fichier de l'URL comporte une coquille — l'orthographe correcte est « Baillergeau ».)*

**Règle de citation** : pour justifier la grille à 3/4 dimensions → **Colquitt (2001)**.
Pour justifier les *critères* de justice procédurale appliqués concrètement → **Leventhal (1980)**.

---

## 3. Annotation automatique par LLM

### 3.1 Dispositif

Notation des verbatims par modèle de langage local (Gemma, variante instruite ;
`do_sample=False`). Un score entier **par dimension**, sortie en JSON strict.
Le prompt est centralisé dans un module unique (`prompt_justice.py`) importé par le runner
multi-modèles, afin d'éviter la dérive de prompt constatée entre les versions successives.

Un prompt = **un seul appel en deux rôles** (message système + message utilisateur), et non
deux appels distincts. Convention retenue : le **système** porte le cadre stable (barème,
format de sortie) ; l'**utilisateur** porte les définitions, les exemples et le texte à
évaluer. À noter : sur un modèle de petite taille, la hiérarchie système > utilisateur est
respectée de façon lâche — barème et gabarit JSON doivent donc dire exactement la même chose
dans les deux messages.

### 3.2 Échelles testées

| Échelle | Codage | Statut |
|---|---|---|
| **Présence / valence binaire** | `0` = non établie, `-1` = injuste, `+1` = juste | **Version courante (V4 présence)** |
| Intensité 4 niveaux | `0` = non évoquée ; `-2` très injuste, `-1` plutôt injuste, `+1` plutôt juste, `+2` très juste | Versions v5.4 / v7 |
| Intensité 6 niveaux | `0` = non évoquée ; `±1` plutôt, `±2` injuste/juste, `±3` très | Variante de comparaison |

Dans **toutes** les échelles : pas de neutre. Le `0` encode l'**absence**, jamais un jugement
neutre. Si une dimension est évoquée, une direction doit obligatoirement être choisie.
Pour une valence moyenne → filtrer les `0` ; pour un taux de présence → compter les `!= 0`.

**Protocole de comparaison de granularité** (binaire vs 4 vs 6) :

- tout doit être identique sauf la ligne d'échelle — bloc de définitions au caractère près,
  mêmes exemples, même modèle, `do_sample=False` ;
- le bornage (`_clip`) doit être ajusté à l'échelle, sinon les `±3` sont silencieusement
  écrasés en `±2` et l'échelle à 6 redevient une échelle à 4 ;
- chaque cran doit être ancré par un mot, sinon les niveaux intermédiaires restent vides ;
- **le critère de « meilleur » doit être fixé avant le codage.** Comparer les échantillons
  entre eux ne mesure que la *reproductibilité*, pas l'*exactitude* — et réduire le nombre de
  catégories améliore trivialement la reproductibilité. Il faut donc un sous-échantillon
  codé à la main (κ pondéré) et/ou une corrélation aval avec l'intensité émotionnelle ;
- pour mettre les échelles en regard, prévoir une règle de repli explicite (binarisation par
  le signe) afin de calculer l'agrément sur une base commune.

*Arbitrage à garder en tête* : le binaire améliore l'agrément inter-annotateur mais appauvrit
la variable — il écrase la distinction « plutôt injuste » / « très injuste », qui porte le
signal émotionnel le plus fort. Si l'objectif est de corréler justice perçue et intensité
émotionnelle, cette perte n'est pas neutre.

### 3.3 Prompt courant (V4, échelle −1 / 0 / +1)

**Schéma de mesure** — un score entier par dimension :
`0` = dimension NON établie (ni évoquée, ni jugeable) — n'est PAS un neutre ;
`-1` = évoquée et jugée injuste ; `+1` = évoquée et jugée juste.

**Message système**

```
Tu dois coder la justice organisationnelle perçue dans une réclamation d'usager.
Pour chacune des trois dimensions — distributive, procédurale, interactionnelle —
attribue un score : 0, -1 (injuste) ou +1 (juste).
Le 0 signifie « dimension non établie », pas « expérience neutre ».

RÈGLES DE CODAGE (applique-les avant de décider) :
1. Défaut = 0. Ne mets une valence que si le texte porte un vrai JUGEMENT de
   justice/injustice sur la dimension, pas une simple description ou un récit.
2. Difficulté technique/informatique (site qui plante, page blanche, message
   d'erreur, bug, lenteur du site, déconnexions) = 0 sur les trois dimensions,
   sauf si un autre élément de justice est présent.
3. Simplicité, clarté, rapidité ou ergonomie d'un service (« simple »,
   « intuitif », « pratique », « bien déroulé », « formalités simples ») =
   confort d'usage, PAS une justice -> 0 pour cette seule raison.
4. Suggestion d'amélioration, question, étonnement, ou critique de la conception
   d'un formulaire = 0, sauf contestation explicite d'un traitement injuste.
5. Distributive = uniquement le RÉSULTAT / montant / droit obtenu ou REFUSÉ, au
   regard de ce qui est dû ou de ce qu'obtiennent d'autres usagers. Un droit nié
   ou une inégalité entre catégories d'usagers = distributive. Les délais et
   lenteurs n'en font PAS partie.
6. Procédurale vs interactionnelle : l'absence de réponse, de recours, de
   rendez-vous ou de traitement = PROCÉDURALE, jamais interactionnelle.
   L'interactionnelle exige une interaction humaine effective dont on juge le
   respect, le ton, la transparence ou l'effort fourni.
7. Ne déduis pas une injustice du seul fait que l'expérience est négative.

Réponds uniquement par un objet JSON valide, sans commentaire ni texte.
```

**Message utilisateur — bloc définitions**

```
La justice est le jugement de ce qui est conforme au droit, ce qui est équitable, intègre, vertueux. C'est l'exigence morale de respecter les droits de chacun.
La justice comporte trois dimensions non-exclusives : la justice distributive, la justice procédurale et la justice interactionnelle.

La justice distributive : jugement du résultat obtenu par rapport à ce qui est dû et de la distribution des ressources. Le résultat est-il proportionnel à celui obtenu par d'autres usagers ou catégories d'usagers ? Un droit refusé ou une inégalité de traitement entre catégories d'usagers relève de la distributive. Les délais, lenteurs et bugs n'en relèvent pas.

La justice procédurale : jugement de la procédure en amont du résultat. L'usager peut-il partager son opinion et participer ? Son avis est-il pris en compte ? La procédure entrave-t-elle l'accès à ses droits ? Existe-t-il un recours accessible, traité à temps ? Les réponses sont-elles adaptées ? La simplicité ou la rapidité perçues, comme les pannes techniques, ne sont pas des jugements procéduraux -> 0. L'absence de réponse ou de recours relève bien de la procédurale.

La justice interactionnelle : jugement de la transparence de la procédure et du respect envers l'usager. La décision est-elle justifiée et expliquée ? L'usager a-t-il reçu des excuses, des informations vraies, du respect, de la courtoisie, de l'attention, de la dignité, de l'empathie ? L'interlocuteur a-t-il fourni un effort pour résoudre le problème ? Elle suppose une interaction humaine effective : l'absence totale de réponse ou de contact relève de la procédurale, PAS de l'interactionnelle.
```

**Message utilisateur — exemples (few-shot)**

```
Exemple 1 : « Le site a planté trois fois, impossible de finaliser. »
{"distributive": 0, "procedurale": 0, "interactionnelle": 0}
Exemple 2 : « La démarche est longue et il faut fournir trop de documents. »
{"distributive": 0, "procedurale": 0, "interactionnelle": 0}
Exemple 3 : « Ma demande a été refusée, mais les critères annoncés montrent que je n'étais pas éligible. »
{"distributive": 0, "procedurale": 0, "interactionnelle": 1}
Exemple 4 : « Ma demande a été refusée alors que je remplis toutes les conditions indiquées. »
{"distributive": -1, "procedurale": 0, "interactionnelle": 0}
Exemple 5 : « Le montant versé est très inférieur au montant auquel j'ai droit. »
{"distributive": -1, "procedurale": 0, "interactionnelle": 0}
Exemple 6 : « On a refusé d'examiner les justificatifs que j'avais fournis. »
{"distributive": 0, "procedurale": -1, "interactionnelle": 0}
Exemple 7 : « Mon recours a été examiné et l'erreur a été corrigée. »
{"distributive": 0, "procedurale": 1, "interactionnelle": 0}
Exemple 8 : « La démarche a été rapide et simple. »
{"distributive": 0, "procedurale": 0, "interactionnelle": 0}
Exemple 9 : « Mon voisin, dans la même situation, a obtenu une réponse différente sans justification. »
{"distributive": 0, "procedurale": -1, "interactionnelle": -1}
Exemple 10 : « Le conseiller a été méprisant. »
{"distributive": 0, "procedurale": 0, "interactionnelle": -1}
Exemple 11 : « L'agent m'a écouté avec bienveillance et m'a expliqué précisément la décision. »
{"distributive": 0, "procedurale": 0, "interactionnelle": 1}
Exemple 12 : « On a refusé ma demande sans jamais m'expliquer pourquoi. »
{"distributive": 0, "procedurale": 0, "interactionnelle": -1}
Exemple 13 : « Le service ne répond jamais au téléphone. »
{"distributive": 0, "procedurale": -1, "interactionnelle": 0}
Exemple 14 : « Les délais d'attente sont déraisonnablement longs et m'empêchent d'accéder à mes droits. »
{"distributive": 0, "procedurale": -1, "interactionnelle": 0}
Exemple 15 (UX positive) : « Votre site est simple et intuitif, ma démarche s'est très bien déroulée. Bravo. »
{"distributive": 0, "procedurale": 0, "interactionnelle": 0}
Exemple 16 (UX positive) : « La procédure en ligne était très claire, tout s'est bien passé. »
{"distributive": 0, "procedurale": 0, "interactionnelle": 0}
Exemple 17 (suggestion) : « Il serait pratique de pouvoir modifier ma date de retour directement en ligne. »
{"distributive": 0, "procedurale": 0, "interactionnelle": 0}
Exemple 18 (étonnement/question) : « Je suis surprise de devoir déduire moi-même mes cotisations ; pourquoi n'est-ce pas automatique ? »
{"distributive": 0, "procedurale": 0, "interactionnelle": 0}
Exemple 19 (gêne légère + suggestion) : « Il est un peu compliqué de joindre le service ; il serait utile d'ajouter une prise de rendez-vous en ligne. »
{"distributive": 0, "procedurale": 0, "interactionnelle": 0}
Exemple 20 (délai qui ne bloque pas un droit) : « Les délais de versement sont trop longs : je dois avancer les frais et attendre presque un an. »
{"distributive": 0, "procedurale": 0, "interactionnelle": 0}
Exemple 21 (bug technique) : « Le site affiche une page blanche puis un message d'erreur, impossible de valider ma demande. »
{"distributive": 0, "procedurale": 0, "interactionnelle": 0}
Exemple 22 (absence de réponse = procédurale) : « Aucune nouvelle depuis deux mois, impossible de joindre qui que ce soit, aucun retour. »
{"distributive": 0, "procedurale": -1, "interactionnelle": 0}
Exemple 23 (droit refusé) : « La mairie n'a pas procédé à mon inscription sur les listes électorales : je suis privé de mon droit de vote. »
{"distributive": -1, "procedurale": -1, "interactionnelle": 0}
Exemple 24 (inégalité entre catégories d'usagers) : « Le service fonctionne pour les usagers de la capitale mais pas pour ceux de province. »
{"distributive": -1, "procedurale": 0, "interactionnelle": 0}
Exemple 25 (interaction humaine positive) : « L'équipe m'a reçu avec gentillesse et professionnalisme, avec de bonnes explications. »
{"distributive": 0, "procedurale": 0, "interactionnelle": 1}
```

**Message utilisateur — clôture**

```
Texte à évaluer :
"""{texte}"""

Réponds exactement dans ce format JSON (chaque score = 0 si non établie, sinon -1 ou +1) :
{"distributive": <score>, "procedurale": <score>, "interactionnelle": <score>}
```

### 3.4 Variante « intensité » (échelle −2 / +2, v5.4)

Barème système : `0` si non évoquée ; sinon valence signée **sans neutre** —
`-2` très injuste, `-1` plutôt injuste, `+1` plutôt juste, `+2` très juste. Jamais de `0`
pour une dimension évoquée.

Le bloc définitions de cette version ajoute explicitement la frontière justice / qualité de
service et des exemples-frontière :

```
- « Le site a planté trois fois, impossible de finaliser » → hors justice (qualité).
- « On m'a refusé sans jamais m'expliquer pourquoi » → interactionnelle et distributive.
- « Le conseiller a été méprisant » → interactionnelle (interpersonnel).
- « Dossier traité différemment de celui de mon voisin » → procedurale.
- « Montant accordé bien inférieur à mon droit » → distributive.

Règles de départage si plusieurs dimensions semblent s'appliquer :
- le FOND de ce qui est accordé/refusé → distributive ;
- la FAÇON de décider (règles, cohérence, recours) → procedurale ;
- le COMPORTEMENT des agents et l'info donnée à la personne → interactionnelle.
```

### 3.5 Points de vigilance techniques

- **Bornage** : `_clip` doit correspondre à l'échelle active (`[-1,1]`, `[-2,2]` ou `[-3,3]`).
  Un bornage trop étroit dégrade silencieusement l'échelle.
- **Blocs morts** : d'anciennes définitions de `system` réassignées plus bas subsistent dans
  certains scripts — sans effet, mais à nettoyer avant de figer une annexe méthodologique.
- **Double injection** : vérifier que le texte à évaluer n'est pas inséré deux fois (une fois
  via un placeholder non substitué dans `DEFINITIONS`, une fois via la f-string).
- **Reproductibilité** : indiquer en annexe l'identifiant exact du modèle et les paramètres de
  génération (température, seed, `do_sample`) à côté du prompt.
- **Source unique de vérité** : ne modifier le prompt qu'à un seul endroit (`prompt_justice.py`).

---

## 4. Questions encore ouvertes

1. **3 ou 4 dimensions ?** La fusion interpersonnel/informationnel est-elle justifiée par le
   cadre théorique, ou faut-il suivre Colquitt (2001) et séparer ?
2. **Granularité d'échelle.** Binaire vs 4 vs 6 : à trancher empiriquement, contre un ground
   truth humain, pas par comparaison des sorties entre elles.
3. **Préjudice réalisé vs anticipé.** Le préjudice seulement redouté compte-t-il en
   distributif ? La règle doit être explicite et constante.
4. **Codage unique ou multiple.** Une dimension dominante par verbatim, ou codage multiple ?
   Le codage multiple capture les cas mixtes mais complique l'analyse aval.
5. **Position de l'usager.** Client (peut partir, comparer) ou administré (subit une décision
   d'autorité) : cette réponse détermine laquelle des grilles justice / qualité de service
   est la plus pertinente — et s'il en faut deux.
