# Accidents aériens : ce que raconte un siècle de données

[![Tests](https://github.com/blakro/planes_crashes/actions/workflows/tests.yml/badge.svg)](https://github.com/blakro/planes_crashes/actions/workflows/tests.yml)

Un projet de science des données de bout en bout, construit sur le registre
historique **réel** des accidents d'avion depuis 1908. Il répond à deux
questions : *qu'est-ce que ces données nous apprennent sur la survie en cas
d'accident ?* et *peut-on prédire, avant de connaître l'issue, si un accident
laissera des survivants ?*

> **Ce dépôt s'adresse aussi aux non-spécialistes.** Chaque terme technique est
> expliqué au moment où il apparaît. Si vous ne connaissez rien au *machine
> learning*, commencez par la section « Comprendre en 5 minutes ».

---

## Les données : réelles, vérifiables, jamais inventées

**Règle absolue du projet : aucune donnée synthétique, simulée ou générée.**
Tout vient d'un registre historique réel.

| | |
|---|---|
| **Jeu de données** | *Airplane Crashes and Fatalities Since 1908* |
| **Source Kaggle** | [`saurograndi/airplane-crashes-since-1908`](https://www.kaggle.com/datasets/saurograndi/airplane-crashes-since-1908) |
| **Registre d'origine** | Aviation Safety Network / *PlaneCrashInfo* |
| **Volume** | 5 268 accidents bruts → 5 244 exploitables |
| **Période** | 17 septembre 1908 → 8 juin 2009 |
| **Traçabilité** | `data/metadata/download_manifest.json` (empreinte SHA-256, URL, horodatage) |

Le script `src/download_data.py` essaie d'abord l'outil officiel Kaggle. Sans
identifiants configurés, il bascule sur des copies publiques du **même** fichier
CSV — mais il **vérifie la structure et le nombre de lignes avant d'accepter**.
Un fichier tronqué, une page d'erreur HTML ou un fichier de forme différente est
refusé, et le programme s'arrête plutôt que de continuer avec des données
douteuses. L'empreinte SHA-256 enregistrée permet à n'importe qui de vérifier
qu'il travaille sur exactement le même fichier.

---

## Comprendre en 5 minutes

### La question posée au modèle

> Sachant qu'un accident a eu lieu, va-t-il faire **zéro survivant** ?

Le modèle regarde uniquement ce qu'on sait **avant** de connaître l'issue :
quand le vol a eu lieu, quelle compagnie, quel type d'avion, combien de
personnes à bord, où. Il en tire une probabilité entre 0 et 1.

### Le piège à éviter absolument

Le modèle est entraîné **uniquement sur des accidents**. Il estime la
**gravité sachant qu'un accident a eu lieu** — jamais la probabilité qu'un
accident se produise.

Une probabilité basse signifie « si cet avion s'écrase, il y aura probablement
des survivants ». Elle ne signifie **pas** « ce vol est sûr ». Confondre les
deux, c'est le contresens le plus facile à faire avec ces données, et c'est
pourquoi la mise en garde est répétée dans les trois documents du dépôt.

### Le vocabulaire, en une ligne chacun

| Terme | Ce que ça veut dire ici |
|---|---|
| **Variable** (ou *feature*) | Une information donnée au modèle : le nombre de personnes à bord, l'année, la compagnie… |
| **Cible** (ou *target*) | Ce qu'on cherche à prédire : ici, « zéro survivant » (oui/non) |
| **Jeu d'entraînement** | Les données sur lesquelles le modèle apprend (ici : 1908–1996) |
| **Jeu de test** | Des données qu'il n'a **jamais vues**, gardées de côté pour le juger honnêtement (ici : 1997–2009) |
| **ROC-AUC** | Note de 0,5 (aussi bon que le hasard) à 1 (parfait). Mesure la capacité à classer les cas graves avant les cas légers. **Notre modèle : 0,713** |
| **Fuite de données** (*data leakage*) | Quand le modèle a accès, sans qu'on s'en rende compte, à une information qui révèle la réponse. C'est le principal risque de ce projet — voir plus bas |
| **Benchmark** | Un modèle simple servant de point de comparaison. Si le modèle compliqué ne le bat pas, il ne sert à rien |
| **SHAP** | Une méthode qui explique, pour chaque prédiction, quelles variables l'ont poussée vers le haut ou vers le bas |

---

## Les résultats, tels quels

Ce projet rapporte ce qu'il a trouvé, y compris quand c'est décevant.

### 1. Le modèle sophistiqué ne bat pas le modèle simple

| | XGBoost (avancé) | Régression logistique (simple) |
|---|---|---|
| ROC-AUC sur données jamais vues | 0,713 | 0,708 |
| Qualité des probabilités (score de Brier, plus bas = mieux) | 0,2072 | **0,2066** |
| Justesse à son propre seuil | 0,646 | **0,683** |
| Accidents graves manqués | 201 | **126** |

L'écart de 0,005 est plus petit que la marge d'erreur, et il s'inverse en
validation croisée, où le modèle simple arrive **premier**. La recommandation du
dossier de validation est donc de **déployer la régression logistique** : mêmes
performances, probabilités mieux calibrées, et un modèle qu'on peut expliquer
ligne par ligne au lieu de 400 arbres de décision.

### 2. Le modèle ne sait bien juger qu'aux extrêmes

| Personnes à bord | Justesse du modèle |
|---|---|
| 1 à 2 | 0,879 |
| 3 à 9 | 0,696 |
| 10 à 19 | 0,554 |
| **20 à 49** | **0,476 — moins bien qu'un tirage à pile ou face** |
| 100 et plus | 0,61 |

Le modèle prédit « aucun survivant » pour **tous** les accidents de 1 à 2
personnes, et pour **aucun** de 100 personnes et plus. Autrement dit, il a
surtout appris la taille de l'avion. Entre les deux — la tranche où se situe
l'essentiel du trafic commercial — il n'apporte quasiment rien.

### 3. Ses pires erreurs sont les accidents les plus connus

Les cas où le modèle s'est trompé avec le plus d'assurance :

| Accident | À bord | Morts | Probabilité prédite |
|---|---|---|---|
| Alaska Airlines 261 (2000) | 88 | 88 | 0,159 |
| Swissair 111 (1998) | 229 | 229 | 0,175 |
| Colgan Air 3407 (2009) | 49 | 49 | 0,200 |

Respectivement : une rupture de vis de commande de profondeur, un incendie en
vol, un décrochage à l'approche. Trois défaillances **sans issue survivable,
quelle que soit la taille de l'avion**. Le modèle ne voit que des indicateurs
d'exposition (nombre de passagers, type d'exploitant, époque, région) et n'a
aucune information sur le mode de défaillance — parce que celui-ci n'est connu
qu'après l'enquête. C'est sa limite de fond, et aucun réglage ne la corrigera.

---

## Comment on empêche la triche (fuite de données)

C'est le point le plus important du projet sur le plan méthodologique.

**Le problème.** Dans ce jeu de données, la plupart des colonnes décrivent
l'**après-accident**, pas le vol. Si on les donne au modèle, il obtient des
scores flatteurs — mais il ne prédit rien, il recopie la réponse.

Quatre garde-fous, chacun vérifié par des tests automatiques :

**1. Les colonnes de résultat sont interdites par leur nom.**
`fatalities` (nombre de morts), `ground`, `survivors`, `fatality_rate` sont
listées dans `config.LEAKY_OUTCOME_COLUMNS`. La fonction `assert_no_leakage()`
lève une erreur si l'une d'elles atteint le modèle.

**2. Le récit d'enquête est mis en quarantaine.**
La colonne `Summary` est rédigée par les enquêteurs **après** l'accident et
mentionne régulièrement le bilan (« les 248 personnes à bord ont péri »). Les
16 variables qui en dérivent portent le préfixe `nar_` et sont exclues du
modèle.

Mais on ne s'est pas contenté de les exclure : on a **mesuré ce que ça coûte**.
Le modèle a été réentraîné **avec** ces variables, et l'écart chiffré :

| Configuration | ROC-AUC |
|---|---|
| Variables de production | 0,7132 |
| Avec les 16 variables du récit | 0,7394 |
| **Gain volontairement abandonné** | **+0,0261** |

Ces 2,6 points sont réels et refusés en connaissance de cause : le récit
n'existe pas au moment où le modèle devrait prédire, et il contient
partiellement la réponse. Documenter le chiffre transforme « on a exclu par
prudence » en une décision justifiée et vérifiable.

**3. Rien n'est calculé sur l'ensemble des données.**
Toutes les fonctions de `src/features.py` travaillent **ligne par ligne**.
Tout ce qui doit être « appris » (vocabulaires, valeurs de remplacement des
données manquantes, mise à l'échelle) est appris à l'intérieur du pipeline,
donc uniquement sur les données d'entraînement.

**4. La séparation est chronologique.**
Entraînement sur 1908–1996, test sur 1997–2009. Le modèle apprend sur le passé
et est jugé sur l'avenir, comme il le serait en production. Une fonction vérifie
que les deux périodes ne se chevauchent jamais.

---

## Quatre défauts trouvés et corrigés en cours de route

Ce ne sont pas des anecdotes : ce sont les erreurs que la démarche de
validation a permis d'attraper.

**Un seuil de décision absurde.** Le seuil était d'abord choisi pour maximiser
le score F1. Résultat : le modèle prédisait « aucun survivant » pour
pratiquement tout (rappel 0,97, mais justesse équilibrée 0,53 — le niveau du
hasard). Le F1 ignore les vrais négatifs, et avec 67 % de cas positifs il est
maximal quand on répond toujours « oui ». Remplacé par l'indice J de Youden, qui
traite les deux classes de façon symétrique. Les deux seuils restent calculés et
publiés, pour que la comparaison soit vérifiable.

**Des résultats non reproductibles.** `sort_values` de pandas utilise par défaut
un tri **non stable** : les accidents partageant la même date sortaient dans un
ordre différent à chaque exécution. Les données étaient identiques, l'ordre non —
ce qui décalait la découpe en blocs de validation croisée et faisait bouger tous
les scores à la troisième décimale, assez pour changer le modèle désigné
« champion ». Corrigé par un tri stable, protégé par un test. L'entraînement
redonne maintenant les mêmes scores à chaque fois.

**Un test de fuite qui se trompait de cible.** La variable `operator`
(compagnie) affichait 0,906 de ROC-AUC en solo — un niveau qui signale
normalement une fuite. En réalité, avec 2 474 compagnies pour 5 244 accidents,
la plupart n'apparaissent qu'une ou deux fois : l'encodage **mémorisait** la
réponse. Mesurée correctement (hors bloc de validation), la variable ne vaut que
0,554. C'est le test qui était faux, pas la variable — et c'est aussi ce qui
justifie de regrouper les compagnies rares dans le modèle.

**Un « champion » qui dépendait de la version d'une bibliothèque.** Les versions
n'étaient pas figées. Avec XGBoost 3.4.1 ou 3.5.0, le score de XGBoost en
validation croisée passe de 0,7091 à 0,7076 ou 0,7073, sous la forêt aléatoire
(0,7087), qui devient alors « champion ». Les cinq autres modèles ne bougent pas
d'un chiffre. `requirements.txt` fixe désormais les versions exactes. La
recommandation, elle, ne change pas : ces écarts sont trop petits pour départager
deux modèles.

---

## Ce qu'il y a dans le dépôt

```
data/
  raw/          le CSV Kaggle exactement tel que téléchargé (jamais modifié)
  processed/    données nettoyées, variables construites, jeux train/test
  metadata/     traçabilité du téléchargement + rapport de qualité des données
src/
  config.py            chemins, cible, protocole de découpe, liste de quarantaine
  download_data.py     téléchargement + vérification + empreinte SHA-256
  data_processing.py   nettoyage, dates, heures, résolution géographique
  features.py          construction des variables + garde-fous anti-fuite
  train.py             découpe, validation croisée, simple vs avancé
  evaluate.py          performances, erreurs, SHAP, test de fuite, dérive
  check_reproducibility.py  compare un nouveau calcul aux données et résultats publiés
docs/
  EXECUTIVE_REPORT.md          pour un comité de direction
  MODEL_VALIDATION_DOSSIER.md  pour une équipe d'audit / validation
reports/
  figures/      courbes ROC/PR, calibration, matrices de confusion, SHAP
  metrics/      tous les résultats en JSON — la source des tableaux des documents
tests/          157 tests automatiques, dont une série dédiée aux fuites et une
                qui compare les tableaux des documents aux résultats
```

---

## Faire tourner le projet

Avec Python 3.12 :

```bash
pip install -r requirements.txt

python -m src.download_data      # télécharge et vérifie les données réelles
python -m src.data_processing    # nettoie et construit la cible
python -m src.features           # construit les variables
python -m src.train              # découpe, règle et compare les modèles
python -m src.evaluate           # performances, SHAP, audit de fuite, dérive

pytest tests/ -v
```

Ou simplement `make all` pour tout enchaîner (**environ 3 minutes**), et
`make test` pour la suite de tests.

Chaque étape écrit ses résultats sur disque et peut être relancée seule.
`python -m src.download_data --force` retélécharge le fichier brut.

Les modèles entraînés (`reports/models/`) **ne sont pas versionnés** : `make
train` les régénère à l'identique. Ce sont les fichiers JSON et les figures de
`reports/` qui font foi. Les tableaux de ce README et des deux documents leur
sont comparés automatiquement, case par case (`tests/test_documents.py`).

---

## Les deux documents

| Document | Pour qui | Contenu |
|---|---|---|
| [`docs/EXECUTIVE_REPORT.md`](docs/EXECUTIVE_REPORT.md) | Comité de direction | Ce que révèle un siècle de données : survie par décennie, phases de vol, constructeurs, causes, et 6 recommandations |
| [`docs/MODEL_VALIDATION_DOSSIER.md`](docs/MODEL_VALIDATION_DOSSIER.md) | Validation / audit | Origine des données, justification de chaque choix méthodologique, performances, SHAP, plan de surveillance, avis de validation |

Quelques enseignements du rapport exécutif, tirés des données réelles :

- **La survie a beaucoup progressé, puis a stagné.** Un occupant sur cinq
  survivait à un accident dans les années 1930, un sur trois dans les années
  1990 — puis retour à 31 % dans les années 2000.
- **La proportion d'accidents sans aucun survivant n'a jamais bougé** : entre
  63,9 % et 69,1 % depuis les années 1940. On a rendu les accidents survivables plus
  survivables, pas transformé les accidents non survivables.
- **La croisière tue, l'atterrissage épargne.** Les accidents en croisière sont
  les plus rares et les plus meurtriers (86,4 % de morts) ; ceux à l'atterrissage
  sont fréquents et laissent la moitié des occupants en vie.
- **Les classements par constructeur sont trompeurs** : ils classent en réalité
  les avionneurs par taille d'appareil produit.

---

## Limites à connaître

- **Pas de dénominateur d'exposition.** Le registre recense des accidents, pas
  des vols. Sans nombre de décollages ni d'heures de vol, on ne peut mesurer
  aucun **risque** — seulement une **gravité**. C'est la limite la plus
  importante du projet.
- **Couverture inégale.** Les accidents anciens et militaires sont sous-recensés
  et biaisés vers les cas graves ; les petits accidents d'aviation générale sont
  sous-déclarés sur toute la période.
- **Le registre s'arrête en juin 2009.** Rien de ce qui a changé depuis dans la
  sécurité aérienne n'y figure.
- **Un double comptage dans la source.** Le bilan au sol du 11 septembre 2001
  (2 750 victimes) est attribué à *chacun* des deux avions : un tiers du total
  centenaire (8 361) est donc compté deux fois. Signalé et documenté plutôt que
  corrigé en silence, pour ne pas altérer le fichier source.

---

## Reproductibilité

Avec les versions de `requirements.txt`, tout refaire depuis le fichier brut
redonne les mêmes données et les mêmes résultats. Seule la seizième décimale de
certains logarithmes change d'un processeur à l'autre, sans effet sur les
résultats. Pour le vérifier :

```bash
make all
python -m src.check_reproducibility
```

GitHub Actions fait ce calcul complet à chaque modification. À partir de
l'empreinte SHA-256 du manifeste, n'importe quel auditeur peut le refaire aussi.
