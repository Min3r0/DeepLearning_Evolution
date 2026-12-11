---
title: Écosystème - Étape 5 - Mémoire et saisons
aliases: [Étape 5 écosystème, Mémoire et saisons, eco5, RNN écosystème, GRU LSTM écosystème]
tags: [projet, ecosysteme, rnn, gru, lstm, memoire, pomdp, apprentissage-par-renforcement, ppo, pytorch]
type: projet-etape
projet: "[Projet Écosystème - MOC](projet-ecosysteme-moc.md)"
créé: 2026-12-11
statut: terminé
---

# 🌙 Étape 5 — Mémoire et saisons (réseaux récurrents GRU / LSTM)

> [!NOTE]
> **En une phrase**
> Le monde change avec le temps : l'**oasis** où poussent les graines se déplace à chaque **saison**, et la **nuit** la proie ne voit plus les graines. Une proie **sans mémoire** oublie où elles étaient dès que la lumière s'éteint ; une proie dotée d'un **[réseau récurrent](rnn.md)** peut s'en souvenir. Avec le même PPO que l'[étape 3](etape3-renforcement.md), le **[LSTM](lstm.md)** mange **10,3 graines** par épisode contre **8,0** sans mémoire, et lui effacer la mémoire au crépuscule lui en fait perdre **2,3**. Le **GRU**, lui, n'a pas appris à se servir de la sienne.

**Projet :** [Projet Écosystème - MOC](projet-ecosysteme-moc.md) · **Étape précédente :** [Écosystème - Étape 4 - Vision par pixels](etape4-vision.md) · **Concepts :** [RNN](rnn.md), [LSTM](lstm.md), [Apprentissage par renforcement](apprentissage-renforcement.md), [Perceptron multicouche (MLP)](perceptron-multicouche-mlp.md), [Rétropropagation](retropropagation.md)
**Code :** [`projet_ecosysteme/etape5_memoire/`](../projet_ecosysteme/etape5_memoire) (PR #14)

![eco5_visualiseur](assets/eco5_visualiseur.png)
*Le visualiseur, la nuit (fond sombre) : l'agent LSTM reste dans l'oasis (cercle vert) alors qu'il ne voit plus les graines (en vert sombre : ce qu'elle ne voit pas). À droite : la frise jour / nuit / saisons, les 64 neurones de la mémoire $h$ et la probabilité π(a | passé) des 6 actions. Touche M : effacer la mémoire.*

---

## 1. Ce qui change par rapport aux étapes 3 et 4

Jusqu'ici, tout ce qu'il fallait pour bien agir était **visible à l'instant présent** : une graine en vue, un prédateur en vue. Un réseau sans mémoire suffisait : $a_t = f(o_t)$. Pour qu'une mémoire serve, il faut un monde **partiellement observable** (un *POMDP*) : ce que l'on voit maintenant ne suffit plus, il faut aussi ce que l'on a vu avant.

| | Étape 3 | Étape 5 |
|---|---|---|
| Graines | 40, partout, elles repoussent au hasard | 12 dans une **oasis** (rayon 110) + 4 sauvages ; l'oasis **change de place** tous les 250 pas |
| Lumière | toujours le jour | cycle de 100 pas : **60 de jour, 40 de nuit** ; la nuit, le canal « graine » des capteurs est éteint |
| Ce que reçoit la proie | 28 capteurs | les mêmes 28 capteurs + la **lumière** (29 entrées) ; jamais la position de l'oasis |
| Cerveau | MLP | MLP, MLP à fenêtre, **GRU**, **LSTM**, oracle |
| Algorithme | PPO | **PPO récurrent** : séquences de 64 pas, rétropropagation dans le temps |
| Prédateurs, actions, récompenses | | **identiques** (graine 42) |
| Test | 50 épisodes | **200** épisodes (les écarts sont d'environ 1 à 2 graines) |

> [!NOTE]
> **Réutiliser l'étape 3, encore**
> Le monde de l'étape 5 hérite de `Mondes` (étape 3). Pour cela, on a ajouté à `Mondes` deux **points d'extension** : `placer_graines(idx)` (où poussent les graines au début) et `repousser(b, s)` (où repousse une graine mangée). Par défaut, ils font exactement ce que faisait l'étape 3 : l'agent PPO de l'étape 3 refait **14,64** graines, épisode par épisode identiques à `evaluation.csv`. `MondesSaisons` les redéfinit pour faire pousser les graines dans l'oasis. La GAE (`avantages_gae`) est elle aussi reprise telle quelle.

---

## 2. Le monde à saisons et à nuits (`saisons.py`)

![eco5_monde](assets/eco5_monde.png)
*De gauche à droite : le jour, la proie voit les graines de l'oasis ; la nuit, elles sont invisibles (en pâle : ce qu'elle ne voit pas) ; au changement de saison, les graines fanent et l'oasis fleurit ailleurs. En bas : la frise d'un épisode de 1 000 pas.*

| Élément | Valeur | Pourquoi |
|---|---|---|
| Saison | 250 pas (4 par épisode) | assez long pour trouver l'oasis et en profiter |
| Nouvelle oasis | tirée au hasard, à ≥ 250 unités de la précédente et ≥ 140 des murs | il faut vraiment **chercher** à chaque saison |
| Graines | 12 dans l'oasis, qui y repoussent ; 4 « sauvages » ailleurs | quitter l'oasis coûte cher |
| Nuit | les 40 derniers pas de chaque cycle de 100 | 40 pas : un souvenir à garder **dans** la fenêtre de rétropropagation (64) |
| La nuit | canal « graine » des 9 rayons mis à 0 ; rochers, murs, prédateurs restent visibles | seule l'information utile disparaît |
| Lumière | 1 le jour, 0 la nuit | la proie sait qu'il fait nuit (sinon « pas de graine en vue » serait ambigu) |

> [!NOTE]
> **Que peut faire une mémoire ici ?**
> 1. **La nuit** : continuer vers les graines vues au crépuscule et **rester dans l'oasis** au lieu d'errer. Les graines repoussent la nuit aussi : une proie qui reste dans l'oasis en croise davantage.
> 2. **Au matin** : repartir directement vers l'oasis au lieu de la rechercher.
> 3. **Au changement de saison** : comprendre que l'oasis a fané et partir chercher ailleurs.

---

## 3. Les cerveaux (`reseaux_memoire.py`, `saisons.py`)

```mermaid
flowchart LR
    O["Observation o_t<br/>29 nombres"] --> E["Dense 29 → 64<br/>tanh : x_t"]
    E --> G["Cellule GRU ou LSTM<br/>64 neurones : h_t"]
    H["h_{t-1}<br/>(mémoire)"] --> G
    G -->|h_t, au pas suivant| H
    E --> CAT["[x_t, h_t]<br/>128 nombres"]
    G --> CAT
    CAT --> A["Acteur<br/>6 logits → π(a | passé)"]
    CAT --> V["Critique<br/>V(passé)"]
```

| Agent | Mémoire | Poids | Rôle |
|---|---|---|---|
| MLP sans mémoire | aucune | 12 615 | référence : le PPO de l'étape 3 réentraîné dans ce monde |
| MLP fenêtre 4 pas | les 4 dernières observations (116 entrées) | 23 751 | **témoin** : une mémoire courte et fixe suffit-elle ? |
| **GRU** | état $h$ de 64 | 27 783 | mémoire apprise, 2 portes ([RNN](rnn.md) § 4) |
| **LSTM** | états $h$ et $c$ de 64 | 36 103 | mémoire apprise, 3 portes et une cellule ([LSTM](lstm.md)) |
| Oracle | inutile : il **voit les graines la nuit** | 12 615 | **plafond** : ce qu'on gagnerait à tout savoir |

- **Raccourci $[x_t, h_t]$** : l'acteur et le critique reçoivent à la fois le présent encodé et la mémoire. Sans ce raccourci (essai pilote), tout passait par la cellule récurrente et l'agent apprenait moins vite que le MLP, même le jour où il n'a besoin d'aucune mémoire.
- **Remise à zéro** : $h$ est remis à 0 au début de chaque épisode (masque `debut`) ; la proie n'a aucun souvenir du monde précédent.
- **LSTM** : l'état $(h, c)$ est rangé dans un seul tenseur de 128 nombres, pour que la boucle de PPO traite les deux cellules de la même façon.
- Initialisation de l'acteur quasi nulle, comme aux étapes 3 et 4 : politique de départ uniforme.

---

## 4. PPO récurrent (`ppo_memoire.py`)

Le PPO de l'étape 3 mélange les transitions au hasard pour former ses mini-lots. Avec une mémoire, c'est impossible : $h_t$ dépend de toutes les observations précédentes. On découpe donc chaque collecte en **séquences** :

1. **Collecte** (16 mondes × 128 pas) : on avance le réseau pas à pas en gardant $h$, et on **stocke l'état caché** au début de chaque séquence de 64 pas.
2. **Avantages** : la GAE de l'étape 3, inchangée. Un épisode coupé par la limite de 1 000 pas est « prolongé » par la valeur estimée (*bootstrap*).
3. **Mise à jour** : on rejoue chaque séquence de 64 pas à partir de l'état stocké (`derouler`), avec remise à zéro là où un épisode commence, et le gradient remonte **64 pas en arrière** (BPTT tronquée, [RNN](rnn.md) § 3.2). Mini-lots de 8 séquences (512 transitions), 4 époques.

Mêmes hyperparamètres qu'à l'étape 3 (γ = 0,99, λ = 0,95, clip 0,2, entropie 0,01, Adam 3·10⁻⁴, norme du gradient 0,5), mais **5 M de pas** au lieu de 2 M et une graine 42 pour tous.

| Agent | Durée d'entraînement (1 cœur CPU) |
|---|---|
| MLP · fenêtre · oracle | 14 à 15 min |
| GRU | 30 min |
| LSTM | 32 min |

*Les cinq entraînements tournaient en parallèle, un cœur chacun.*

---

## 5. Avant ce monde : deux essais qui ont échoué

> [!CAUTION]
> **Essai 1 — deux oasis A et B en alternance (3 M de pas)**
> L'oasis alternait entre deux sites A et B tous les 200 pas (écart ≥ 450). Idée : une proie avec mémoire retient où était A et y retourne à la saison 3. La proie recevait aussi un GPS et une boussole ; l'oracle, le vecteur vers l'oasis dans le repère du monde.
> **Résultats (50 épisodes)** : MLP **16,7** · fenêtre 13,8 · LSTM 14,7 (amnésique 15,3) · GRU 10,3 (amnésique 11,9) · oracle 9,0.
> **Diagnostic** : le MLP **attendait sur place** dans l'oasis A pendant la saison B (réserve d'énergie suffisante) : sa position servait de mémoire. Effacer la mémoire des réseaux récurrents ne les dégradait pas. Et l'oracle n'a pas appris à tourner un vecteur exprimé dans le repère du monde.

> [!CAUTION]
> **Essai 2 — oasis plus proches, oracle égocentrique (2 M de pas)**
> Oasis à 250–450 l'une de l'autre, vecteur de l'oracle exprimé dans le repère de la proie.
> **Résultats** : MLP 13,5 · oracle **29,6** · GRU 8 à 11, pas mieux que le MLP.
> **Diagnostic** : se souvenir de A pour la saison 3 demande de relier une information à son usage **200 à 400 pas plus tard**. La BPTT était tronquée à 32 pas : le gradient ne relie jamais le moment où l'on mémorise à celui où l'on s'en sert, et le réseau n'a aucune raison d'apprendre à retenir.

> [!TIP]
> **La leçon**
> Une mémoire n'est apprise que si **le souvenir sert dans la fenêtre de rétropropagation**. D'où le monde final : la nuit (40 pas) tient dans des séquences de 64. Un pilote à 2 M de pas sans raccourci $[x, h]$ donnait encore MLP 8,0 · GRU 9,6 · LSTM 8,4 · oracle 14,3 : on a ajouté le raccourci et porté le budget à 5 M de pas.

---

## 6. Résultats

Mêmes **200 épisodes de test** pour tous (mondes tirés avec la graine 1 000), action la plus probable (`evaluation_memoire.py`) :

| Méthode | Graines / épisode | dont jour | dont nuit | Nuits passées dans l'oasis | Mangée | Morte de faim | Survit 1 000 pas |
|---|---|---|---|---|---|---|---|
| Hasard | 0,3 | 0,2 | 0,1 | 3 % | 14 % | 84 % | 2 % |
| PPO étape 3, tel quel | 5,2 | 4,1 | 1,1 | 10 % | 24 % | 56 % | 20 % |
| PPO étape 3, s'il voyait la nuit | 10,1 | 6,1 | 4,0 | 13 % | 26 % | 44 % | 30 % |
| PPO sans mémoire (MLP) | 8,0 | 6,2 | 1,7 | 12 % | 20 % | 48 % | 32 % |
| PPO fenêtre 4 pas | 8,9 | 7,1 | 1,8 | 13 % | 38 % | 30 % | 32 % |
| PPO mémoire GRU | 9,0 | 7,2 | 1,8 | 15 % | 14 % | 47 % | 40 % |
| GRU amnésique | 9,1 | 7,5 | 1,6 | 14 % | 18 % | 42 % | 40 % |
| **PPO mémoire LSTM** | **10,3** | **8,8** | 1,5 | 15 % | 14 % | 44 % | **43 %** |
| LSTM amnésique | 8,0 | 7,1 | 0,9 | 13 % | 10 % | 50 % | 40 % |
| PPO oracle (voit la nuit) | 13,9 | 8,3 | 5,6 | 17 % | 35 % | 32 % | 33 % |

*« Amnésique » : le même réseau entraîné, dont on remet la mémoire à zéro au crépuscule de chaque jour (pas 60 du cycle). « Nuits passées dans l'oasis » : part des pas de nuit où la proie est dans l'oasis de la saison.*

![eco5_comparaison](assets/eco5_comparaison.png)

![eco5_apprentissage](assets/eco5_apprentissage.png)
*Graines par épisode pendant l'entraînement (moyenne glissante sur 200 épisodes, avec le tirage aléatoire de PPO). L'oracle décolle tout de suite ; les quatre autres plafonnent entre 7 et 10, avec de fortes oscillations. Le LSTM démarre le plus lentement.*

### 6.1 Statistiques appariées
Tous les agents jouent les **mêmes 200 mondes** : on compare épisode par épisode, ce qui retire la part de hasard due au monde (moyenne de la différence ± erreur type) :

| Comparaison | Total | Jour | Nuit | Lecture |
|---|---|---|---|---|
| LSTM − MLP | **+2,4 ± 0,8** | +2,6 ± 0,7 | −0,2 ± 0,2 | le LSTM fait mieux dans 103 épisodes, moins bien dans 63 |
| LSTM − LSTM amnésique | **+2,3 ± 0,7** | +1,7 ± 0,6 | **+0,6 ± 0,15** | **la mémoire sert**, surtout le lendemain |
| LSTM − fenêtre | +1,4 ± 0,8 | | | |
| GRU − MLP | +1,1 ± 0,8 | | | à peine significatif |
| GRU − GRU amnésique | 0,0 ± 0,7 | | | **la mémoire du GRU ne sert pas** |
| fenêtre − MLP | +0,9 ± 0,8 | | | |
| oracle − MLP | +6,0 ± 1,0 | | +3,9 ± 0,4 | ce qu'il reste à gagner la nuit |

### 6.2 Lecture
1. **Le LSTM se sert de sa mémoire.** Lui effacer $h$ et $c$ au crépuscule coûte 2,3 graines (environ 3 erreurs-types). Le gain est surtout **le jour** (+1,7) : avec ses souvenirs de la veille, il repart vers l'oasis plus vite au matin ; la nuit, il gagne 0,6 graine.
2. **Le GRU n'a pas appris à s'en servir.** L'amnésie ne change rien (9,1 contre 9,0). Il a une mémoire, et la sonde (§ 6.4) montre qu'elle contient de l'information sur l'oasis, mais sa politique ne l'utilise pas. Avec un seul entraînement par réseau, on ne peut pas dire si c'est le GRU ou ce tirage qui est en cause.
3. **Une fenêtre courte ne suffit pas.** Voir les 4 dernières observations aide un peu (+0,9) mais ne couvre pas une nuit de 40 pas. Ce témoin est aussi mangé deux fois plus souvent (38 %).
4. **La nuit reste presque inexploitée.** L'oracle mange 5,6 graines la nuit, les agents à mémoire 1,5 à 1,8. Ils restent à peine plus dans l'oasis la nuit (15 % contre 12 %).
5. **L'agent de l'étape 3, sans réentraînement**, fait 5,2 ; mais s'il voyait la nuit, il ferait 10,1, mieux que le MLP réentraîné. Le monde à saisons n'est pas plus dur à parcourir : c'est bien la nuit qui fait la différence.

### 6.3 Au fil du cycle jour-nuit
![eco5_cycle](assets/eco5_cycle.png)
*À gauche : graines mangées à chaque pas du cycle (fond bleu : nuit). Tous s'effondrent à la tombée de la nuit, sauf l'oracle. Le LSTM (vert) mange plus que les autres le matin et dans la matinée (pas 0 à 40) ; amnésique (pointillés), il retombe au niveau du MLP. À droite : part des proies dans l'oasis. Le saut au pas 50 vient du changement de saison (pas 250, 500, 750). La nuit, les agents à mémoire quittent l'oasis moins vite que le MLP.*

![eco5_trajectoires](assets/eco5_trajectoires.png)
*Un même épisode de test, saison 2 : le LSTM (à gauche) trouve l'oasis et y tourne la nuit (bleu foncé) ; le MLP (à droite) reste coincé loin de l'oasis toute la saison.*

### 6.4 Que contient la mémoire ? (sonde linéaire)
On enregistre $h$ sur 100 épisodes (graine 2 000) et l'on entraîne une **régression linéaire** (ridge) à retrouver, à partir des 64 neurones, la distance à l'oasis et sa direction par rapport au cap. Si une régression linéaire y arrive sur des épisodes qu'elle n'a pas vus, l'information est « lisible » dans la mémoire. Pour le MLP, on sonde sa couche cachée.

| R² de la sonde (épisodes de test) | LSTM | GRU | MLP |
|---|---|---|---|
| Distance à l'oasis, le jour | 0,40 | 0,51 | 0,33 |
| Distance à l'oasis, **la nuit** | 0,32 | **0,41** | **0,04** |
| Direction de l'oasis | ≈ 0 | ≈ 0 | ≈ 0 |

![eco5_sonde](assets/eco5_sonde.png)
*À la tombée de la nuit (pas 60), le MLP perd d'un coup toute information sur l'oasis : il ne la voit plus. Les deux réseaux récurrents la gardent pendant toute la nuit, en s'estompant lentement.*

- La mémoire **contient** bien l'information. Le GRU en contient même davantage que le LSTM… sans s'en servir : contenir et utiliser sont deux choses différentes.
- La direction n'est codée linéairement par personne : soit elle est codée de façon non linéaire, soit les agents ne la retiennent pas (ce qui expliquerait qu'ils exploitent si peu la nuit).

### 6.5 Courbes internes (dernière mise à jour)
| | MLP | fenêtre | GRU | LSTM | oracle |
|---|---|---|---|---|---|
| Entropie de la politique | 1,35 | 1,03 | 1,37 | 1,24 | 1,01 |
| Perte du critique | 0,43 | 0,34 | 0,19 | 0,33 | 1,51 |
| Fraction des ratios clippés | 10 % | 4 % | 2 % | 2 % | 1 % |

L'entropie reste bien plus haute qu'aux étapes 3 et 4 (≈ 0,5) : sans voir les graines une grande partie du temps, les agents restent hésitants.

---

## 7. Décisions (journal)

- **Nuits plutôt que souvenirs d'une saison à l'autre** : après les essais 1 et 2 (§ 5), un souvenir utile **dans les 64 pas** que couvre la BPTT.
- **Éteindre seulement le canal « graine »** la nuit : les prédateurs restent visibles, sinon la nuit aurait aussi été un test de fuite à l'aveugle et l'on n'aurait plus su ce que mesure la mémoire.
- **Une entrée « lumière »** : sans elle, « aucune graine en vue » serait ambigu (nuit, ou oasis vide ?).
- **Oasis tirée à ≥ 250 unités de la précédente** : pour qu'une proie ne puisse pas rester sur place d'une saison à l'autre (leçon de l'essai 1).
- **Témoins** : fenêtre de 4 pas (mémoire courte fixe), oracle (plafond), amnésie (le réseau entraîné, privé de sa mémoire), agent de l'étape 3 « tel quel » et « s'il voyait la nuit ». Sans le test d'amnésie, on aurait attribué au GRU une mémoire qu'il n'utilise pas.
- **Raccourci $[x_t, h_t]$** vers les têtes, ajouté après le pilote à 2 M de pas.
- **200 épisodes de test** au lieu de 50, et **comparaisons appariées** : les écarts sont de l'ordre de 1 à 2 graines.
- **Deux points d'extension dans `Mondes`** (étape 3) plutôt qu'une copie du monde : résultats de l'étape 3 inchangés.
- `config_memoire.py` ajoute l'étape 3 **à la fin** du chemin d'import, comme à l'étape 4.

---

## 8. Le code, fichier par fichier

| Fichier | Rôle |
|---|---|
| `config_memoire.py` | saisons, nuits, oasis, taille de la mémoire, budget PPO ; importe la configuration de l'étape 3 |
| `saisons.py` | `MondesSaisons` (oasis mobile, nuits, lumière), `MondesOracle` (voit la nuit), `MondesFenetre` (4 dernières observations) |
| `reseaux_memoire.py` | `ActeurCritiqueRecurrent` (GRU ou LSTM) : `pas`, `derouler`, `etat_initial`, `memoire` |
| `ppo_memoire.py` | PPO récurrent par séquences ; `--agent gru / lstm / mlp / fenetre / oracle` |
| `evaluation_memoire.py` | évaluation jour / nuit / saison, amnésie, enregistrement de la mémoire → `resultats/evaluation.csv` |
| `figures_memoire.py` | 6 figures `eco5_*`, dont la sonde linéaire |
| `main.py` | visualiseur pygame (A : changer d'agent ; M : effacer la mémoire) |
| `tests/test_etape5.py` | 21 tests : capteurs identiques à l'étape 3 le jour, nuit invisible, oasis et saisons, reproductibilité, `derouler` = `pas`, gradient à travers le temps, PPO récurrent reproductible, la mémoire du LSTM sert |
| `resultats/` | `ppo_{gru,lstm,mlp,fenetre,oracle}.pt`, journaux d'entraînement, `evaluation.csv` |

Modifications de l'étape 3 : `Mondes.placer_graines` et `Mondes.repousser` (comportement inchangé, 14,64 graines au test).

### Lancer
```bash
cd projet_ecosysteme/etape5_memoire
python main.py                       # regarder l'agent (A : changer d'agent, M : effacer la mémoire)
python ppo_memoire.py --agent lstm   # ré-entraîner (gru, lstm, mlp, fenetre, oracle ; 15 à 35 min)
python evaluation_memoire.py         # tableau comparatif (200 épisodes)
python figures_memoire.py            # figures dans docs/assets
```

---

## 9. Lien avec le cours

| Notion | Où on la voit ici |
|---|---|
| [RNN](rnn.md) | état caché transmis d'un pas au suivant, BPTT tronquée, GRU |
| [LSTM](lstm.md) | cellule $c$, trois portes ; le seul agent qui se sert vraiment de sa mémoire |
| [Rétropropagation](retropropagation.md) | à travers le temps (test `test_la_memoire_transporte_le_passe` : le gradient atteint une observation 10 pas plus tôt) |
| [Apprentissage par renforcement](apprentissage-renforcement.md) | monde partiellement observable (POMDP), PPO récurrent |
| [Perceptron multicouche (MLP)](perceptron-multicouche-mlp.md) | le témoin sans mémoire, la fenêtre, l'oracle |

---

## 10. Expériences à tenter
- **Plusieurs graines d'entraînement** (au moins 3 par réseau) : le GRU échoue-t-il toujours ? le LSTM gagne-t-il toujours ?
- **Séquences plus longues** (128, 256) pour revenir aux souvenirs d'une saison à l'autre.
- **Biais de la porte d'oubli à 1** pour le LSTM ([LSTM](lstm.md) § 4), ou un GRU plus grand.
- **Récompense de forme** ou **tâche auxiliaire** (prédire la distance à l'oasis) pour aider la mémoire à apprendre.
- **Nuits plus longues** ou **prédateurs invisibles la nuit** : la mémoire devient-elle indispensable ?
- Prolongement vers l'étape 7 (*world model*) : le même réseau récurrent, entraîné à **prédire** l'observation suivante, devient le modèle du monde dans lequel la créature « rêve ».
- Variante : une **attention** sur les derniers pas (Transformer) au lieu d'un état caché.

## 11. Limites
- Un seul entraînement par agent : l'écart LSTM / GRU peut tenir au tirage.
- La plus grande partie du gain possible la nuit (oracle +3,9) n'est pas obtenue.
- La sonde est **linéaire** : une information codée autrement lui échappe.
- 5 M de pas et un budget CPU limité ; les courbes d'apprentissage oscillent encore.
