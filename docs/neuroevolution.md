---
title: Neuroévolution
aliases: [Neuroevolution, Algorithme génétique, Évolution de réseaux de neurones]
tags: [concept, deep-learning, neuroevolution, optimisation, algorithme-genetique]
type: concept
créé: 2026-10-27
---

# 🧬 Neuroévolution

> [!NOTE]
> **Définition**
> La **neuroévolution** entraîne des réseaux de neurones avec des **algorithmes évolutionnaires** plutôt qu'avec la [Descente de gradient](descente-gradient.md). On fait évoluer une **population** de réseaux : on évalue chacun avec un score (la *fitness*), on garde les meilleurs et on crée des « enfants » par **croisement** et **mutation** de leurs poids, parfois aussi de leur architecture.

Mise en pratique : [Écosystème - Étape 1 - Neuroévolution](etape1-neuroevolution.md) · Index : [Deep Learning - MOC](deep-learning-moc.md)

## 1. Principe

```mermaid
flowchart LR
    P["Population<br/>de génomes"] --> E["Évaluation<br/>(fitness)"]
    E --> S["Sélection<br/>(élitisme, tournoi…)"]
    S --> X["Croisement"]
    X --> M["Mutation"]
    M --> P
```

| Terme biologique | Équivalent en neuroévolution |
|------------------|------------------------------|
| Individu | un réseau de neurones |
| Génome | le vecteur de tous ses poids (et parfois sa topologie) |
| Fitness | le score obtenu dans la tâche (récompense totale, précision…) |
| Sélection naturelle | on garde en priorité les génomes qui ont le meilleur score |
| Reproduction sexuée | **croisement** : on mélange les poids de deux parents |
| Mutation | on ajoute du bruit (souvent gaussien) à certains poids |

## 2. Les opérateurs classiques

**Sélection**
- *Élitisme* : on recopie les $k$ meilleurs sans les modifier, ce qui garantit une fitness max qui ne baisse jamais.
- *Tournoi* : on tire $k$ individus et on garde le meilleur. Plus $k$ est grand, plus la pression de sélection est forte.
- *Roulette* : chaque individu est choisi avec une probabilité proportionnelle à sa fitness.

**Croisement**
- *Uniforme* : chaque gène vient du père ou de la mère, avec une chance sur deux.
- *En un point* : on coupe les deux génomes au même endroit et on échange les morceaux.

**Mutation gaussienne** : pour chaque gène, avec une probabilité $p_m$,
$$
w \leftarrow w + \varepsilon, \qquad \varepsilon \sim \mathcal{N}(0, \sigma^2)
$$
- Un $\sigma$ trop grand détruit les bons comportements (trop d'exploration).
- Un $\sigma$ trop petit fait stagner la population (trop d'exploitation).

## 3. Familles de méthodes

| Méthode | Ce qui évolue | Idée clé | Référence |
|---------|---------------|----------|-----------|
| **Algorithme génétique** (GA) | les poids, à topologie fixe | sélection + croisement + mutation | Holland, 1975 |
| **NEAT** | les poids **et** la topologie | on ajoute des neurones et des connexions au fil des générations ; les « espèces » protègent l'innovation | Stanley & Miikkulainen, 2002 |
| **Stratégies d'évolution** (ES, CMA-ES) | les poids | on estime une direction d'amélioration à partir de perturbations aléatoires, ce qui donne une sorte de gradient approché | Salimans et al. (OpenAI), 2017 |
| **Deep neuroevolution** | les poids de grands réseaux | un GA simple rivalise avec le renforcement profond sur des jeux Atari | Such et al. (Uber AI), 2017 |
| **Créatures virtuelles** | le corps **et** le cerveau | morphologies et contrôleurs co-évolués | Karl Sims, 1994 |

## 4. Neuroévolution vs rétropropagation

| Critère | Neuroévolution | [Rétropropagation](retropropagation.md) |
|---------|----------------|----------------------|
| Fonction dérivable nécessaire | ❌ | ✅ |
| Besoin d'étiquettes | ❌ : un simple score suffit | ✅ en supervisé |
| Récompense rare ou différée | ✅ bien adaptée | difficile (il faut du renforcement) |
| Efficacité par évaluation | faible : beaucoup d'essais | élevée |
| Parallélisation | triviale : chaque individu est indépendant | par batch |
| Grands réseaux (millions de poids) | difficile, sauf ES et variantes | ✅ |
| Peut changer l'architecture | ✅ (NEAT) | ❌ (sauf recherche d'architecture) |

> [!TIP]
> **Quand l'utiliser ?**
> Elle est adaptée aux petits contrôleurs (robots, agents de jeu, créatures), aux simulations non dérivables, aux objectifs que l'on sait seulement **noter**, et à l'exploration de comportements variés. Pour de la classification d'images ou du texte, la descente de gradient reste bien meilleure.

## 5. Exemple concret (projet Écosystème)
Dans [Écosystème - Étape 1 - Neuroévolution](etape1-neuroevolution.md) :
- 60 créatures ont chacune un [Perceptron multicouche (MLP)](perceptron-multicouche-mlp.md) 15→12→2, soit **218 poids** par génome ;
- élitisme 10 %, tournoi $k=3$, croisement uniforme (probabilité 0,7), mutation gaussienne ($p_m = 0{,}1$, $\sigma = 0{,}25$) ;
- en 60 générations, la moyenne passe de **5,7 à 34 graines** mangées, et un réflexe « se tourner vers la graine » apparaît sans avoir été programmé.

## 6. Liens
- [Perceptron multicouche (MLP)](perceptron-multicouche-mlp.md) : le réseau dont on fait évoluer les poids
- [Fonction d'activation](fonction-activation.md) : `tanh` et sigmoïde dans les cerveaux des créatures
- [Descente de gradient](descente-gradient.md) · [Rétropropagation](retropropagation.md) : l'alternative à base de gradient
- [Projet Écosystème - MOC](projet-ecosysteme-moc.md)
