---
title: Apprentissage par renforcement
aliases: [Reinforcement learning, RL, Renforcement, DQN, PPO]
tags: [concept, deep-learning, apprentissage-par-renforcement, dqn, ppo]
type: concept
créé: 2026-12-11
---

# 🎯 Apprentissage par renforcement

> [!NOTE]
> **Définition**
> En **apprentissage par renforcement** (*reinforcement learning*, RL), un **agent** apprend par essais et erreurs à choisir des **actions** dans un **environnement** pour maximiser la somme des **récompenses** qu'il reçoit. Personne ne lui montre la bonne action, contrairement à l'apprentissage supervisé : il doit découvrir quelles actions rapportent, parfois longtemps après.

Index : [Deep Learning - MOC](deep-learning-moc.md) · Mise en pratique : [Écosystème - Étape 3 - Apprentissage par renforcement](etape3-renforcement.md) · Briques : [Fonction de perte](fonction-perte.md), [Rétropropagation](retropropagation.md), [Descente de gradient](descente-gradient.md), [Optimiseur (torch.optim)](optimiseur-torch-optim.md)

## 1. Le cadre : boucle agent-environnement

```mermaid
flowchart LR
    A["Agent<br/>politique π(a | s)"] -->|"action a_t"| E["Environnement"]
    E -->|"état s_{t+1}"| A
    E -->|"récompense r_t"| A
```

| Terme | Définition | Étape 3 |
|---|---|---|
| État $s$ | ce que l'agent perçoit | 28 valeurs (9 rayons × 3 canaux + énergie) |
| Action $a$ | ce qu'il peut faire | 6 actions (3 directions × 2 allures) |
| Récompense $r$ | signal immédiat | +1 par graine, −5 à la mort |
| Politique $\pi(a \mid s)$ | la règle de décision | le réseau de neurones |
| Épisode | une partie, de l'état initial à la fin | une vie de la proie, au plus 1 000 pas |
| Retour $G_t$ | $r_t + \gamma r_{t+1} + \gamma^2 r_{t+2} + \dots$ | avec $\gamma = 0{,}99$ |

Le **facteur d'actualisation** $\gamma \in [0 ; 1[$ donne moins de poids aux récompenses lointaines. Son horizon effectif est d'environ $1/(1-\gamma)$ pas : 100 pour $\gamma = 0{,}99$.

## 2. Les fonctions de valeur et l'équation de Bellman
- $V^\pi(s)$ = retour moyen en partant de $s$ et en suivant $\pi$.
- $Q^\pi(s, a)$ = retour moyen en jouant $a$ dans $s$, puis en suivant $\pi$.
- **Bellman (optimal)** : $Q^*(s, a) = \mathbb{E}\big[r + \gamma \max_{a'} Q^*(s', a')\big]$. La valeur d'une action, c'est la récompense immédiate plus la valeur de la meilleure suite.

## 3. Deux grandes familles de méthodes « profondes »

| | **Fondée sur la valeur** : DQN (2015) | **Fondée sur la politique** : PPO (2017) |
|---|---|---|
| Ce que le réseau apprend | $Q(s, a)$ pour chaque action | $\pi(a \mid s)$ (acteur) + $V(s)$ (critique) |
| Choix de l'action | $\arg\max_a Q(s, a)$, plus ε-greedy pour explorer | tirage selon $\pi$ (exploration naturelle) |
| Perte | Huber$(Q(s,a) - [r + \gamma \max Q_\text{cible}(s', \cdot)])$ | perte « clippée » sur l'avantage + MSE du critique − entropie |
| Données | **hors politique** : mémoire de rejeu, réutilisée longtemps | **sur politique** : chaque collecte sert quelques époques puis est jetée |
| Actions | discrètes seulement | discrètes **ou continues** |
| Exemples célèbres | jeux Atari (DeepMind) | robotique, OpenAI Five, réglage des LLM par RLHF |

### DQN en 3 astuces
1. **Mémoire de rejeu** : apprendre sur des transitions passées tirées au hasard (données décorrélées).
2. **Réseau cible** : une copie figée de $Q$ calcule la cible, ce qui stabilise l'apprentissage.
3. **ε-greedy** : explorer au hasard avec une probabilité ε qui décroît.
Variante **Double DQN** : le réseau choisit $a'$, la cible l'évalue, ce qui corrige la surestimation de $\max Q$.

### PPO en 3 idées
1. **Avantage** $A_t$ : l'action a-t-elle fait mieux que ce que prévoyait le critique ? (estimé par GAE, $\lambda = 0{,}95$)
2. **Ratio** $\rho = \pi_\text{nouveau} / \pi_\text{ancien}$ : on rend plus probables les actions à avantage positif.
3. **Clip** : on borne $\rho$ dans $[1 - \varepsilon ; 1 + \varepsilon]$, pour ne jamais trop s'éloigner de la politique qui a collecté les données.

## 4. Le dilemme exploration / exploitation
Exploiter, c'est jouer ce qui semble le meilleur ; explorer, c'est essayer autre chose pour peut-être découvrir mieux. Sans exploration, l'agent se fige sur la première stratégie correcte. Avec trop d'exploration, il ne profite jamais de ce qu'il sait. DQN règle ce compromis avec ε, et PPO avec l'entropie de sa politique (bonus $c_e$).

## 5. Renforcement contre neuroévolution
| | Renforcement (DQN, PPO) | [Neuroévolution](neuroevolution.md) |
|---|---|---|
| Signal utilisé | **chaque** récompense, attribuée aux actions qui l'ont précédée | un score global par individu |
| Mise à jour | gradient de la perte, pour un seul agent | sélection et mutation d'une population |
| Points forts | efficace en données, scalable à de grands réseaux | simple, parallélisable, aucune dérivée, peu sensible aux récompenses rares |
| Étape 3 (50 épisodes de test) | DQN **11,4**, PPO **14,6** graines | proies évoluées de l'étape 2 : **8,1** |

## 6. Difficultés typiques
- **Attribution du crédit** : quelle action, 50 pas plus tôt, a causé la mort ?
- **Récompenses rares** : si la graine est trop rare, l'agent ne reçoit presque jamais de signal.
- **Non-stationnarité** : la cible bouge avec la politique (d'où le réseau cible de DQN et le clip de PPO). Elle est pire si les adversaires apprennent aussi (voir [Co-évolution](co-evolution.md)).
- **Variance** : deux entraînements avec des graines différentes peuvent donner des résultats assez différents. Il faut comparer sur plusieurs graines.
- **Terminal ou tronqué** : une fin d'épisode par limite de temps n'est pas une mort, et il ne faut pas l'apprendre comme telle.

## 🔗 Notions liées
- [Fonction de perte](fonction-perte.md) · [Rétropropagation](retropropagation.md) · [Descente de gradient](descente-gradient.md) · [Optimiseur (torch.optim)](optimiseur-torch-optim.md)
- [Perceptron multicouche (MLP)](perceptron-multicouche-mlp.md) — les réseaux de DQN et PPO
- [Neuroévolution](neuroevolution.md) · [Co-évolution](co-evolution.md) — l'autre façon d'apprendre un comportement
