---
title: Co-évolution
aliases: [Coévolution, Course aux armements, Reine Rouge, Red Queen]
tags: [concept, evolution, neuroevolution, ecosysteme]
type: concept
créé: 2026-10-27
---

# 🏃‍♀️ Co-évolution et course aux armements

> [!NOTE]
> **Définition**
> On parle de **co-évolution** quand deux espèces (ou plus) évoluent **l'une en réponse à l'autre**. Chez les proies et les prédateurs, chaque amélioration d'un camp (fuir mieux) crée une pression de sélection sur l'autre (chasser mieux). C'est la **course aux armements**.

Mise en pratique : [Écosystème - Étape 2 - Proies et prédateurs](etape2-proies-predateurs.md) · Voir aussi [Lotka-Volterra](lotka-volterra.md), [Neuroévolution](neuroevolution.md)

## 1. L'hypothèse de la Reine Rouge
Leigh Van Valen (1973) l'a nommée d'après *De l'autre côté du miroir* de Lewis Carroll : « il faut courir aussi vite que possible pour rester à la même place ».
- Chaque espèce s'améliore, mais son **environnement** (les autres espèces) s'améliore aussi.
- Conséquence : le **succès apparent** (proies mangées, taux de survie) peut rester **stable** alors que les deux camps progressent **réellement**.

## 2. Comment le mesurer : les duels entre époques
Mesurer les performances « en direct » ne suffit pas : on compare alors des proies d'aujourd'hui à des prédateurs d'aujourd'hui. La méthode consiste à **conserver des fossiles**, c'est-à-dire des copies des populations à différentes époques, puis à les faire s'affronter :

| | Prédateurs anciens | Prédateurs récents |
|---|---|---|
| **Proies anciennes** | référence | les prédateurs récents doivent manger **plus** |
| **Proies récentes** | les proies récentes doivent être mangées **moins** | la Reine Rouge : à peu près comme la référence |

En biologie, on appelle ces expériences des *time-shift experiments*, menées par exemple avec des bactéries et leurs virus. Le script `duels.py` de l'étape 2 en est une version simulée.

## 3. Phénomènes typiques
- **Escalade** : les deux camps progressent continuellement.
- **Cycles** : un comportement est avantageux tant que l'adversaire ne s'y est pas adapté, puis il perd son avantage. Les stratégies tournent en rond.
- **Désengagement** : un camp devient trop fort et l'autre ne reçoit plus de signal de sélection utile. Par exemple, si les proies meurent toutes, les prédateurs ne peuvent plus apprendre.

## 4. En apprentissage automatique
La même idée est au cœur de :
- **l'auto-affrontement** (*self-play*) : AlphaGo et les agents de jeux s'entraînent contre des versions d'eux-mêmes ;
- **les GAN** : un générateur et un discriminateur co-évoluent. C'est une course aux armements entraînée par gradient, que l'on reverra plus tard dans le cours.

Les pièges sont les mêmes : cycles, oubli des anciennes stratégies, effondrement d'un des deux camps.

## 5. Liens
- [Lotka-Volterra](lotka-volterra.md) : la dynamique des populations
- [Neuroévolution](neuroevolution.md) : la sélection des cerveaux
- [Écosystème - Étape 2 - Proies et prédateurs](etape2-proies-predateurs.md)
