---
title: Deep Learning - MOC
aliases: [Index Deep Learning, Sommaire Deep Learning]
tags: [moc, deep-learning]
type: index
créé: 2026-10-08
modifié: 2026-10-27
---

# 🗺️ Deep Learning — Carte des contenus

> [!NOTE]
> **Rôle de cette note**
> Point d'entrée du projet : chaque fiche y est rattachée. Le suivi chronologique est dans *Historique du projet Deep Learning*.

## 1. Fondamentaux du neurone artificiel
- *Neurone formel de McCulloch-Pitts* — *à rédiger*
- [Perceptron](perceptron.md) — ✅ fiche complète (2026-10-08)
- *Adaline* — *à rédiger*

## 2. Briques d'apprentissage
- [Fonction d'activation](fonction-activation.md) — ✅ fiche complète (2026-10-08)
- *Biais* · *Taux d'apprentissage* — *à rédiger*
- *Fonction de perte* — *à rédiger*
- *Descente de gradient* — *à rédiger*
- *Rétropropagation* — *à rédiger*
- [Neuroévolution](neuroevolution.md) — ✅ fiche complète (2026-10-27) — optimisation **sans gradient** par algorithme génétique
- [Co-évolution](co-evolution.md) — ✅ (2026-10-27) — course aux armements, Reine Rouge, lien avec self-play et GAN
- [Lotka-Volterra](lotka-volterra.md) — ✅ (2026-10-27) — dynamique proies / prédateurs (hors deep learning, support du projet)

## 3. Réseaux
- [Perceptron multicouche (MLP)](perceptron-multicouche-mlp.md) — ✅ fiche complète (2026-10-08)

## 4. Modèles voisins (machine learning)
- *Régression logistique* · *SVM* — *à rédiger*

## 5. Pratique & architectures avancées
- *Surapprentissage* — *à rédiger*
- *CNN* · *RNN* · *LSTM* · *Transformer* — *à rédiger*

## 6. Outils & frameworks (PyTorch)
- [Tensor (PyTorch)](tensor-pytorch.md) — ✅ fiche complète (2026-10-08) — support du TP *Introduction à PyTorch*, partie 1
- *nn.Module* · *Optimiseur (torch.optim)* · *DataLoader* — *à rédiger*

## 7. Projets pratiques
- [Projet Écosystème - MOC](projet-ecosysteme-moc.md) — 🌱 projet fil rouge : des créatures dont le cerveau évolue, en 7 étapes
  - [Écosystème - Étape 1 - Neuroévolution](etape1-neuroevolution.md) — ✅ (2026-10-27) MLP + algorithme génétique, de 5,7 à 34 graines en 60 générations
  - [Écosystème - Étape 2 - Proies et prédateurs](etape2-proies-predateurs.md) — ✅ (2026-10-27) évolution continue sans fitness, fuite et poursuite émergentes, cycles de Lotka-Volterra

```mermaid
flowchart LR
    MP[Neurone McCulloch-Pitts] --> P[Perceptron]
    P --> AD[Adaline]
    P --> MLP[Perceptron multicouche]
    AD --> GD[Descente de gradient]
    GD --> BP[Rétropropagation]
    BP --> MLP
    MLP --> CNN[CNN]
    MLP --> RNN[RNN]
    FA[Fonction d'activation] --> MLP
    FA --> BP
    T[Tensor PyTorch] -->|autograd| BP
    T --> MLP
    NE[Neuroévolution] -->|optimise sans gradient| MLP
    MLP --> ECO1[Écosystème étape 1]
    NE --> ECO1
    ECO1 --> ECO2[Écosystème étape 2]
    CO[Co-évolution] --> ECO2
    LV[Lotka-Volterra] --> ECO2
```
