---
title: Deep Learning - MOC
aliases: [Index Deep Learning, Sommaire Deep Learning]
tags: [moc, deep-learning]
type: index
créé: 2026-10-08
modifié: 2026-12-11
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
- [Fonction de perte](fonction-perte.md) — ✅ (2026-12-11) — MSE, MAE, Huber, entropie croisée, pertes de DQN et PPO
- [Descente de gradient](descente-gradient.md) — ✅ (2026-12-11) — taux d'apprentissage, mini-lots, gradient contre évolution
- [Rétropropagation](retropropagation.md) — ✅ (2026-12-11) — règle de la chaîne, exemple vérifié avec autograd
- [Apprentissage par renforcement](apprentissage-renforcement.md) — ✅ (2026-12-11) — agent, récompense, Bellman, DQN et PPO
- [Neuroévolution](neuroevolution.md) — ✅ fiche complète (2026-10-27) — optimisation **sans gradient** par algorithme génétique
- [Co-évolution](co-evolution.md) — ✅ (2026-10-27) — course aux armements, Reine Rouge, lien avec self-play et GAN
- [Lotka-Volterra](lotka-volterra.md) — ✅ (2026-10-27) — dynamique proies / prédateurs (hors deep learning, support du projet)

## 3. Réseaux
- [Perceptron multicouche (MLP)](perceptron-multicouche-mlp.md) — ✅ fiche complète (2026-10-08)

## 4. Modèles voisins (machine learning)
- *Régression logistique* · *SVM* — *à rédiger*

## 5. Pratique & architectures avancées
- *Surapprentissage* — *à rédiger*
- [CNN](cnn.md) — ✅ (2026-12-11) — convolution, pas, champ récepteur, partage des poids, exemple calculé à la main
- [RNN](rnn.md) — ✅ (2026-12-11) — état caché, BPTT tronquée, gradient qui disparaît, GRU, exemples vérifiés avec PyTorch
- [LSTM](lstm.md) — ✅ (2026-12-11) — cellule mémoire, portes d'oubli, d'entrée et de sortie, LSTM ou GRU
- *Transformer* — *à rédiger*

## 6. Outils & frameworks (PyTorch)
- [Tensor (PyTorch)](tensor-pytorch.md) — ✅ fiche complète (2026-10-08) — support du TP *Introduction à PyTorch*, partie 1
- [Optimiseur (torch.optim)](optimiseur-torch-optim.md) — ✅ (2026-12-11) — SGD, momentum, RMSprop, Adam comparés
- *nn.Module* · *DataLoader* — *à rédiger*

## 7. Projets pratiques
- [Projet Écosystème - MOC](projet-ecosysteme-moc.md) — 🌱 projet fil rouge : des créatures dont le cerveau évolue, en 7 étapes
  - [Écosystème - Étape 1 - Neuroévolution](etape1-neuroevolution.md) — ✅ (2026-10-27) MLP + algorithme génétique, de 5,7 à 34 graines en 60 générations
  - [Écosystème - Étape 2 - Proies et prédateurs](etape2-proies-predateurs.md) — ✅ (2026-10-27) évolution continue sans fitness, fuite et poursuite émergentes, cycles de Lotka-Volterra
  - [Écosystème - Étape 3 - Apprentissage par renforcement](etape3-renforcement.md) — ✅ (2026-12-11) DQN puis PPO en PyTorch : 11,4 et 14,6 graines par épisode contre 8,1 pour la neuroévolution
  - [Écosystème - Étape 4 - Vision par pixels](etape4-vision.md) — ✅ (2026-12-11) la proie voit une image 32 × 32 ; PPO + CNN : 27,0 graines (MLP sur pixels 24,5, capteurs 14,6)
  - [Écosystème - Étape 5 - Mémoire et saisons](etape5-memoire.md) — ✅ (2026-12-11) saisons et nuits ; PPO récurrent : LSTM 10,3 graines contre 8,0 sans mémoire, le GRU n'apprend pas à se servir de la sienne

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
    RNN --> LSTM[LSTM]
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
    L[Fonction de perte] --> BP
    GD --> OPT[Optimiseur torch.optim]
    L --> RL[Apprentissage par renforcement]
    OPT --> RL
    RL --> ECO3[Écosystème étape 3]
    ECO2 -->|prédateurs évolués| ECO3
    CNN --> ECO4[Écosystème étape 4]
    ECO3 -->|même PPO| ECO4
    NE -.->|comparaison| ECO3
    RNN --> ECO5[Écosystème étape 5]
    LSTM --> ECO5
    ECO3 -->|même PPO, par séquences| ECO5
```
