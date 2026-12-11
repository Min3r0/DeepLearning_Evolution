# 📚 Documentation

Ces notes sont rédigées dans un coffre **Obsidian** puis exportées ici : les liens internes `[[…]]` ont été
convertis en liens relatifs et les encadrés Obsidian en encadrés GitHub. Les notes qui ne sont pas encore
rédigées apparaissent en *italique*.

## Projet Écosystème

- [Carte du projet](projet-ecosysteme-moc.md) — parcours des 7 étapes, organisation, conventions
- [Étape 1 — Neuroévolution](etape1-neuroevolution.md) — MLP + algorithme génétique, de 5,7 à 34 graines en 60 générations
- [Étape 2 — Proies et prédateurs](etape2-proies-predateurs.md) — évolution continue sans fitness, fuite et poursuite émergentes
- [Étape 3 — Apprentissage par renforcement](etape3-renforcement.md) — DQN puis PPO en PyTorch, comparés à la neuroévolution
- [Étape 4 — Vision par pixels](etape4-vision.md) — PPO avec un réseau convolutif sur une image 32 × 32 : 27,0 graines contre 14,6
- [Étape 5 — Mémoire et saisons](etape5-memoire.md) — saisons et nuits ; PPO récurrent (GRU, LSTM) : le LSTM se sert de sa mémoire, 10,3 graines contre 8,0

## Fiches de cours

- [Carte du cours de deep learning](deep-learning-moc.md)
- [Perceptron](perceptron.md)
- [Perceptron multicouche (MLP)](perceptron-multicouche-mlp.md)
- [Fonction d'activation](fonction-activation.md)
- [Tensor (PyTorch)](tensor-pytorch.md)
- [Neuroévolution](neuroevolution.md)
- [Co-évolution](co-evolution.md)
- [Lotka-Volterra](lotka-volterra.md)
- [Apprentissage par renforcement](apprentissage-renforcement.md)
- [Fonction de perte](fonction-perte.md)
- [Rétropropagation](retropropagation.md)
- [Descente de gradient](descente-gradient.md)
- [Optimiseur (torch.optim)](optimiseur-torch-optim.md)
- [CNN — réseau convolutif](cnn.md)
- [RNN — réseau récurrent (et GRU)](rnn.md)
- [LSTM](lstm.md)

Les figures sont dans [`assets/`](assets/).
