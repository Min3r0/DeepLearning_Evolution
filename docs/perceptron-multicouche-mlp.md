---
title: Perceptron multicouche (MLP)
aliases: [MLP, Multilayer Perceptron, Perceptron multicouche, Réseau de neurones feedforward, Réseau dense]
tags: [deep-learning, fondamentaux, réseau-de-neurones, rétropropagation]
type: fiche-concept
statut: complète
créé: 2026-10-08
prérequis: "[Perceptron](perceptron.md)"
liens: "[Deep Learning - MOC](deep-learning-moc.md)"
---

# 🧠🧠 Le Perceptron multicouche (MLP)

> [!NOTE]
> **En une phrase**
> Un **perceptron multicouche** (MLP, *Multi-Layer Perceptron*) empile plusieurs couches de neurones : une **couche d'entrée**, une ou plusieurs **couches cachées** et une **couche de sortie**. Chaque couche utilise une **activation non linéaire**, ce qui permet de tracer des **frontières de décision courbes**. Le réseau s'entraîne par **[Rétropropagation](retropropagation.md) + [Descente de gradient](descente-gradient.md)**.

**Navigation :** [Deep Learning - MOC](deep-learning-moc.md) · Précédent : [Perceptron](perceptron.md) · Suivant : [Rétropropagation](retropropagation.md) / [Fonction d'activation](fonction-activation.md)

---

## 1. Pourquoi passer à plusieurs couches ?

Le [Perceptron](perceptron.md) simple ne sait tracer qu'**une seule droite** (un hyperplan). Il échoue donc sur tout problème **non linéairement séparable**, comme le **XOR** (voir la section 5 de la fiche [Perceptron](perceptron.md)).

| Problème du perceptron simple | Réponse du MLP |
|---|---|
| Frontière uniquement linéaire | Les couches cachées combinent plusieurs frontières → formes courbes |
| Activation Heaviside non dérivable | Activations **dérivables** (sigmoïde, tanh, ReLU) |
| Règle d'apprentissage limitée à 1 couche | [Rétropropagation](retropropagation.md) : on calcule le gradient de **chaque** poids, même en profondeur |
| Ne résout pas le XOR | ✅ Résout le XOR dès **2 neurones cachés** |

| Date | Étape |
|---|---|
| 1969 | Minsky & Papert : un perceptron simple ne résout pas le XOR. On sait qu'empiler des couches aiderait, mais on ne sait pas les entraîner. |
| **1986** | **Rumelhart, Hinton & Williams** popularisent la **rétropropagation du gradient** → les MLP deviennent entraînables. |
| 1989 | **Théorème d'approximation universelle** (Cybenko, Hornik) : un MLP à 1 couche cachée assez large peut approcher n'importe quelle fonction continue. |
| 2010+ | Avec ReLU, les GPU et le big data, on empile beaucoup de couches : c'est le **deep learning**. |

---

## 2. Schéma de l'architecture

![mlp_architecture](assets/mlp_architecture.png)

### Explication du schéma

1. **Couche d'entrée** (bleu) : elle ne calcule rien. Elle transmet les caractéristiques $x_1 \dots x_n$. Ici, $n^{(0)} = 3$.
2. **Couches cachées** (orange) : chaque neurone fonctionne comme un [Perceptron](perceptron.md) (somme pondérée + biais), mais avec une **activation non linéaire $\varphi$** dérivable. On les appelle « cachées » parce qu'on ne voit jamais leurs valeurs dans les données : le réseau invente lui-même ces **représentations intermédiaires**.
3. **Couche de sortie** (vert) : elle produit la prédiction $\hat{y}$. Son activation dépend de la tâche (voir 3.3).
4. **Traits gris** : chaque connexion porte **un poids**. Les couches sont **entièrement connectées** (*dense / fully connected*) : chaque neurone reçoit **toutes** les sorties de la couche précédente.
5. **$W^{(l)}, b^{(l)}$** (rouge) : la matrice des poids et le vecteur des biais **entre la couche $l-1$ et la couche $l$**.
6. **Flèche verte** : l'information circule **uniquement vers l'avant**, de l'entrée vers la sortie, sans boucle. C'est un réseau **feedforward**.

> [!NOTE]
> **Nombre de paramètres**
> Pour la couche $l$ : $n^{(l)} \times n^{(l-1)}$ poids $+\ n^{(l)}$ biais.
> Exemple 3 → 4 → 4 → 2 : $(4\times3+4) + (4\times4+4) + (2\times4+2) = 16 + 20 + 10 = \mathbf{46}$ paramètres.

### Zoom sur un neurone caché

```mermaid
flowchart LR
    a1(("a₁⁽ˡ⁻¹⁾")) -- "w_j1" --> S
    a2(("a₂⁽ˡ⁻¹⁾")) -- "w_j2" --> S
    an(("aₙ⁽ˡ⁻¹⁾")) -- "w_jn" --> S
    B((1)) -- "b_j" --> S
    S["Σ  zⱼ⁽ˡ⁾"] --> F["φ (sigmoïde / tanh / ReLU)"]
    F --> A(("aⱼ⁽ˡ⁾"))
    A --> N[vers tous les neurones de la couche l+1]
```

La seule différence avec le [Perceptron](perceptron.md) : **φ remplace l'échelon de Heaviside**.

---

## 3. Les formules

### 3.1 Notations

| Symbole | Signification |
|---|---|
| $L$ | nombre de couches (hors entrée) |
| $n^{(l)}$ | nombre de neurones de la couche $l$ |
| $\mathbf{a}^{(0)} = \mathbf{x}$ | vecteur d'entrée |
| $W^{(l)} \in \mathbb{R}^{n^{(l)} \times n^{(l-1)}}$ | poids de la couche $l$ ($w^{(l)}_{jk}$ : du neurone $k$ de $l-1$ vers le neurone $j$ de $l$) |
| $\mathbf{b}^{(l)} \in \mathbb{R}^{n^{(l)}}$ | biais de la couche $l$ |
| $\mathbf{z}^{(l)}$ | pré-activations · $\mathbf{a}^{(l)}$ : activations (sorties) de la couche $l$ |
| $\varphi$ | [Fonction d'activation](fonction-activation.md) · $\odot$ : produit terme à terme |

### 3.2 Propagation avant (*forward pass*)

Pour chaque couche $l = 1, \dots, L$ :

$$
\boxed{\;\mathbf{z}^{(l)} = W^{(l)}\,\mathbf{a}^{(l-1)} + \mathbf{b}^{(l)} \qquad\qquad \mathbf{a}^{(l)} = \varphi\!\left(\mathbf{z}^{(l)}\right)\;}
$$

et la prédiction est $\hat{\mathbf{y}} = \mathbf{a}^{(L)}$.

Pour un neurone $j$, la même formule s'écrit $z^{(l)}_j = \sum_k w^{(l)}_{jk}\, a^{(l-1)}_k + b^{(l)}_j$ : c'est exactement le [Perceptron](perceptron.md), répété pour chaque neurone et chaque couche.

Le réseau entier est une **composition de fonctions** :

$$
\hat{\mathbf{y}} = f^{(L)}\big(\cdots f^{(2)}\big(f^{(1)}(\mathbf{x})\big)\big)
$$

> [!WARNING]
> **Pourquoi la non-linéarité est indispensable**
> Sans $\varphi$ (ou avec $\varphi(z) = z$), on obtient $W^{(2)}(W^{(1)}\mathbf{x} + \mathbf{b}^{(1)}) + \mathbf{b}^{(2)} = W'\mathbf{x} + \mathbf{b}'$ : le réseau redevient **un simple modèle linéaire**, quel que soit le nombre de couches.

### 3.3 Fonctions d'activation

![mlp_activations](assets/mlp_activations.png)

**Lecture des graphes** (trait bleu = fonction, tirets rouges = dérivée) :
- **Sigmoïde** : écrase $z$ entre 0 et 1, ce qui se lit comme une probabilité. Sa dérivée ne dépasse jamais **0,25** et tend vers 0 aux extrémités. Avec beaucoup de couches, ces petites valeurs se multiplient et le gradient disparaît (*vanishing gradient*).
- **tanh** : sortie entre −1 et 1, centrée sur 0, dérivée maximale 1. Elle reste saturée aux extrémités.
- **ReLU** : $\max(0, z)$. Dérivée = 1 pour $z > 0$, donc le gradient ne s'atténue pas. C'est le **choix par défaut pour les couches cachées** aujourd'hui, et elle est très rapide à calculer. Revers : les « neurones morts » (bloqués à $z < 0$).

| Tâche | Activation de **sortie** | [Fonction de perte](fonction-perte.md) associée |
|---|---|---|
| Régression | Identité $\hat{y} = z$ | Erreur quadratique moyenne (MSE) |
| Classification binaire | Sigmoïde | Entropie croisée binaire |
| Classification multi-classes | Softmax $\hat{y}_i = \dfrac{e^{z_i}}{\sum_k e^{z_k}}$ | Entropie croisée catégorielle |

### 3.4 Fonction de perte

Elle mesure l'écart entre la prédiction et la vérité. Exemples :

$$
\mathcal{L}_{\text{MSE}} = \frac{1}{2}\left(y - \hat{y}\right)^2
\qquad\qquad
\mathcal{L}_{\text{BCE}} = -\big[y\log\hat{y} + (1-y)\log(1-\hat{y})\big]
$$

Sur un jeu de $N$ exemples, on minimise la **moyenne** des pertes. Le facteur ½ de la MSE simplifie la dérivée.

### 3.5 Rétropropagation (*backpropagation*)

L'objectif est de calculer $\dfrac{\partial \mathcal{L}}{\partial w}$ pour **chaque** poids grâce à la **règle de dérivation en chaîne**. On introduit l'**erreur locale** de chaque neurone :

$$
\boldsymbol{\delta}^{(l)} = \frac{\partial \mathcal{L}}{\partial \mathbf{z}^{(l)}}
$$

**Les 4 équations fondamentales :**

$$
\begin{aligned}
&(1)\ \text{Erreur en sortie :} && \boldsymbol{\delta}^{(L)} = \nabla_{\mathbf{a}^{(L)}}\mathcal{L} \;\odot\; \varphi'\!\left(\mathbf{z}^{(L)}\right) \\[4pt]
&(2)\ \text{Erreur rétropropagée :} && \boldsymbol{\delta}^{(l)} = \left(W^{(l+1)}\right)^{\!\top}\boldsymbol{\delta}^{(l+1)} \;\odot\; \varphi'\!\left(\mathbf{z}^{(l)}\right) \\[4pt]
&(3)\ \text{Gradient des poids :} && \frac{\partial \mathcal{L}}{\partial W^{(l)}} = \boldsymbol{\delta}^{(l)}\left(\mathbf{a}^{(l-1)}\right)^{\!\top} \\[4pt]
&(4)\ \text{Gradient des biais :} && \frac{\partial \mathcal{L}}{\partial \mathbf{b}^{(l)}} = \boldsymbol{\delta}^{(l)}
\end{aligned}
$$

> [!TIP]
> **Intuition**
> - (1) L'erreur de sortie = **à quel point on se trompe** × **sensibilité** de l'activation.
> - (2) Chaque neurone caché reçoit **une part de l'erreur** de la couche suivante, **proportionnelle aux poids** qui le relient à elle. L'erreur remonte le réseau en sens inverse, d'où le nom de rétro-propagation.
> - (3) Un poids change d'autant plus que **son entrée $a^{(l-1)}$ était forte** et que **l'erreur $\delta$ du neurone qu'il alimente est grande**.

> [!NOTE]
> **Cas particulier : sigmoïde + MSE**
> $\varphi'(z) = \sigma(z)(1-\sigma(z)) = a(1-a)$, donc $\delta^{(L)} = (\hat{y} - y)\,\hat{y}\,(1-\hat{y})$.
> Avec **sigmoïde + entropie croisée**, les termes se simplifient : $\delta^{(L)} = \hat{y} - y$.

### 3.6 Mise à jour par descente de gradient

$$
\boxed{\;W^{(l)} \leftarrow W^{(l)} - \eta\,\frac{\partial \mathcal{L}}{\partial W^{(l)}} \qquad\qquad \mathbf{b}^{(l)} \leftarrow \mathbf{b}^{(l)} - \eta\,\frac{\partial \mathcal{L}}{\partial \mathbf{b}^{(l)}}\;}
$$

$\eta$ est le *Taux d'apprentissage*. On se déplace **dans le sens opposé au gradient**, c'est-à-dire là où la perte descend. Voir [Descente de gradient](descente-gradient.md).

> [!NOTE]
> **Lien avec le perceptron**
> La règle du [Perceptron](perceptron.md) $\mathbf{w} \leftarrow \mathbf{w} + \eta(y-\hat{y})\mathbf{x}$ a exactement la même forme que (3) + mise à jour : **erreur × entrée**. La rétropropagation **généralise** cette idée aux couches cachées.

### 3.7 Algorithme d'entraînement complet

```mermaid
flowchart TD
    A["Initialiser W, b aléatoirement (petites valeurs)<br/>choisir η, nb d'époques, taille de batch"] --> B["Prendre un (mini-)batch d'exemples"]
    B --> C["① Propagation avant<br/>z⁽ˡ⁾ = W⁽ˡ⁾a⁽ˡ⁻¹⁾ + b⁽ˡ⁾ ; a⁽ˡ⁾ = φ(z⁽ˡ⁾)"]
    C --> D["② Calcul de la perte 𝓛(ŷ, y)"]
    D --> E["③ Rétropropagation<br/>δ⁽ᴸ⁾ puis δ⁽ᴸ⁻¹⁾ … δ⁽¹⁾"]
    E --> F["④ Mise à jour<br/>W ← W − η ∂𝓛/∂W ; b ← b − η ∂𝓛/∂b"]
    F --> G{"Fin de l'époque ?"}
    G -- non --> B
    G -- oui --> H{"Perte suffisamment basse<br/>ou nb max d'époques ?"}
    H -- non --> B
    H -- oui --> I["✅ Modèle entraîné → évaluer sur données de test"]
```

> [!IMPORTANT]
> **Initialisation aléatoire obligatoire**
> Si tous les poids partent de 0, tous les neurones d'une couche calculent la même chose et reçoivent le même gradient. Ils restent **identiques pour toujours** : c'est la **symétrie**. On initialise donc aléatoirement (Xavier/Glorot pour sigmoïde/tanh, He pour ReLU).

---

## 4. Exemple concret n°1 : résoudre le XOR « à la main »

On construit un MLP **2 → 2 → 1** avec l'échelon de Heaviside, en choisissant les poids soi-même :

| Neurone | Calcul | Rôle |
|---|---|---|
| $h_1$ | $H(x_1 + x_2 - 0{,}5)$ | **OU** : vaut 1 si au moins une entrée vaut 1 |
| $h_2$ | $H(x_1 + x_2 - 1{,}5)$ | **ET** : vaut 1 si les deux entrées valent 1 |
| $\hat{y}$ | $H(h_1 - h_2 - 0{,}5)$ | « OU mais **pas** ET » = **XOR** |

| $x_1$ | $x_2$ | $h_1$ (OU) | $h_2$ (ET) | $h_1 - h_2 - 0{,}5$ | $\hat{y}$ | XOR attendu |
|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| 0 | 0 | 0 | 0 | −0,5 | 0 | 0 ✔ |
| 0 | 1 | 1 | 0 | +0,5 | 1 | 1 ✔ |
| 1 | 0 | 1 | 0 | +0,5 | 1 | 1 ✔ |
| 1 | 1 | 1 | 1 | −0,5 | 0 | 0 ✔ |

```mermaid
flowchart LR
    x1((x₁)) -- "+1" --> h1["h₁ = OU<br/>biais −0,5"]
    x2((x₂)) -- "+1" --> h1
    x1 -- "+1" --> h2["h₂ = ET<br/>biais −1,5"]
    x2 -- "+1" --> h2
    h1 -- "+1" --> y["ŷ = XOR<br/>biais −0,5"]
    h2 -- "−1" --> y
```

![mlp_xor](assets/mlp_xor.png)

**Lecture du graphique :**
- **À gauche** : chaque neurone caché trace **une droite**. La droite orange (OU) et la droite violette (ET) délimitent une **bande** (zone bleutée) qui contient exactement les deux ronds bleus (classe 1). Le neurone de sortie se contente de combiner les deux décisions. **Une couche cachée a transformé un problème non linéaire en problème linéaire.**
- **À droite** : la frontière qu'un MLP **2 → 4 → 1** (sigmoïde) a trouvée **seul** par entraînement (code en 6.2). La couleur donne $\hat{y}$ (bleu ≈ 1, rouge ≈ 0) et le trait noir est la frontière $\hat{y} = 0{,}5$. Elle est **courbe**, ce que le perceptron simple ne peut pas produire.

---

## 5. Exemple concret n°2 : une itération de rétropropagation calculée à la main

### 5.1 Données et paramètres

Réseau **2 → 2 → 1**, activation **sigmoïde** partout, perte $\mathcal{L} = \frac12 (y-\hat{y})^2$, $\eta = 0{,}5$.
Exemple d'apprentissage : $\mathbf{x} = (1, 0)$, cible $y = 1$ (une ligne du XOR).

| Paramètre | Valeur initiale |
|---|---|
| $W^{(1)}$ (ligne $j$ = neurone caché $j$) | $\begin{pmatrix} 0{,}5 & 0{,}3 \\ -0{,}4 & 0{,}8 \end{pmatrix}$ |
| $\mathbf{b}^{(1)}$ | $(0{,}1 ;\ -0{,}2)$ |
| $W^{(2)}$ | $(0{,}6 ;\ -0{,}7)$ |
| $b^{(2)}$ | $0{,}2$ |

### 5.2 ① Propagation avant

**Couche cachée :**
- $z^{(1)}_1 = 0{,}5\times1 + 0{,}3\times0 + 0{,}1 = 0{,}6$ → $a^{(1)}_1 = \sigma(0{,}6) = \mathbf{0{,}6457}$
- $z^{(1)}_2 = -0{,}4\times1 + 0{,}8\times0 - 0{,}2 = -0{,}6$ → $a^{(1)}_2 = \sigma(-0{,}6) = \mathbf{0{,}3543}$

**Couche de sortie :**
- $z^{(2)} = 0{,}6\times0{,}6457 - 0{,}7\times0{,}3543 + 0{,}2 = 0{,}3394$
- $\hat{y} = \sigma(0{,}3394) = \mathbf{0{,}5840}$

**Perte :** $\mathcal{L} = \frac12(1 - 0{,}5840)^2 = \mathbf{0{,}0865}$

Le réseau hésite (0,58 alors qu'on attend 1).

### 5.3 ② Rétropropagation

**Erreur de sortie** (équation 1) :
$$
\delta^{(2)} = (\hat{y} - y)\,\hat{y}(1-\hat{y}) = (0{,}5840 - 1)\times0{,}5840\times0{,}4160 = \mathbf{-0{,}1011}
$$

**Gradients de la couche de sortie** (équations 3–4) :
- $\partial\mathcal{L}/\partial w^{(2)}_1 = \delta^{(2)}\,a^{(1)}_1 = -0{,}1011\times0{,}6457 = -0{,}0652$
- $\partial\mathcal{L}/\partial w^{(2)}_2 = \delta^{(2)}\,a^{(1)}_2 = -0{,}1011\times0{,}3543 = -0{,}0358$
- $\partial\mathcal{L}/\partial b^{(2)} = -0{,}1011$

**Erreurs des neurones cachés** (équation 2, avec $a(1-a) = 0{,}6457\times0{,}3543 = 0{,}2288$ pour les deux) :
- $\delta^{(1)}_1 = \delta^{(2)}\,w^{(2)}_1\,a^{(1)}_1(1-a^{(1)}_1) = -0{,}1011\times0{,}6\times0{,}2288 = \mathbf{-0{,}0139}$
- $\delta^{(1)}_2 = -0{,}1011\times(-0{,}7)\times0{,}2288 = \mathbf{+0{,}0162}$

**Gradients de la couche cachée** ($\delta^{(1)}_j \times x_k$, avec $x = (1, 0)$) :
- $\partial\mathcal{L}/\partial W^{(1)} = \begin{pmatrix} -0{,}0139 & 0 \\ 0{,}0162 & 0 \end{pmatrix}$ et $\partial\mathcal{L}/\partial\mathbf{b}^{(1)} = (-0{,}0139 ;\ 0{,}0162)$

> [!NOTE]
> **Remarque**
> Les poids issus de $x_2$ ont un gradient **nul**, car $x_2 = 0$ : une entrée éteinte n'a pas contribué à l'erreur, donc on ne la corrige pas.

### 5.4 ③ Mise à jour ($\eta = 0{,}5$)

| Paramètre | Avant | Calcul | Après |
|---|---|---|---|
| $w^{(2)}_1$ | 0,6 | $0{,}6 - 0{,}5\times(-0{,}0652)$ | **0,6326** |
| $w^{(2)}_2$ | −0,7 | $-0{,}7 - 0{,}5\times(-0{,}0358)$ | **−0,6821** |
| $b^{(2)}$ | 0,2 | $0{,}2 - 0{,}5\times(-0{,}1011)$ | **0,2505** |
| $w^{(1)}_{11}$ | 0,5 | $0{,}5 - 0{,}5\times(-0{,}0139)$ | **0,5069** |
| $w^{(1)}_{21}$ | −0,4 | $-0{,}4 - 0{,}5\times0{,}0162$ | **−0,4081** |
| $b^{(1)}_1$ | 0,1 | $0{,}1 - 0{,}5\times(-0{,}0139)$ | **0,1069** |
| $b^{(1)}_2$ | −0,2 | $-0{,}2 - 0{,}5\times0{,}0162$ | **−0,2081** |
| $w^{(1)}_{12},\ w^{(1)}_{22}$ | 0,3 ; 0,8 | gradient nul | inchangés |

### 5.5 Vérification

Nouvelle propagation avant avec les poids mis à jour : $\hat{y} = \mathbf{0{,}6039}$ (avant : 0,5840) et $\mathcal{L} = \mathbf{0{,}0784}$ (avant : 0,0865).

✅ **La perte a baissé d'environ 9 %** en une seule itération. En répétant ce cycle sur les 4 exemples pendant des milliers d'époques, le réseau apprend le XOR.

**Interprétation :** le réseau a **renforcé** le neurone caché utile ($w^{(2)}_1$ ↑, $h_1$ plus actif) et **atténué** le neurone qui freinait la sortie ($w^{(2)}_2$ moins négatif, $h_2$ encore moins actif). C'est le principe du « partage des responsabilités » de la rétropropagation.

---

## 6. Implémentations

### 6.1 Courbe d'apprentissage

![mlp_perte](assets/mlp_perte.png)

**Lecture :** l'axe vertical est en échelle logarithmique. On voit d'abord un **plateau** (époques 0 à ~2 000) : le réseau cherche une bonne combinaison de neurones cachés. Ensuite la perte **chute brutalement**, puis elle continue de baisser lentement. Ce plateau est typique des sigmoïdes, qui saturent.

### 6.2 NumPy « from scratch » (XOR, réseau 2 → 4 → 1)

```python
import numpy as np

X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
y = np.array([[0], [1], [1], [0]], dtype=float)          # XOR

rng = np.random.default_rng(42)
W1 = rng.normal(0, 1, (2, 4)); b1 = np.zeros((1, 4))      # couche cachée : 4 neurones
W2 = rng.normal(0, 1, (4, 1)); b2 = np.zeros((1, 1))      # couche de sortie : 1 neurone
eta = 0.5
sigmoid = lambda z: 1 / (1 + np.exp(-z))

for epoque in range(10001):
    # ---- Propagation avant ----
    A1 = sigmoid(X @ W1 + b1)
    Y_hat = sigmoid(A1 @ W2 + b2)
    loss = np.mean((y - Y_hat) ** 2) / 2

    # ---- Rétropropagation ----
    d2 = (Y_hat - y) * Y_hat * (1 - Y_hat) / len(X)       # δ sortie
    d1 = (d2 @ W2.T) * A1 * (1 - A1)                      # δ cachée

    # ---- Descente de gradient ----
    W2 -= eta * A1.T @ d2;  b2 -= eta * d2.sum(axis=0, keepdims=True)
    W1 -= eta * X.T @ d1;   b1 -= eta * d1.sum(axis=0, keepdims=True)

    if epoque % 2000 == 0:
        print(f"Époque {epoque:5d} | perte = {loss:.4f}")

print("Prédictions :", Y_hat.round(3).ravel())
print("Classes     :", (Y_hat > 0.5).astype(int).ravel())

# Époque     0 | perte = 0.1387
# Époque  2000 | perte = 0.0721
# Époque  4000 | perte = 0.0074
# Époque  6000 | perte = 0.0023
# Époque  8000 | perte = 0.0013
# Époque 10000 | perte = 0.0008
# Prédictions : [0.026 0.957 0.961 0.051]
# Classes     : [0 1 1 0]   ✅ XOR appris
```

> [!NOTE]
> **Correspondance code ↔ formules**
> En code, les exemples sont rangés **en lignes**, donc on écrit `X @ W1` au lieu de $W^{(1)}\mathbf{x}$ (forme transposée).
> `d2` = $\delta^{(L)}$ (équation 1) · `d2 @ W2.T * A1*(1-A1)` = équation 2 · `A1.T @ d2` = équation 3 · `d.sum(...)` = équation 4.

### 6.3 Avec scikit-learn

```python
from sklearn.neural_network import MLPClassifier
clf = MLPClassifier(hidden_layer_sizes=(4,), activation="tanh",
                    solver="lbfgs", max_iter=1000, random_state=0)
clf.fit(X, y.ravel())
clf.predict(X)            # [0. 1. 1. 0.]  ✅
```

### 6.4 Avec PyTorch

```python
import torch, torch.nn as nn
model = nn.Sequential(nn.Linear(2, 4), nn.ReLU(), nn.Linear(4, 1), nn.Sigmoid())
opt, loss_fn = torch.optim.Adam(model.parameters(), lr=0.05), nn.BCELoss()
Xt, yt = torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)
for _ in range(1000):
    opt.zero_grad(); loss = loss_fn(model(Xt), yt)
    loss.backward()        # ← rétropropagation automatique (autograd)
    opt.step()             # ← descente de gradient

(model(Xt) > 0.5).int()    # → [0, 1, 1, 0] (avec ReLU et 4 neurones, le résultat peut dépendre de la graine)
```

---

## 7. Hyperparamètres et bonnes pratiques

| Hyperparamètre | Rôle | Valeurs usuelles / conseil |
|---|---|---|
| Nombre de couches cachées | Profondeur, donc niveau d'abstraction | 1 à 3 pour des données tabulaires |
| Neurones par couche | Capacité du modèle | 16 – 512, souvent en entonnoir (128 → 64 → 32) |
| Activation cachée | Non-linéarité | **ReLU** par défaut (Leaky ReLU, GELU) |
| *Taux d'apprentissage* $\eta$ | Taille des pas | 1e-3 avec Adam ; trop grand → diverge, trop petit → lent |
| Taille de batch | Exemples par mise à jour | 32 – 256 (mini-batch) |
| Époques | Passages sur les données | Arrêt anticipé (*early stopping*) sur la validation |
| Optimiseur | Variante de la descente de gradient | SGD + momentum, **Adam** |
| Régularisation | Limiter le *Surapprentissage* | Dropout, L2 (*weight decay*), early stopping |

> [!WARNING]
> **Pièges classiques**
> - **Données non normalisées** → gradients déséquilibrés. Standardiser les entrées (moyenne 0, écart-type 1).
> - **Gradient évanescent** (sigmoïde/tanh en profondeur) → utiliser ReLU, une bonne initialisation et la *batch normalization*.
> - **Surapprentissage** : perte d'entraînement ↓ mais perte de validation ↑ → régulariser, réduire le modèle, ajouter des données.
> - **Minima locaux / plateaux** : la perte d'un MLP n'est **pas convexe**. Le résultat dépend de l'initialisation (graine aléatoire).

---

## 8. Synthèse

| ✅ Forces | ⚠️ Limites |
|---|---|
| Approximateur universel de fonctions | Boîte noire, peu interprétable |
| Frontières non linéaires quelconques | Beaucoup d'hyperparamètres à régler |
| Brique de base de tout le deep learning (couches *Dense*) | Coûteux en données et en calcul |
| Entraînement générique (backprop + gradient) | Ignore la structure spatiale ou temporelle → *CNN* pour les images, *RNN* pour les séquences |

### Perceptron vs MLP

| | [Perceptron](perceptron.md) | **MLP** |
|---|---|---|
| Couches | 1 (sortie) | ≥ 1 couche cachée + sortie |
| Activation | Heaviside (non dérivable) | Sigmoïde, tanh, ReLU… (dérivables) |
| Frontière | Droite / hyperplan | Quelconque (courbe, plusieurs régions) |
| Apprentissage | Règle de Rosenblatt | Rétropropagation + descente de gradient |
| XOR | ❌ | ✅ |
| Sortie | 0 / 1 | Probabilités, valeurs réelles, multi-classes |

> [!NOTE]
> **À retenir**
> - **Propagation avant :** $\mathbf{z}^{(l)} = W^{(l)}\mathbf{a}^{(l-1)} + \mathbf{b}^{(l)}$, puis $\mathbf{a}^{(l)} = \varphi(\mathbf{z}^{(l)})$
> - **Rétropropagation :** $\boldsymbol{\delta}^{(L)} = \nabla_a\mathcal{L}\odot\varphi'(\mathbf{z}^{(L)})$, $\boldsymbol{\delta}^{(l)} = (W^{(l+1)})^\top\boldsymbol{\delta}^{(l+1)}\odot\varphi'(\mathbf{z}^{(l)})$
> - **Gradients :** $\partial\mathcal{L}/\partial W^{(l)} = \boldsymbol{\delta}^{(l)}(\mathbf{a}^{(l-1)})^\top$ et $\partial\mathcal{L}/\partial\mathbf{b}^{(l)} = \boldsymbol{\delta}^{(l)}$
> - **Mise à jour :** $\theta \leftarrow \theta - \eta\,\nabla_\theta\mathcal{L}$
> - La **non-linéarité** des couches cachées est ce qui permet de résoudre le XOR.

---

## 🔗 Notions liées
- [Perceptron](perceptron.md) (prérequis)
- [Fonction d'activation](fonction-activation.md) · [Fonction de perte](fonction-perte.md)
- [Rétropropagation](retropropagation.md) · [Descente de gradient](descente-gradient.md) · *Taux d'apprentissage*
- *Surapprentissage*
- *CNN* · *RNN*
- [Deep Learning - MOC](deep-learning-moc.md) · *Historique du projet Deep Learning*
