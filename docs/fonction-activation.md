---
title: Fonction d'activation
aliases: [Fonctions d'activation, Activation, Activation function, φ, Non-linéarité]
tags: [deep-learning, fondamentaux, activation, neurone]
type: fiche-concept
statut: complète
créé: 2026-10-08
prérequis: "[Perceptron](perceptron.md), [Perceptron multicouche (MLP)](perceptron-multicouche-mlp.md)"
liens: "[Deep Learning - MOC](deep-learning-moc.md)"
---

# ⚡ Les fonctions d'activation

> [!NOTE]
> **En une phrase**
> Une **fonction d'activation** $\varphi$ est la fonction qu'un neurone applique à sa somme pondérée $z = \mathbf{w}\cdot\mathbf{x} + b$ pour produire sa sortie $a = \varphi(z)$. Elle apporte la **non-linéarité** sans laquelle un réseau, même très profond, ne serait qu'un **modèle linéaire**. Sa **dérivée** $\varphi'$ décide de la façon dont le gradient circule pendant la [Rétropropagation](retropropagation.md).

**Navigation :** [Deep Learning - MOC](deep-learning-moc.md) · Prérequis : [Perceptron](perceptron.md), [Perceptron multicouche (MLP)](perceptron-multicouche-mlp.md) · Suite : [Rétropropagation](retropropagation.md), [Fonction de perte](fonction-perte.md)

---

## 1. Où se situe la fonction d'activation ?

```mermaid
flowchart LR
    x1((x₁)) -- w₁ --> S
    x2((x₂)) -- w₂ --> S
    xn((xₙ)) -- wₙ --> S
    B((1)) -- b --> S
    S["Σ<br/>z = w·x + b<br/>(partie linéaire)"] --> F["⚡ φ(z)<br/>(partie NON linéaire)"]
    F --> A(("a = φ(z)"))
    style F fill:#fef3c7,stroke:#b45309,stroke-width:3px
```

Chaque neurone fait **deux opérations** :
1. une **combinaison linéaire** $z = \sum_i w_i x_i + b$, qui pondère et additionne ;
2. une **activation** $a = \varphi(z)$, qui « tord » le résultat.

À l'échelle d'une couche : $\mathbf{a}^{(l)} = \varphi\!\left(W^{(l)}\mathbf{a}^{(l-1)} + \mathbf{b}^{(l)}\right)$, où $\varphi$ s'applique **élément par élément**. Seule la softmax fait exception : elle agit sur le vecteur entier.

> [!NOTE]
> **Origine biologique**
> Un neurone biologique « décharge » seulement si son excitation dépasse un seuil. Le premier modèle d'activation, l'échelon de Heaviside du [Perceptron](perceptron.md), imitait ce **tout-ou-rien**. Les fonctions modernes sont des versions **lissées et dérivables** de cette idée.

---

## 2. Pourquoi faut-il une non-linéarité ?

### 2.1 La démonstration

Prenons deux couches **sans activation**, c'est-à-dire avec $\varphi(z) = z$ :

$$
\mathbf{a}^{(2)} = W^{(2)}\big(W^{(1)}\mathbf{x} + \mathbf{b}^{(1)}\big) + \mathbf{b}^{(2)}
= \underbrace{W^{(2)}W^{(1)}}_{W'}\,\mathbf{x} + \underbrace{W^{(2)}\mathbf{b}^{(1)} + \mathbf{b}^{(2)}}_{\mathbf{b}'}
$$

On obtient $W'\mathbf{x} + \mathbf{b}'$ : **une seule couche linéaire**. Cela reste vrai quel que soit le nombre de couches empilées, car une composition de fonctions linéaires est linéaire.

> [!WARNING]
> **Conséquence**
> Sans activation non linéaire, un réseau de 100 couches n'est pas plus expressif qu'une *Régression logistique* : il ne trace que des **droites ou hyperplans**.

### 2.2 La preuve par l'expérience

Même architecture (MLP 2 → 16 → 16 → 1) et mêmes données (deux cercles concentriques). Seule l'activation des couches cachées change :

![fa_non_linearite](assets/fa_non_linearite.png)

**Lecture du graphique :**
- **Identité** (gauche) : le réseau ne peut tracer qu'**une droite** et coupe les cercles en deux au hasard. **51 % de précision**, soit le niveau du hasard.
- **Tanh** (milieu) : la frontière (trait noir) devient **un cercle lisse** qui isole parfaitement la classe bleue. **100 %**.
- **ReLU** (droite) : la frontière est un **polygone**, car ReLU est linéaire par morceaux et chaque neurone ajoute un « pli ». **100 %**.

Avec plus de neurones ReLU, le polygone peut approcher n'importe quelle forme. C'est l'idée du **théorème d'approximation universelle** (voir [Perceptron multicouche (MLP)](perceptron-multicouche-mlp.md)).

---

## 3. Les qualités recherchées

| Propriété | Pourquoi c'est utile | Exemples qui l'ont / ne l'ont pas |
|---|---|---|
| **Non linéaire** | Permet des frontières complexes | Toutes sauf l'identité |
| **Dérivable** (presque partout) | Indispensable pour la [Descente de gradient](descente-gradient.md) | ❌ Heaviside · ✅ les autres |
| **Non saturante** | La dérivée ne tend pas vers 0 → pas de gradient évanescent | ✅ ReLU, GELU · ❌ sigmoïde, tanh |
| **Centrée sur 0** | Sorties de moyenne ≈ 0 → mises à jour moins « en zigzag » | ✅ tanh, ELU · ❌ sigmoïde, ReLU |
| **Peu coûteuse** | Calculée des milliards de fois | ✅ ReLU (un simple max) · ❌ GELU, SELU (exp, erf) |
| **Monotone** | Surface de perte plus simple | ✅ ReLU, tanh · ❌ GELU, Swish (léger creux négatif) |
| **Image adaptée** | Sortie interprétable | Sigmoïde → probabilité ; softmax → distribution |

---

## 4. Catalogue des fonctions d'activation

![fa_catalogue](assets/fa_catalogue.png)

**Comment lire le catalogue :** le **trait bleu** est la fonction $\varphi(z)$ et les **tirets rouges** sa dérivée $\varphi'(z)$. La dérivée est **le plus important pour l'apprentissage** : c'est le coefficient par lequel le gradient est multiplié quand il traverse le neurone. Si les tirets rouges sont proches de 0, le neurone **n'apprend plus**. L'encadré donne l'**image** (valeurs possibles de la sortie).

### 4.1 Heaviside (échelon) — *historique*

$$
H(z) = \begin{cases} 1 & z \ge 0 \\ 0 & z < 0 \end{cases} \qquad H'(z) = 0 \ (z \ne 0)
$$

- Utilisée par le [Perceptron](perceptron.md) de Rosenblatt.
- ❌ Dérivée nulle partout : **aucun gradient**, donc inutilisable avec la rétropropagation.

### 4.2 Identité (linéaire)

$$
\varphi(z) = z \qquad \varphi'(z) = 1
$$

- ✅ Utilisée en **sortie de régression** (prédire un prix, une température…).
- ❌ Jamais dans les couches cachées (voir §2).

### 4.3 Sigmoïde (logistique)

$$
\sigma(z) = \frac{1}{1 + e^{-z}} \qquad \sigma'(z) = \sigma(z)\,\big(1 - \sigma(z)\big) \le 0{,}25
$$

- Écrase tout réel dans $]0 ; 1[$, ce qui se lit comme une **probabilité**.
- ✅ **Sortie de classification binaire** et **portes** des *LSTM*/GRU.
- ❌ **Saturation** : pour $|z| > 4$, $\sigma' \approx 0$. Sa dérivée **ne dépasse jamais 0,25**, d'où le gradient évanescent (§5).
- ❌ Non centrée (sorties toujours > 0) et calcul d'une exponentielle.

### 4.4 Tangente hyperbolique (tanh)

$$
\tanh(z) = \frac{e^{z} - e^{-z}}{e^{z} + e^{-z}} = 2\sigma(2z) - 1 \qquad \tanh'(z) = 1 - \tanh^2(z) \le 1
$$

- Une sigmoïde **recentrée et étirée** dans $]-1 ; 1[$.
- ✅ **Centrée sur 0** et dérivée max = 1 (4× plus que la sigmoïde). Classique dans les *RNN*.
- ❌ Sature elle aussi aux extrémités.

### 4.5 ReLU (*Rectified Linear Unit*) — ⭐ le standard

$$
\mathrm{ReLU}(z) = \max(0, z) \qquad \mathrm{ReLU}'(z) = \begin{cases} 1 & z > 0 \\ 0 & z < 0 \end{cases}
$$

- ✅ **Pas de saturation** pour $z > 0$ (dérivée = 1, le gradient passe intact).
- ✅ Très **rapide** (une simple comparaison) et produit une **activation creuse** (beaucoup de zéros, donc efficace).
- ✅ A rendu possible l'entraînement des réseaux profonds (AlexNet, 2012).
- ❌ **Neurones morts** (*dying ReLU*) : si $z < 0$ pour toutes les données, le gradient vaut 0 pour toujours et le neurone ne réapprend jamais. C'est fréquent avec un *Taux d'apprentissage* trop grand.
- ❌ Non dérivable en 0 (en pratique, on prend $\mathrm{ReLU}'(0) = 0$).

### 4.6 Leaky ReLU et PReLU

$$
\mathrm{LeakyReLU}(z) = \begin{cases} z & z > 0 \\ \alpha z & z \le 0 \end{cases} \quad (\alpha \approx 0{,}01) \qquad \varphi'(z) = \begin{cases} 1 \\ \alpha \end{cases}
$$

- Laisse **« fuir »** une petite pente pour $z < 0$, ce qui évite les neurones morts.
- **PReLU** : $\alpha$ n'est plus fixé mais **appris** par le réseau.

### 4.7 ELU et SELU

$$
\mathrm{ELU}(z) = \begin{cases} z & z > 0 \\ \alpha\,(e^{z} - 1) & z \le 0 \end{cases}
\qquad
\mathrm{SELU}(z) = \lambda\,\mathrm{ELU}_{\alpha}(z),\ \ \lambda \approx 1{,}0507,\ \alpha \approx 1{,}6733
$$

- **ELU** : partie négative **lisse** qui sature vers $-\alpha$, ce qui donne des sorties de moyenne proche de 0. Elle converge souvent plus vite que ReLU.
- **SELU** : constantes choisies pour que les activations s'**auto-normalisent** (moyenne 0, variance 1). Elle exige l'initialisation *LeCun normal* et des couches denses.

### 4.8 GELU (*Gaussian Error Linear Unit*) — ⭐ standard des Transformers

$$
\mathrm{GELU}(z) = z\,\Phi(z) = \frac{z}{2}\left[1 + \mathrm{erf}\!\left(\frac{z}{\sqrt{2}}\right)\right] \approx 0{,}5z\left(1 + \tanh\!\left[\sqrt{2/\pi}\,(z + 0{,}0447z^3)\right]\right)
$$

- $\Phi$ est la fonction de répartition de la loi normale. On peut la voir comme une ReLU **lisse et probabiliste** : $z$ est conservé avec une probabilité $\Phi(z)$.
- ✅ Utilisée dans **BERT, GPT, ViT** et la plupart des *Transformers*.
- ❌ Plus coûteuse, et légèrement non monotone (creux minimal ≈ −0,17).

### 4.9 Swish / SiLU et Mish

$$
\mathrm{Swish}(z) = z\,\sigma(\beta z) \ \ (\mathrm{SiLU} : \beta = 1) \qquad \mathrm{Mish}(z) = z\,\tanh\!\big(\mathrm{softplus}(z)\big)
$$

- Découverte par **recherche automatique** (Google, 2017). Lisse et non monotone.
- ✅ Souvent un peu meilleure que ReLU dans les réseaux profonds (EfficientNet, LLaMA via **SwiGLU**, YOLO avec Mish).

### 4.10 Softplus

$$
\mathrm{softplus}(z) = \ln(1 + e^{z}) \qquad \mathrm{softplus}'(z) = \sigma(z)
$$

- Une version **lisse de ReLU**, toujours positive. Sert à produire des quantités qui doivent être > 0 (écart-type, variance…).

### 4.11 Softmax — *activation de sortie multi-classes*

$$
\mathrm{softmax}(\mathbf{z})_i = \frac{e^{z_i}}{\sum_{k=1}^{K} e^{z_k}} \qquad \frac{\partial\,\mathrm{softmax}_i}{\partial z_j} = s_i(\delta_{ij} - s_j)
$$

- Transforme un vecteur de $K$ scores (*logits*) en **distribution de probabilités** : chaque valeur est dans $]0 ; 1[$ et leur somme vaut 1.
- ✅ **Sortie de toute classification à $K$ classes**, associée à l'**entropie croisée**. Ensemble, elles donnent un gradient très simple : $\hat{\mathbf{y}} - \mathbf{y}$.
- C'est aussi le cœur du **mécanisme d'attention** des *Transformers*.

> [!TIP]
> **Stabilité numérique**
> $e^{1000}$ dépasse la capacité d'un nombre flottant. On calcule donc $\mathrm{softmax}(\mathbf{z} - \max\mathbf{z})$, qui donne **le même résultat** mathématiquement.

### 4.12 Tableau récapitulatif

| Fonction | Formule | Image | $\varphi'$ max | Centrée | Sature | Usage principal |
|---|---|---|:-:|:-:|:-:|---|
| Heaviside | $\mathbb{1}_{z\ge0}$ | {0, 1} | 0 | ❌ | — | Perceptron (historique) |
| Identité | $z$ | ℝ | 1 | ✅ | ❌ | Sortie régression |
| Sigmoïde | $1/(1+e^{-z})$ | ]0 ; 1[ | 0,25 | ❌ | ✅ | Sortie binaire, portes LSTM |
| Tanh | $\tanh z$ | ]−1 ; 1[ | 1 | ✅ | ✅ | RNN, couches cachées (ancien) |
| **ReLU** | $\max(0,z)$ | [0 ; +∞[ | 1 | ❌ | ½ (z<0) | **Couches cachées (défaut)**, CNN |
| Leaky ReLU | $\max(\alpha z, z)$ | ℝ | 1 | ≈ | ❌ | Éviter les neurones morts, GAN |
| ELU | $z$ ou $\alpha(e^z-1)$ | ]−α ; +∞[ | 1 | ≈ | ½ | Réseaux denses profonds |
| SELU | $\lambda\,\mathrm{ELU}$ | ]−1,76 ; +∞[ | ≈1,76 | ✅ | ½ | Réseaux auto-normalisants |
| **GELU** | $z\,\Phi(z)$ | ≈[−0,17 ; +∞[ | ≈1,13 | ≈ | ½ | **Transformers** (BERT, GPT) |
| Swish/SiLU | $z\,\sigma(z)$ | ≈[−0,28 ; +∞[ | ≈1,1 | ≈ | ½ | EfficientNet, LLaMA (SwiGLU) |
| Softplus | $\ln(1+e^z)$ | ]0 ; +∞[ | 1 | ❌ | ½ | Sorties strictement positives |
| **Softmax** | $e^{z_i}/\sum e^{z_k}$ | simplexe | — | — | ✅ | **Sortie multi-classes**, attention |

---

## 5. Le problème du gradient évanescent (*vanishing gradient*)

### 5.1 L'origine du problème

Pendant la [Rétropropagation](retropropagation.md), l'erreur d'une couche s'obtient en multipliant par la dérivée de l'activation :

$$
\boldsymbol{\delta}^{(l)} = \left(W^{(l+1)}\right)^{\!\top}\boldsymbol{\delta}^{(l+1)} \odot \varphi'\!\left(\mathbf{z}^{(l)}\right)
$$

Pour remonter de la sortie jusqu'à la couche 1, on traverse **toutes** les couches, donc le gradient contient un **produit** de $L$ dérivées :

$$
\frac{\partial \mathcal{L}}{\partial W^{(1)}} \;\propto\; \prod_{l=1}^{L} \varphi'\!\left(z^{(l)}\right)\cdot W^{(l)} \cdots
$$

- Avec la **sigmoïde**, $\varphi' \le 0{,}25$, donc après 10 couches : $0{,}25^{10} \approx \mathbf{9{,}5 \times 10^{-7}}$. Le gradient **disparaît**.
- Avec **ReLU** (pour $z > 0$), $\varphi' = 1$, donc $1^{10} = 1$ : le gradient **est préservé**.

### 5.2 Visualisation

![fa_gradient_evanescent](assets/fa_gradient_evanescent.png)

**Lecture du graphique :**
- **Gauche (théorie)** : l'axe vertical est **logarithmique**. La courbe rouge (sigmoïde) perd un facteur 4 à chaque couche, soit 10⁻¹² après 20 couches. La courbe verte (ReLU) reste à 1.
- **Droite (expérience réelle)** : réseau de 10 couches × 64 neurones. On mesure la taille moyenne du gradient des poids **couche par couche** (couche 1 = la plus éloignée de la sortie).
  - **Sigmoïde** (rouge) : gradient ≈ 0,12 près de la sortie mais ≈ **1,5 × 10⁻⁸** à la couche 1, soit **7,5 millions de fois plus petit**. Les premières couches **n'apprennent quasiment pas**.
  - **Tanh** (orange) avec une bonne initialisation (Xavier) : gradient **stable** autour de 10⁻².
  - **ReLU** (vert) avec l'initialisation He : gradient **stable et élevé** dans toutes les couches.

> [!IMPORTANT]
> **Les remèdes**
> 1. Utiliser **ReLU** ou ses variantes (GELU, Leaky ReLU…) dans les couches cachées.
> 2. Choisir l'**initialisation adaptée** à l'activation : **Xavier/Glorot** pour sigmoïde et tanh, **He** pour la famille ReLU.
> 3. Ajouter de la **normalisation** (*Batch Norm*, *Layer Norm*).
> 4. Ajouter des **connexions résiduelles** (ResNet), qui créent une « autoroute » pour le gradient.
>
> Le problème inverse, le **gradient explosif** (produit > 1), se traite par le *gradient clipping*.

---

## 6. Exemples concrets

### 6.1 Un même neurone, différentes activations

Neurone avec $\mathbf{x} = (2 ; 1)$, $\mathbf{w} = (0{,}5 ; -1{,}5)$, $b = 0$ :
$$
z = 0{,}5\times2 + (-1{,}5)\times1 + 0 = -0{,}5
$$

On calcule la sortie et la dérivée pour cette valeur, puis pour d'autres valeurs de $z$ :

| $z$ | Sigmoïde | Tanh | ReLU | Leaky ReLU (0,01) | ELU | GELU | Swish | Softplus |
|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| −2 | 0,1192 | −0,9640 | 0 | −0,0200 | −0,8647 | −0,0455 | −0,2384 | 0,1269 |
| **−0,5** | **0,3775** | **−0,4621** | **0** | **−0,0050** | **−0,3935** | **−0,1543** | **−0,1888** | **0,4741** |
| 0 | 0,5000 | 0 | 0 | 0 | 0 | 0 | 0 | 0,6931 |
| 1,5 | 0,8176 | 0,9051 | 1,5 | 1,5 | 1,5 | 1,3998 | 1,2264 | 1,7014 |

**Dérivées** (= part du gradient qui traverse le neurone) :

| $z$ | $\sigma'$ | $\tanh'$ | $\mathrm{ReLU}'$ |
|:-:|:-:|:-:|:-:|
| −2 | 0,1050 | 0,0707 | 0 |
| **−0,5** | **0,2350** | **0,7864** | **0** |
| 0 | 0,2500 | 1,0000 | 0 |
| 1,5 | 0,1491 | 0,1807 | **1** |

**Ce qu'on observe :**
- Pour $z = -0{,}5$, **ReLU renvoie 0** : le neurone est éteint et **ne transmet aucun gradient** sur cet exemple. Leaky ReLU, ELU et GELU laissent passer un petit signal négatif.
- Pour $z = 1{,}5$, ReLU transmet **100 %** du gradient, contre seulement **15 %** pour la sigmoïde et **18 %** pour tanh, qui commencent déjà à saturer.
- Tanh est **antisymétrique** : $\tanh(-z) = -\tanh(z)$. Ses sorties sont centrées sur 0.

### 6.2 Softmax pas à pas : classifier une image

La dernière couche d'un réseau qui reconnaît **chat / chien / oiseau** produit les logits $\mathbf{z} = (2{,}0 ;\ 1{,}0 ;\ 0{,}1)$.

1. **Exponentielles :** $e^{2{,}0} = 7{,}3891$ ; $e^{1{,}0} = 2{,}7183$ ; $e^{0{,}1} = 1{,}1052$
2. **Somme :** $7{,}3891 + 2{,}7183 + 1{,}1052 = 11{,}2125$
3. **Division :**
   - chat : $7{,}3891 / 11{,}2125 = \mathbf{0{,}659}$
   - chien : $2{,}7183 / 11{,}2125 = \mathbf{0{,}242}$
   - oiseau : $1{,}1052 / 11{,}2125 = \mathbf{0{,}099}$
4. **Vérification :** $0{,}659 + 0{,}242 + 0{,}099 = 1$ ✔

![fa_softmax](assets/fa_softmax.png)

**Lecture :** l'écart entre les logits (2,0 contre 1,0, soit 1 point) devient un **rapport** de probabilités ($e^1 \approx 2{,}7$ fois plus probable). La softmax **amplifie** les différences tout en gardant l'ordre. Le réseau prédit « **chat** » avec 65,9 % de confiance.

### 6.3 Gradient évanescent en chiffres

Réseau de 5 couches cachées sigmoïdes, dans le meilleur cas où chaque neurone est à $z = 0$ (dérivée maximale 0,25) :
$$
0{,}25^5 = 0{,}000977 \approx \frac{1}{1024}
$$
Rien qu'à cause des dérivées, le gradient qui arrive à la première couche est **environ 1 000 fois** plus faible qu'en sortie (et bien plus dès que les neurones saturent). Avec $\eta = 0{,}01$, la première couche évolue donc 1 000 fois plus lentement que la dernière. Avec ReLU, ce facteur vaut **1**.

---

## 7. Comment choisir ?

```mermaid
flowchart TD
    Q{"Quelle couche ?"} -->|Couche cachée| H{"Type de réseau ?"}
    Q -->|Couche de sortie| O{"Quelle tâche ?"}
    H -->|"MLP / CNN classique"| R["✅ ReLU<br/>(+ init. He)"]
    H -->|Transformer / LLM| G["✅ GELU ou SwiGLU"]
    H -->|RNN / LSTM| T["✅ tanh (+ sigmoïde pour les portes)"]
    R --> D{"Beaucoup de<br/>neurones morts ?"}
    D -->|oui| L["→ Leaky ReLU / ELU / GELU"]
    O -->|Régression| I["Identité (linéaire)"]
    O -->|Régression > 0| SP["Softplus / ReLU"]
    O -->|Classification binaire<br/>ou multi-label| S["Sigmoïde + entropie croisée binaire"]
    O -->|Classification multi-classes| SM["Softmax + entropie croisée"]
```

> [!NOTE]
> **Règle simple**
> - **Couches cachées** : commencer par **ReLU**. Passer à **GELU/Swish** pour les architectures modernes, ou à **Leaky ReLU** en cas de neurones morts.
> - **Sortie** : elle dépend de la **tâche** et de la [Fonction de perte](fonction-perte.md) (identité ↔ MSE, sigmoïde ↔ BCE, softmax ↔ entropie croisée).
> - **Éviter** sigmoïde et tanh dans les couches cachées des réseaux profonds.

---

## 8. Implémentations

### 8.1 NumPy (fonctions + dérivées)

```python
import numpy as np
from math import erf, sqrt

def sigmoid(z):     return 1 / (1 + np.exp(-z))
def d_sigmoid(z):   s = sigmoid(z); return s * (1 - s)
def tanh(z):        return np.tanh(z)
def d_tanh(z):      return 1 - np.tanh(z) ** 2
def relu(z):        return np.maximum(0, z)
def d_relu(z):      return (z > 0).astype(float)
def leaky_relu(z, a=0.01):   return np.where(z > 0, z, a * z)
def d_leaky_relu(z, a=0.01): return np.where(z > 0, 1.0, a)
def elu(z, a=1.0):  return np.where(z > 0, z, a * (np.exp(z) - 1))
def gelu(z):        return 0.5 * z * (1 + np.vectorize(erf)(z / sqrt(2)))
def swish(z):       return z * sigmoid(z)
def softmax(z):
    e = np.exp(z - np.max(z))          # stabilité numérique
    return e / e.sum()

z = np.array([-2.0, -0.5, 0.0, 1.5])
for f in [sigmoid, d_sigmoid, tanh, d_tanh, relu, d_relu, leaky_relu, elu, gelu, swish]:
    print(f"{f.__name__:11s}", f(z).round(4))
print("softmax    ", softmax(np.array([2.0, 1.0, 0.1])).round(4))

# sigmoid     [0.1192 0.3775 0.5    0.8176]
# d_sigmoid   [0.105  0.235  0.25   0.1491]
# tanh        [-0.964  -0.4621  0.      0.9051]
# d_tanh      [0.0707 0.7864 1.     0.1807]
# relu        [0.  0.  0.  1.5]
# d_relu      [0. 0. 0. 1.]
# leaky_relu  [-0.02  -0.005  0.     1.5  ]
# elu         [-0.8647 -0.3935  0.      1.5   ]
# gelu        [-0.0455 -0.1543  0.      1.3998]
# swish       [-0.2384 -0.1888  0.      1.2264]
# softmax     [0.659  0.2424 0.0986]
```

### 8.2 Équivalents dans les frameworks

| Fonction | PyTorch (`torch.nn`) | Keras (`activation=`) | scikit-learn `MLPClassifier` |
|---|---|---|---|
| Identité | `nn.Identity()` | `"linear"` | `"identity"` |
| Sigmoïde | `nn.Sigmoid()` | `"sigmoid"` | `"logistic"` |
| Tanh | `nn.Tanh()` | `"tanh"` | `"tanh"` |
| ReLU | `nn.ReLU()` | `"relu"` | `"relu"` (défaut) |
| Leaky ReLU | `nn.LeakyReLU(0.01)` | `keras.layers.LeakyReLU()` | — |
| ELU / SELU | `nn.ELU()` / `nn.SELU()` | `"elu"` / `"selu"` | — |
| GELU | `nn.GELU()` | `"gelu"` | — |
| Swish/SiLU | `nn.SiLU()` | `"swish"` | — |
| Softplus | `nn.Softplus()` | `"softplus"` | — |
| Softmax | `nn.Softmax(dim=1)` | `"softmax"` | automatique en sortie |

> [!WARNING]
> **Piège PyTorch**
> `nn.CrossEntropyLoss` **inclut déjà** la softmax, et `nn.BCEWithLogitsLoss` **inclut déjà** la sigmoïde. Il **ne faut pas** les rajouter en sortie du modèle, sinon on les applique deux fois.

---

## 9. Synthèse

> [!NOTE]
> **À retenir**
> - **Rôle :** $a = \varphi(z)$ apporte la **non-linéarité**. Sans elle, un réseau profond reste un modèle linéaire.
> - **Ce qui compte pour l'apprentissage :** la **dérivée** $\varphi'$, multipliée couche après couche pendant la rétropropagation.
> - **Sigmoïde / tanh** saturent : $\varphi' \to 0$, d'où le **gradient évanescent** ($0{,}25^{10} \approx 10^{-6}$).
> - **ReLU** $= \max(0,z)$ : dérivée 1 pour $z > 0$, rapide. C'est le **standard des couches cachées**. Défaut : neurones morts, corrigé par **Leaky ReLU, ELU ou GELU**.
> - **GELU / Swish** : versions lisses de ReLU, standards des **Transformers** et LLM.
> - **Sortie :** identité (régression), sigmoïde (binaire), softmax (multi-classes).
> - **Associer** l'activation à son initialisation : Xavier ↔ sigmoïde/tanh, He ↔ ReLU.

### Chronologie

| Année | Fonction | Apport |
|---|---|---|
| 1943 / 1958 | Heaviside | Neurone formel, [Perceptron](perceptron.md) |
| 1986 | Sigmoïde, tanh | Dérivables, d'où la [Rétropropagation](retropropagation.md) et le [MLP](perceptron-multicouche-mlp.md) |
| 2010–2012 | **ReLU** | Réseaux profonds entraînables (AlexNet) |
| 2013–2015 | Leaky ReLU, PReLU, ELU | Corrigent les neurones morts |
| 2016–2017 | GELU, SELU, Swish | Lissage, auto-normalisation |
| 2018+ | GELU, SwiGLU | Standards des Transformers et LLM |

---

## 🔗 Notions liées
- [Perceptron](perceptron.md) · [Perceptron multicouche (MLP)](perceptron-multicouche-mlp.md)
- [Rétropropagation](retropropagation.md) · [Descente de gradient](descente-gradient.md) · *Taux d'apprentissage*
- [Fonction de perte](fonction-perte.md) · *Régression logistique*
- *RNN* · *LSTM* · *Transformer* · *CNN*
- [Deep Learning - MOC](deep-learning-moc.md) · *Historique du projet Deep Learning*
