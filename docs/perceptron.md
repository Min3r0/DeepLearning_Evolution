---
title: Perceptron
aliases: [Perceptron de Rosenblatt, Perceptron simple, Neurone artificiel]
tags: [deep-learning, fondamentaux, classification, neurone]
type: fiche-concept
statut: complète
créé: 2026-10-08
liens: "[Deep Learning - MOC](deep-learning-moc.md)"
---






# 🧠 Le Perceptron

> [!NOTE]
> **En une phrase**
> Le **perceptron** est le plus simple des neurones artificiels : il calcule une **somme pondérée** de ses entrées, ajoute un **biais**, puis applique une **fonction seuil** pour répondre **0 ou 1**. C'est un **classifieur binaire linéaire** qui apprend ses poids à partir de ses erreurs.

**Navigation :** [Deep Learning - MOC](deep-learning-moc.md) · Précédent : *Neurone formel de McCulloch-Pitts* · Suivant : [Perceptron multicouche (MLP)](perceptron-multicouche-mlp.md)

---

## 1. Contexte historique

| Date | Événement |
|---|---|
| 1943 | McCulloch & Pitts proposent le *neurone formel* (poids fixés à la main, pas d'apprentissage). |
| 1949 | Donald Hebb : « les neurones qui s'activent ensemble se renforcent » → idée d'apprentissage par ajustement des connexions. |
| **1958** | **Frank Rosenblatt** invente le **Perceptron** : premier neurone qui **apprend ses poids** automatiquement. |
| 1969 | Minsky & Papert (*Perceptrons*) montrent qu'il ne peut pas résoudre le **XOR** → premier « hiver de l'IA ». |
| 1986 | Rumelhart, Hinton & Williams popularisent la [Rétropropagation](retropropagation.md) → les [perceptrons multicouches](perceptron-multicouche-mlp.md) lèvent la limite. |

> [!NOTE]
> **Inspiration biologique**
> | Neurone biologique | Perceptron |
> |---|---|
> | Dendrites (reçoivent les signaux) | Entrées $x_i$ |
> | Synapses (force de connexion) | Poids $w_i$ |
> | Corps cellulaire (intègre) | Somme pondérée $z$ |
> | Seuil de déclenchement | *Biais* $b$ + fonction seuil |
> | Axone (émet ou non) | Sortie $\hat{y} \in \{0,1\}$ |

---

## 2. Schéma du perceptron

![perceptron_schema](assets/perceptron_schema.png)

### Explication du schéma, étape par étape

1. **① Entrées $x_1 \dots x_n$** (cercles bleus) : ce sont les **caractéristiques** de l'exemple à classer (ex. : taille, poids, pixel…). Le vecteur d'entrée est $\mathbf{x} = (x_1, x_2, \dots, x_n)$.
2. **② Poids $w_1 \dots w_n$** (sur les flèches) : chaque entrée est multipliée par son poids. Un poids **grand et positif** = l'entrée pousse vers la classe 1 ; **négatif** = pousse vers la classe 0 ; **proche de 0** = entrée peu importante.
3. **Biais $b$** (nœud gris « 1 ») : une entrée fictive toujours égale à 1, de poids $b$. Il **décale le seuil** de décision (sans lui, la frontière passerait obligatoirement par l'origine). Voir *Biais*.
4. **③ Somme pondérée Σ** (cercle orange) : le neurone additionne tout → une valeur réelle $z$ appelée **pré-activation**.
5. **④ Activation** (boîte verte) : la [Fonction d'activation](fonction-activation.md) **échelon de Heaviside** transforme $z$ en décision binaire.
6. **⑤ Sortie $\hat{y}$** : la prédiction, **0 ou 1**.

### Version Mermaid (flux de données)

```mermaid
flowchart LR
    x1((x₁)) -- w₁ --> S
    x2((x₂)) -- w₂ --> S
    xn((xₙ)) -- wₙ --> S
    B((1)) -- b --> S
    S["Σ  z = w·x + b"] --> H{"z ≥ 0 ?"}
    H -- oui --> Y1["ŷ = 1"]
    H -- non --> Y0["ŷ = 0"]
```

---

## 3. Les formules

### 3.1 Somme pondérée (pré-activation)

$$
z = \sum_{i=1}^{n} w_i\,x_i + b = \mathbf{w}\cdot\mathbf{x} + b = \mathbf{w}^\top \mathbf{x} + b
$$

- $\mathbf{w}$ : vecteur des poids · $\mathbf{x}$ : vecteur d'entrée · $b$ : biais.
- $\mathbf{w}\cdot\mathbf{x}$ est un **produit scalaire** : il mesure à quel point $\mathbf{x}$ « va dans la direction » de $\mathbf{w}$.

> [!TIP]
> **Astuce du biais intégré**
> On écrit souvent $x_0 = 1$ et $w_0 = b$, ce qui donne la forme compacte $z = \sum_{i=0}^{n} w_i x_i$. Le biais devient un poids comme les autres.

### 3.2 Fonction d'activation : échelon de Heaviside

$$
\hat{y} = H(z) =
\begin{cases}
1 & \text{si } z \geq 0 \\
0 & \text{si } z < 0
\end{cases}
$$

![perceptron_heaviside](assets/perceptron_heaviside.png)

**Lecture du graphe :** tant que $z$ est négatif, la sortie reste à 0 ; dès que $z$ atteint 0, elle **saute** à 1. Il n'y a pas de valeur intermédiaire → la fonction **n'est pas dérivable** en 0 (et sa dérivée vaut 0 ailleurs). C'est pour cela qu'on ne peut pas entraîner le perceptron par [Descente de gradient](descente-gradient.md) classique, et qu'on utilise sa règle d'apprentissage propre.

> [!NOTE]
> **Variante**
> Certaines présentations utilisent la fonction **signe** : sortie $\in \{-1, +1\}$. Les formules sont identiques, seules les étiquettes changent.

### 3.3 Interprétation géométrique : la frontière de décision

L'équation

$$
\mathbf{w}\cdot\mathbf{x} + b = 0
$$

définit un **hyperplan** (une **droite** en 2D, un **plan** en 3D) qui coupe l'espace en deux :
- côté $\mathbf{w}\cdot\mathbf{x} + b \geq 0$ → classe **1**
- côté $\mathbf{w}\cdot\mathbf{x} + b < 0$ → classe **0**

En 2D : $w_1 x_1 + w_2 x_2 + b = 0 \;\Leftrightarrow\; x_2 = -\dfrac{w_1}{w_2}x_1 - \dfrac{b}{w_2}$

- Le vecteur $\mathbf{w}$ est **perpendiculaire** à la frontière et pointe vers la classe 1.
- Le biais $b$ **translate** la frontière (distance à l'origine $= |b| / \|\mathbf{w}\|$).

### 3.4 Règle d'apprentissage du perceptron (Rosenblatt)

Pour chaque exemple $(\mathbf{x}, y)$ :

$$
\text{erreur : } \quad e = y - \hat{y} \in \{-1,\ 0,\ +1\}
$$

$$
\boxed{\;w_i \leftarrow w_i + \eta\, e\, x_i \qquad\qquad b \leftarrow b + \eta\, e\;}
$$

- $\eta$ (*eta*) = *Taux d'apprentissage* (petit nombre positif, ex. 0,1).
- **Intuition des 3 cas :**

| Cas | $e$ | Effet sur les poids | Pourquoi |
|---|---|---|---|
| Bonne prédiction | 0 | Aucun changement | On ne corrige que les erreurs |
| Prédit 0 au lieu de 1 | +1 | $\mathbf{w}$ augmente de $\eta\mathbf{x}$ | $z$ était trop petit → on le fait monter pour cet $\mathbf{x}$ |
| Prédit 1 au lieu de 0 | −1 | $\mathbf{w}$ diminue de $\eta\mathbf{x}$ | $z$ était trop grand → on le fait baisser |

> [!IMPORTANT]
> **Pourquoi ça marche ?**
> Après une correction avec $e=+1$, la nouvelle valeur de $z$ pour le même $\mathbf{x}$ vaut $z + \eta(\|\mathbf{x}\|^2 + 1) > z$ : on se rapproche toujours de la bonne réponse.

### 3.5 Algorithme complet

```text
1. Initialiser w et b (zéros ou petites valeurs aléatoires), choisir η
2. Répéter (une passe sur toutes les données = une ÉPOQUE) :
       pour chaque exemple (x, y) :
           z  = w·x + b
           ŷ  = 1 si z ≥ 0 sinon 0
           e  = y − ŷ
           w  = w + η·e·x
           b  = b + η·e
3. Arrêter quand une époque complète ne produit aucune erreur
   (ou après un nombre maximal d'époques)
```

```mermaid
flowchart TD
    A[Initialiser w, b, η] --> B[Prendre l'exemple suivant x, y]
    B --> C["Calculer z = w·x + b puis ŷ = H(z)"]
    C --> D{"ŷ = y ?"}
    D -- oui --> F{Fin de l'époque ?}
    D -- non --> E["w ← w + η(y−ŷ)x<br/>b ← b + η(y−ŷ)"]
    E --> F
    F -- non --> B
    F -- oui --> G{"Erreurs dans l'époque ?"}
    G -- oui --> B
    G -- non --> H[✅ Convergence : modèle entraîné]
```

### 3.6 Théorème de convergence (Novikoff, 1962)

> [!TIP]
> **Garantie**
> Si les données sont **linéairement séparables**, l'algorithme du perceptron **converge en un nombre fini d'étapes**, quel que soit $\eta > 0$. Plus précisément, le nombre d'erreurs est borné par $\left(\dfrac{R}{\gamma}\right)^2$, avec $R$ = norme maximale des exemples et $\gamma$ = marge de la meilleure séparation.

> [!CAUTION]
> **Sinon…**
> Si les données **ne sont pas** linéairement séparables, l'algorithme **ne converge jamais** : les poids oscillent indéfiniment.

---

## 4. Exemple concret : apprendre la porte logique ET (AND)

### 4.1 Le problème

On veut que le perceptron apprenne la fonction **ET** : la sortie vaut 1 **seulement si les deux entrées valent 1**.

| $x_1$ | $x_2$ | $y$ (ET) |
|:-:|:-:|:-:|
| 0 | 0 | 0 |
| 0 | 1 | 0 |
| 1 | 0 | 0 |
| 1 | 1 | **1** |

> [!NOTE]
> **Analogie concrète**
> « J'accorde un prêt ($y=1$) **seulement si** le client a un CDI ($x_1=1$) **et** un apport ($x_2=1$). »

### 4.2 Paramètres de départ

- Poids initiaux : $w_1 = 0{,}3$ ; $w_2 = 0{,}4$
- Biais initial : $b = 0{,}1$
- Taux d'apprentissage : $\eta = 0{,}1$
- Activation : $\hat{y} = 1$ si $z \geq 0$, sinon 0

### 4.3 Époque 1 (calcul détaillé)

**Exemple 1 : $\mathbf{x} = (0,0)$, $y = 0$**
- $z = 0{,}3\times0 + 0{,}4\times0 + 0{,}1 = 0{,}1$ → $\hat{y} = 1$ ❌
- $e = 0 - 1 = -1$
- $w_1 = 0{,}3 + 0{,}1\times(-1)\times0 = 0{,}3$ ; $w_2 = 0{,}4$ ; $b = 0{,}1 + 0{,}1\times(-1) = 0{,}0$

**Exemple 2 : $\mathbf{x} = (0,1)$, $y = 0$**
- $z = 0{,}3\times0 + 0{,}4\times1 + 0 = 0{,}4$ → $\hat{y} = 1$ ❌
- $e = -1$
- $w_1 = 0{,}3$ ; $w_2 = 0{,}4 - 0{,}1 = 0{,}3$ ; $b = 0 - 0{,}1 = -0{,}1$

**Exemple 3 : $\mathbf{x} = (1,0)$, $y = 0$**
- $z = 0{,}3 + 0 - 0{,}1 = 0{,}2$ → $\hat{y} = 1$ ❌
- $e = -1$
- $w_1 = 0{,}3 - 0{,}1 = 0{,}2$ ; $w_2 = 0{,}3$ ; $b = -0{,}1 - 0{,}1 = -0{,}2$

**Exemple 4 : $\mathbf{x} = (1,1)$, $y = 1$**
- $z = 0{,}2 + 0{,}3 - 0{,}2 = 0{,}3$ → $\hat{y} = 1$ ✅
- $e = 0$ → aucun changement

➡️ Fin d'époque 1 : $w = (0{,}2;\ 0{,}3)$, $b = -0{,}2$ — **3 erreurs**.

### 4.4 Tableau récapitulatif de l'entraînement

| Époque | $\mathbf{x}$ | $y$ | $z$ | $\hat{y}$ | $e$ | $w_1$ | $w_2$ | $b$ |
|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| 1 | (0,0) | 0 | 0,1 | 1 | −1 | 0,3 | 0,4 | 0,0 |
| 1 | (0,1) | 0 | 0,4 | 1 | −1 | 0,3 | 0,3 | −0,1 |
| 1 | (1,0) | 0 | 0,2 | 1 | −1 | 0,2 | 0,3 | −0,2 |
| 1 | (1,1) | 1 | 0,3 | 1 | 0 | 0,2 | 0,3 | −0,2 |
| 2 | (0,0) | 0 | −0,2 | 0 | 0 | 0,2 | 0,3 | −0,2 |
| 2 | (0,1) | 0 | 0,1 | 1 | −1 | 0,2 | **0,2** | **−0,3** |
| 2 | (1,0) | 0 | −0,1 | 0 | 0 | 0,2 | 0,2 | −0,3 |
| 2 | (1,1) | 1 | 0,1 | 1 | 0 | 0,2 | 0,2 | −0,3 |
| 3 | (0,0) | 0 | −0,3 | 0 | 0 | 0,2 | 0,2 | −0,3 |
| 3 | (0,1) | 0 | −0,1 | 0 | 0 | 0,2 | 0,2 | −0,3 |
| 3 | (1,0) | 0 | −0,1 | 0 | 0 | 0,2 | 0,2 | −0,3 |
| 3 | (1,1) | 1 | 0,1 | 1 | 0 | 0,2 | 0,2 | −0,3 |

✅ **Époque 3 : 0 erreur → convergence.**
Modèle final : $\;w_1 = 0{,}2,\; w_2 = 0{,}2,\; b = -0{,}3$

### 4.5 Vérification et interprétation

$$
\hat{y} = H(0{,}2\,x_1 + 0{,}2\,x_2 - 0{,}3)
$$

- (0,0) → $z=-0{,}3$ → 0 ✔ · (0,1) → $-0{,}1$ → 0 ✔ · (1,0) → $-0{,}1$ → 0 ✔ · (1,1) → $+0{,}1$ → 1 ✔

**Frontière de décision :** $0{,}2x_1 + 0{,}2x_2 - 0{,}3 = 0 \iff x_1 + x_2 = 1{,}5$

![perceptron_frontieres](assets/perceptron_frontieres.png)

**Lecture du graphique de gauche :**
- Les **carrés rouges** sont la classe 0, le **rond bleu** la classe 1.
- La droite **grise pointillée** (poids initiaux) laisse tous les points du même côté → tout est prédit 1.
- La droite **orange** (après l'époque 1) a reculé mais laisse encore (0,1) du mauvais côté.
- La droite **verte** (finale) $x_1 + x_2 = 1{,}5$ isole parfaitement (1,1) dans la zone bleutée.
- On remarque que le perceptron s'arrête dès qu'**une** droite valable est trouvée, pas forcément la « meilleure » (celle qui maximise la marge, cf. *SVM*).

### 4.6 Implémentation Python (NumPy)

```python
import numpy as np

X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
y = np.array([0, 0, 0, 1])          # porte ET

w = np.array([0.3, 0.4])            # poids initiaux
b = 0.1                             # biais initial
eta = 0.1                           # taux d'apprentissage

heaviside = lambda z: 1 if z >= 0 else 0

for epoque in range(1, 20):
    erreurs = 0
    for xi, yi in zip(X, y):
        y_pred = heaviside(np.dot(w, xi) + b)
        e = yi - y_pred
        w = w + eta * e * xi
        b = b + eta * e
        erreurs += int(e != 0)
    print(f"Époque {epoque} : {erreurs} erreur(s) | w={w.round(2)}, b={b:.2f}")
    if erreurs == 0:
        break

# Époque 1 : 3 erreur(s) | w=[0.2 0.3], b=-0.20
# Époque 2 : 1 erreur(s) | w=[0.2 0.2], b=-0.30
# Époque 3 : 0 erreur(s) | w=[0.2 0.2], b=-0.30
```

> [!TIP]
> **Avec scikit-learn**
> ```python
> from sklearn.linear_model import Perceptron
> clf = Perceptron(eta0=0.1, max_iter=100).fit(X, y)
> clf.predict(X)   # array([0, 0, 0, 1])
> ```

---

## 5. Limite fondamentale : le problème du XOR

| $x_1$ | $x_2$ | XOR |
|:-:|:-:|:-:|
| 0 | 0 | 0 |
| 0 | 1 | 1 |
| 1 | 0 | 1 |
| 1 | 1 | 0 |

Sur le graphique de droite ci-dessus, les classes sont **en diagonale** : **aucune droite** ne peut séparer les ronds bleus des carrés rouges. Le XOR n'est **pas linéairement séparable**, donc le perceptron simple **ne peut pas l'apprendre** (il boucle sans fin).

> [!NOTE]
> **Démonstration rapide**
> Il faudrait : $b < 0$ (pour (0,0)), $w_2 + b \ge 0$, $w_1 + b \ge 0$ et $w_1 + w_2 + b < 0$.
> En additionnant les 2ᵉ et 3ᵉ : $w_1 + w_2 + 2b \ge 0$, donc $w_1 + w_2 + b \ge -b > 0$ → contradiction avec la 4ᵉ. ∎

**Solution :** empiler plusieurs couches de neurones avec des activations non linéaires → [Perceptron multicouche (MLP)](perceptron-multicouche-mlp.md), entraîné par [Rétropropagation](retropropagation.md).

---

## 6. Synthèse

| ✅ Forces | ⚠️ Limites |
|---|---|
| Très simple, rapide, interprétable | Uniquement des frontières **linéaires** |
| Apprentissage en ligne (exemple par exemple) | Ne converge pas si données non séparables |
| Convergence garantie si séparable | Sortie binaire, pas de probabilité |
| Brique de base de tous les réseaux de neurones | Activation non dérivable → pas de gradient |

### Perceptron vs modèles voisins

| Modèle | Activation | Apprentissage | Sortie |
|---|---|---|---|
| **Perceptron** | Heaviside | Règle de Rosenblatt (sur les erreurs) | 0 / 1 |
| *Adaline* | Identité (pendant l'entraînement) | Descente de gradient sur l'erreur quadratique | réel → seuillé |
| *Régression logistique* | Sigmoïde | Descente de gradient (log-loss) | probabilité |
| [Perceptron multicouche (MLP)](perceptron-multicouche-mlp.md) | ReLU, sigmoïde, tanh… | Rétropropagation | quelconque |

> [!NOTE]
> **À retenir**
> - $z = \mathbf{w}\cdot\mathbf{x} + b$ puis $\hat{y} = H(z)$
> - Mise à jour : $\mathbf{w} \leftarrow \mathbf{w} + \eta(y-\hat{y})\mathbf{x}$, $\;b \leftarrow b + \eta(y-\hat{y})$
> - Frontière = hyperplan $\mathbf{w}\cdot\mathbf{x} + b = 0$
> - Converge **si et seulement si** les données sont linéairement séparables (AND ✅, XOR ❌)

---

## 🔗 Notions liées
- *Neurone formel de McCulloch-Pitts*
- [Fonction d'activation](fonction-activation.md)
- *Biais* · *Taux d'apprentissage*
- [Descente de gradient](descente-gradient.md) · [Rétropropagation](retropropagation.md)
- [Perceptron multicouche (MLP)](perceptron-multicouche-mlp.md)
- *Adaline* · *Régression logistique* · *SVM*
- *Historique du projet Deep Learning*
