---
title: Lotka-Volterra
aliases: [Modèle proies-prédateurs, Équations de Lotka-Volterra, Dynamique proies-prédateurs]
tags: [concept, ecologie, systemes-dynamiques, ecosysteme]
type: concept
créé: 2026-10-27
---

# 🐇🦊 Modèle de Lotka-Volterra

> [!NOTE]
> **Définition**
> Le modèle de **Lotka-Volterra** décrit deux populations qui interagissent : des **proies** $x$ et des **prédateurs** $y$. Ce sont deux équations différentielles couplées, proposées indépendamment par Alfred Lotka (1925) et Vito Volterra (1926). Elles prédisent des **oscillations décalées** : les proies augmentent, puis les prédateurs, puis les proies s'effondrent, puis les prédateurs, et le cycle recommence.

Mise en pratique : [Écosystème - Étape 2 - Proies et prédateurs](etape2-proies-predateurs.md) · Projet : [Projet Écosystème - MOC](projet-ecosysteme-moc.md)

## 1. Les équations

$$
\frac{dx}{dt} = \underbrace{\alpha x}_{\text{naissances des proies}} - \underbrace{\beta x y}_{\text{proies mangées}}
\qquad
\frac{dy}{dt} = \underbrace{\delta x y}_{\text{prédateurs nourris}} - \underbrace{\gamma y}_{\text{mort des prédateurs}}
$$

| Paramètre | Sens | Équivalent dans le projet |
|-----------|------|---------------------------|
| $\alpha$ | croissance des proies sans prédateurs | graines mangées → énergie → reproduction |
| $\beta$ | efficacité de la chasse | vitesse, vision et réflexe de poursuite des prédateurs |
| $\delta$ | conversion des proies mangées en nouveaux prédateurs | `gain_repas`, `seuil_repro`, `energie_enfant` |
| $\gamma$ | mortalité des prédateurs | `cout_base`, `cout_mouvement`, `age_max` |

## 2. Ce que prédit le modèle
- **Équilibre** : $x^* = \gamma/\delta$ et $y^* = \alpha/\beta$.
- Autour de cet équilibre, les populations **tournent** : dans le diagramme de phase (proies en $x$, prédateurs en $y$), on obtient des **boucles fermées** parcourues dans le **sens anti-horaire**.
- **Le pic des prédateurs arrive après celui des proies** : il faut d'abord beaucoup de proies pour que les prédateurs se multiplient.

```mermaid
flowchart LR
    A["Beaucoup de proies"] -->|"les prédateurs mangent bien"| B["Les prédateurs se multiplient"]
    B -->|"surchasse"| C["Les proies s'effondrent"]
    C -->|"famine"| D["Les prédateurs meurent"]
    D -->|"plus de danger"| A
```

## 3. Variante logistique (proies limitées par la nourriture)
Dans le modèle de base, sans prédateurs, les proies croissent **à l'infini**. On ajoute donc une **capacité de charge** $K$ :
$$
\frac{dx}{dt} = \alpha x \left(1 - \frac{x}{K}\right) - \beta x y
$$
Avec cette limite, les oscillations ont tendance à **s'amortir** vers un équilibre stable. C'est le rôle de la **prairie à production fixe** de l'étape 2 : le sol produit un nombre fixe de graines par pas, donc il ne peut nourrir qu'un nombre limité de proies.

## 4. Limites et différences avec une simulation à agents
- Les équations supposent des populations **continues** et **bien mélangées**. Dans une simulation à agents, il y a peu d'individus, chacun à une position : le **hasard** et l'**espace** comptent. Des extinctions par malchance deviennent possibles.
- Les coefficients $\alpha, \beta, \gamma, \delta$ sont **fixes** dans le modèle. Dans le projet, ils **évoluent** : les cerveaux changent, donc l'efficacité de la chasse ($\beta$) et celle de la fuite changent au fil des générations. C'est la [Co-évolution](co-evolution.md).

## 5. Liens
- [Co-évolution](co-evolution.md) : quand les paramètres eux-mêmes évoluent
- [Neuroévolution](neuroevolution.md) : le moteur de l'évolution des cerveaux
- [Écosystème - Étape 2 - Proies et prédateurs](etape2-proies-predateurs.md)
