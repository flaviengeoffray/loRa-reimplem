
## Répartition des Rôles (Proposition)

### 1. Eugenie Beauvillain : Contexte & Problématique
- **Le Fine-Tuning** : Définition, méthode standard.
- **Les limites du Fine-Tuning** : Coût VRAM, stockage, rigidité en prod.
- **L'Approche LoRA (Concept)** : Intuition de la dimension intrinsèque faible.

### 2. Arthur Courselle : Théorie & Mathématiques
- **Formulation Mathématique** : équation $W = W_0 + BA$, rang $r$.
- **Schéma de fonctionnement** : Explication visuelle du bypass (A et B).
- **Notre Projet : Objectifs et Démarche** : Transition vers notre travail (implémentation PyTorch, tests).

### 3. Lucas Duport : Architecture & Implémentation
- **Architecture Globale de la Solution** : Vue d'ensemble.
- **Rôle et Utilité des Hyperparamètres** : Tableau expliquant $r$, $\alpha$, dropout.
- **Mécanisme d'Injection Dynamique** : Comment on remplace les couches à la volée (code snippet).
- **Fusion des Poids (Weight Merging)** : L'avantage pour l'inférence.

### 4. Aurélien Daudin : Technique & Protocole
- **Dataset & EDA (Aurélien)** (🚧 **À FAIRE**) : Présentation du dataset (ex: Banking77/IMDB) et analyse exploratoire des données.
- **Protocole Expérimental** (🚧 **À FAIRE**) : Choix du modèle de base (RoBERTa/GPT-2) et des métriques suivies.

### 5. Flavien Geoffray : Résultats & Conclusion
- **Résultats** (🚧 **À FAIRE**) : Graphiques comparatifs (Courbes de Loss, Accuracy, Temps, VRAM).
- **Analyse Critique** (🚧 **À FAIRE**) : Ce qui a bien marché, les limitations rencontrées, comparaison vs Full Fine-tuning.
- **Démonstration** (🚧 **À FAIRE**) : Slide de transition vers la démo live (si prévue) ou screenshots.
- **Conclusion** (🚧 **À FAIRE**) : Résumé des acquis, perspectives.
