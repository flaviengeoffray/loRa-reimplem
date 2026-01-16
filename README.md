# LoRA Reimplementation

Réimplémentation de LoRA (Low-Rank Adaptation) pour le fine-tuning efficace de LLMs.

## Dataset

**Banking77** : Dataset de classification d'intentions bancaires avec 77 classes. La complexité du dataset (nombreuses classes similaires) permet de mettre en évidence l'apport du fine-tuning par rapport à la baseline.

## TODO

### Phase 1 : Préparation & Compréhension

- [X] Lire le papier original : *LoRA: Low-Rank Adaptation of Large Language Models* (Hu et al., Microsoft)
- [ ] Préparer l'environnement avec RoBERTa-base
- [ ] Télécharger et préparer le dataset **Banking77** (77 classes de classification d'intentions)

---

### Phase 2 : Implémentation du LoRA

- [ ] Créer `class LoRALayer(nn.Module)` :

  - Paramètres : `in_features`, `out_features`, `rank`, `alpha`
  - Définir les matrices `A` et `B` comme `nn.Parameter`
  - Initialisation : A avec distribution normale, B avec zéros
  - Implémenter le scaling : α/r
- [ ] Injection de LoRA :

  - Créer une fonction qui parcourt le modèle PyTorch
  - Utiliser `model.named_modules()` pour identifier les couches `Linear` (q_proj, v_proj)
  - Remplacer les couches par `LoRALayer` (couche originale figée + matrices A/B)

---

### Phase 3 : Training Loop

- [ ] Freeze : `requires_grad = False` pour tous les paramètres sauf LoRA
- [ ] Optimizer : Passer uniquement les paramètres LoRA à AdamW
- [ ] Lancer l'entraînement sur plusieurs époques

---

### Phase 4 : Expérimentations & Comparaisons

#### 4.1 Baseline

- [ ] Évaluer RoBERTa-base sans fine-tuning sur Banking77

#### 4.2 Full Fine-Tuning (RoBERTa)

- [ ] Entraîner RoBERTa complet sur Banking77
- [ ] Mesurer :
  - [ ] Temps d'entraînement
  - [ ] Temps d'inférence
  - [ ] Métriques de performance (accuracy, F1-score)
  - [ ] Mémoire GPU utilisée

#### 4.3 LoRA Fine-Tuning (RoBERTa)

- [ ] Entraîner avec LoRA sur Banking77
- [ ] Mesurer les mêmes métriques que le full fine-tuning
- [ ] Ablation Study : tester différents rangs (r=4, 8, 16, 64)

#### 4.4 Comparaison

- [ ] Tableau comparatif : Full FT vs LoRA
  - Temps d'entraînement
  - Temps d'inférence
  - Performance (accuracy, F1)
  - Nombre de paramètres entraînés
  - Mémoire GPU

---

### Phase 5 : QLoRA sur Mistral 3B

- [ ] Charger Mistral 3B en 4-bit avec `bitsandbytes` (`Linear4bit`)
- [ ] Adapter `LoRALayer` pour accepter des poids quantifiés (calcul LoRA en float16/32)
- [ ] Fine-tuner sur Banking77
- [ ] Mesurer et comparer les performances avec les expériences précédentes
