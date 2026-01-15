## Phase 1 : Préparation & Compréhension

- [ ] **Lire le papier original :** *LoRA: Low-Rank Adaptation of Large Language Models* (Hu et al., Microsoft).
- [ ] **Choisir le modèle cible :** Pour commencer, évitez Llama-7B (trop gros pour tester vite). Prenez **RoBERTa-base** ou **GPT-2 medium**
- [ ] **Choisir le dataset :** Une tâche de classification (SST-2) ou de génération simple.

## Phase 2 : Le Cœur du Code (Implémentation)

- [ ] **Créer `class LoRALayer(nn.Module)` :**
    - Prendre en entrée `in_features`, `out_features`, `rank`, `alpha`
    - Définir les matrices `A` et `B` comme `nn.Parameter`
    - Initialisation : $A$ avec une distribution normale, $B$ avec des zéros (pour que l'entraînement commence exactement comme le modèle de base)
    - Implémenter le scaling : $\frac{\alpha}{r}$.
- [ ] **Injection de LoRA :**
    - Créer une fonction qui prend le modèle PyTorch
    - Utiliser `model.named_modules()` pour trouver les couches `Linear` (souvent appelées `q_proj`, `v_proj` dans les Transformers).
    - Remplacer l'attribut de la couche par votre `LoRALayer` (qui contient la couche originale figée + les matrices A/B).

## Phase 3 : Entraînement (Training Loop)

- [ ] **Freeze :** S'assurer que `requires_grad = False` pour tous les paramètres du modèle sauf ceux de LoRA.
- [ ] **Optimizer :** Passer uniquement les paramètres LoRA à l'optimiseur (AdamW)
- [ ] **Run :** Lancer l'entraînement sur quelques époques.

## Phase 4 : Expérimentation (Pour avoir une bonne note)

Il faut prouver que ça marche. Faites ces 3 expériences :

- **Baseline :** Performance du modèle sans aucun entraînement.
- **Full Fine-Tuning (si possible) :** Entraîner tout le modèle (sera lent).
- **LoRA :** Votre implémentation.
    - *Ablation Study :* Tester différents rangs ($r=4, 8, 64$). Est-ce que $r=64$ est vraiment mieux que $r=4$ ?

## Phase 5 : QLoRA (Bonus / Avancé)

Si vous êtes en avance :

- Utilisez `bitsandbytes` pour charger le modèle de base en 4-bit (`Linear4bit`).
- Adaptez votre `LoRALayer` pour qu'elle accepte en entrée des poids quantifiés mais fasse le calcul LoRA en float16/32.
