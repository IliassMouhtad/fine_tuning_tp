# TP — Fine-tuning SFT avec LoRA (`Qwen/Qwen2.5-1.5B-Instruct`)

Ce dépôt contient le notebook réalisé et exécuté sur **Google Colab (GPU T4)** pour adapter le modèle **`Qwen/Qwen2.5-1.5B-Instruct`** à une tâche de classification de descriptions de tâches en texte libre avec sortie **JSON structurée**.

## Objectif

À partir d'une description de tâche en français, le modèle doit produire **uniquement** un objet JSON valide (sans texte autour ni balises markdown) contenant trois champs :

- `categorie` : `developpement`, `bug`, `reunion`, `redaction`, `analyse_donnees`, `administratif`, `support_client`, `autre` *(noté `category` dans l'énoncé, `categorie` dans les fichiers JSONL fournis)*
- `priorite` : `haute`, `moyenne`, `basse`
- `bloquant` : `true` ou `false`

Exemple de sortie attendue :

```json
{"categorie": "bug", "priorite": "haute", "bloquant": true}
```

## Contenu du dépôt

- `tp_finetuning_lora.ipynb` : notebook complet et exécuté (avec sorties et graphiques) couvrant :
  1. Installation des dépendances (`transformers`, `peft`, `trl`, `datasets`, `accelerate`, `matplotlib`) et configuration du matériel (`cuda` / `mps` / `cpu`).
  2. Chargement et vérification des données (`train.jsonl` : 24 exemples, `val.jsonl` : 7 exemples ; support automatique de `validation.jsonl` s'il est présent).
  3. **Étape 1 — Évaluation du modèle de base** (`Qwen/Qwen2.5-1.5B-Instruct`) en décodage glouton (`do_sample=False`).
  4. **Étape 2 — Fine-tuning SFT avec LoRA** :
     - Formatage `prompt` / `completion` (loss calculée uniquement sur la réponse JSON).
     - Configuration LoRA : `r=16`, `lora_alpha=32`, `lora_dropout=0.05`, `target_modules="all-linear"`.
     - Entraînement via `SFTTrainer` / `SFTConfig` (5 epochs, batch effectif `4 × 2 = 8`, `learning_rate=2e-4`, scheduler `cosine`, `warmup_steps=2`, `eval_strategy="epoch"`, `load_best_model_at_end=True`, AMP `fp16` sur GPU T4).
     - Suivi des courbes de loss (`train` vs `validation`) et perplexité.
     - Sauvegarde de l'adaptateur LoRA (`./adaptateur`, ~85,35 Mo dont 73,91 Mo pour `adapter_model.safetensors`).
     - Rechargement propre du modèle de base + adaptateur (`PeftModel.from_pretrained`).
     - Évaluation comparative (tableau des gains, graphique en barres et comparaison côte à côte via `disable_adapter()`).
     - Fusion des poids (`merge_and_unload()`) et sauvegarde du modèle autonome (`./modele_fusionne`), puis vérification sans PEFT et tests libres.

## Résultats obtenus (Google Colab — GPU T4)

- **Paramètres entraînables (LoRA)** : `18 464 768` / `1 562 179 072` (**1,18 %**)
- **Durée d'entraînement** : ~27 s (5 epochs, 15 steps)
- **Meilleur checkpoint** : **epoch 3** (`eval_loss = 0.0458`, perplexité ≈ `1.05`)

### Évolution de la loss de validation

| Epoch | `eval_loss` | Perplexité approx. |
|---:|---:|---:|
| 1 | 0.1418 | 1.15 |
| 2 | 0.0675 | 1.07 |
| **3** | **0.0458** | **1.05** |
| 4 | 0.0512 | 1.05 |
| 5 | 0.0499 | 1.05 |

### Comparaison sur le jeu de validation (7 exemples)

| Métrique | Modèle de base | Fine-tuné (LoRA) | Gain | Fusionné (sans PEFT) |
|---|---:|---:|---:|---:|
| **JSON valide (strict)** | 28,6 % (2/7) | **100,0 %** (7/7) | **+71,4 %** | **100,0 %** (7/7) |
| JSON valide (nettoyé) | 100,0 % (7/7) | 100,0 % (7/7) | +0,0 % | 100,0 % (7/7) |
| **`categorie`** | 14,3 % (1/7) | **85,7 %** (6/7) | **+71,4 %** | **85,7 %** (6/7) |
| **`priorite`** | 14,3 % (1/7) | **71,4 %** (5/7) | **+57,1 %** | **71,4 %** (5/7) |
| **`bloquant`** | 28,6 % (2/7) | **71,4 %** (5/7) | **+42,9 %** | **71,4 %** (5/7) |
| **Correspondance exacte** | 0,0 % (0/7) | **57,1 %** (4/7) | **+57,1 %** | **57,1 %** (4/7) |

### Observations

- Le modèle de base entourait majoritairement ses réponses de balises markdown (```` ```json ````) et ajoutait parfois un champ `description` non demandé. Après fine-tuning, **100 %** des réponses respectent le format JSON strict.
- Les scores du modèle **fusionné** sont strictement identiques à ceux du modèle **LoRA**.
- Les 3 erreurs résiduelles sur la validation concernent surtout l'estimation de `priorite` / `bloquant` (seuls 4 exemples sur 24 sont `bloquant: true` dans le jeu d'entraînement) et un cas hors-sujet classé `reunion` au lieu de `autre`.

## Exécution dans Google Colab

1. Ouvrir `tp_finetuning_lora.ipynb` dans [Google Colab](https://colab.research.google.com/).
2. Activer un accélérateur matériel : **Exécution → Modifier le type d'exécution → GPU T4**.
3. Importer les fichiers `train.jsonl` et `val.jsonl` (ou `validation.jsonl`) dans le dossier de session (`/content/`), ou via la fenêtre d'import intégrée au notebook.
4. Lancer **Exécution → Tout exécuter**.

> **Note GPU T4 :** `torch.cuda.is_bf16_supported()` peut renvoyer `True` par émulation sur T4 (compute capability 7.5), ce qui provoque une erreur dans `trl` (`chunked_logprob`). Le notebook vérifie explicitement `torch.cuda.get_device_capability()[0] >= 8` avant l'entraînement pour basculer automatiquement en AMP `fp16` sur T4.
