# Path B hors ligne / embarquable (issues #62 et #84)

## Décision d’export

| Format | Décision | Motif |
|--------|----------|-------|
| Torch `.pt` local | **Retenu** pour les démos gate et mix | Le BERT de la [recette T8](mix-mask-train.md) franchit le seuil de sensibilité. Son chargement et son inférence ont été vérifiés avec les sockets bloqués et une copie de BERT en cache. |
| ONNX / GGUF | **Export différé pour T10** | La chaîne ONNX doit encore vérifier la parité du tokenizer, du collator et des logits MASK sur les cardinalités variables, puis mesurer taille, latence et RSS sur l'hôte cible. Le scaffold ONNX reste réservé aux essais. GGUF nécessiterait un runtime compatible avec cette tête MASK personnalisée. |

Le `.pt` requiert PyTorch et Transformers pour le BERT mix. Il convient à
l’hôte de référence avec ces dépendances et un modèle amont en cache. Le
déploiement sans PyTorch attend une chaîne d’export validée.

## Chargement sans réseau

```python
from akasha_model.offline import (
    ModelAbsentError,
    MODEL_ABSENT_STATUS,
    load_offline_torch_checkpoint,
    deny_network,
)

try:
    payload, meta = load_offline_torch_checkpoint("path/to/gate-tiny.pt")
except ModelAbsentError as exc:
    show_status(exc.status)  # message utilisateur, pas la traceback brute
```

`deny_network()` coupe les sockets le temps du `torch.load` et force
`HF_HUB_OFFLINE` / `TRANSFORMERS_OFFLINE`. Les tests échouent si un accès
réseau est tenté pendant le chargement.

Le tiny byte scorer charge ses poids et son code localement. Pour le BERT mix,
fournir le cache local du modèle amont puis charger le `.pt` avec
`akasha_model.load_any_checkpoint(path, torch.device("cpu"))` sous
`deny_network()`. Cette voie résout le tokenizer et l’encodeur dans ce cache.
Les mesures du checkpoint T8 sur Windows et Ryzen 7 9800X3D avec deux threads
PyTorch sont de 447 MiB sur disque, 7,74 s de chargement initial et environ
1 519 MiB de RSS après inférence. La médiane de 30 forwards échauffés vaut
1,09 s pour une session de trois questions avec le batch déjà encodé. Cette
mesure sur un poste partagé décrit le coût observé de la voie de référence.

## Message d’absence

`MODEL_ABSENT_STATUS` (FR) / `MODEL_ABSENT_STATUS_EN` — texte produit, sans
chemin technique brut comme message principal (`ModelAbsentError.status`).

## Mesures (CPU, publiées telles quelles)

Relancer :

```sh
python scripts/bench_offline_path_b.py --checkpoint examples/gate/checkpoints/gate-tiny.pt
```

Le script écrit latence de chargement, RSS, et taille fichier dans
`reports/offline_path_b.json` (généré, non commité).
