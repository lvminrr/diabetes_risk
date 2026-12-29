# Risque de diabète

Un projet personnel : une petite application qui estime un risque de diabète à partir de six mesures (âge, IMC, glycémie, tension, activité physique, antécédents familiaux) et montre ce qui a pesé dans le résultat.

Les données sont synthétiques. Ce n'est pas un outil médical.

## Lancer l'application

Après avoir cloné le dépôt :

```bash
python -m venv .venv
.venv\Scripts\activate        # macOS/Linux : source .venv/bin/activate
pip install -r requirements.txt
python train.py               # entraîne les modèles, écrit dans outputs/
streamlit run app.py
```

Avec vos propres données : `python train.py mon_fichier.csv`, avec les colonnes `age, imc, glycemie, pression, activite, antecedents, diabetes`.

`app.py` contient l'interface, `train.py` l'entraînement, `src/data.py` la génération des données.

## Ce que ça donne

J'ai comparé quatre modèles sur le jeu de test (seuil à 0,5) :

| Modèle | Accuracy | Précision | Rappel | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Régression logistique | 0,67 | 0,34 | 0,74 | 0,47 | 0,75 |
| Arbre de décision | 0,65 | 0,31 | 0,69 | 0,43 | 0,70 |
| Forêt aléatoire | 0,68 | 0,34 | 0,69 | 0,46 | 0,73 |
| XGBoost | 0,66 | 0,33 | 0,69 | 0,45 | 0,73 |

![Courbes ROC](docs/roc.png)

Environ 20 % des profils sont positifs. Sans corriger ce déséquilibre, le rappel tombait autour de 5 % : les modèles répondaient presque toujours « non ». J'ai donc pondéré les classes (`class_weight="balanced"`, `scale_pos_weight` pour XGBoost).

La régression logistique fait aussi bien que les arbres, ce qui s'explique : les données sont générées avec une relation logistique. Sur de vraies données, le classement pourrait changer.

## Limites

Les modèles retrouvent les règles du générateur, pas la réalité clinique. Les seuils de 20, 50 et 75 % sont arbitraires, les probabilités ne sont pas calibrées et les hyperparamètres ne sont pas optimisés. La suite serait d'essayer sur un vrai jeu de données, par exemple NHANES.

---

Mohamed Lamine Thiaw · [LinkedIn](https://linkedin.com/in/mohamed-lamine-thiaw-9390bb442/) · [GitHub](https://github.com/lvminrr)
