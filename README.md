# DJI Osmo Action 4 — AI LiDAR & Depth Viewer (macOS)

Application temps réel en Python qui récupère le flux vidéo USB (mode **Webcam UVC**) d'une **DJI Osmo Action 4** (ou de n'importe quelle webcam) et estime la profondeur par IA avec **Depth Anything V2 Small**, accéléré sur le GPU Apple Silicon (**MPS**).

## Modes d'affichage (touches `1` à `4`)
- **`1` — LiDAR Noir & Blanc :** Carte de profondeur monochrome + lignes de contours/grille façon scanner LiDAR.
- **`2` — Heatmap :** Carte thermique de distance (`INFERNO` / `TURBO`, touche `H` pour alterner).
- **`3` — Couleur + Profondeur :** Superposition couleur / carte de profondeur.
- **`4` — Grille 2×2 :** Original RGB | LiDAR N&B | Heatmap | Contours LiDAR.

## Contrôles clavier
- `1` / `2` / `3` / `4` : Changer de mode d'affichage
- `H` : Alterner la palette Heatmap (`INFERNO` / `TURBO`)
- `C` : Changer de caméra (ex. basculer entre caméra Mac et DJI Action 4)
- `S` : Enregistrer une capture d'écran dans `screenshots/`
- `Q` ou `Échap` : Quitter

## Installation & Lancement (macOS Apple Silicon)

1. Branchez votre **DJI Osmo Action 4** en **USB-C** sur le Mac et sélectionnez **Webcam** sur l'écran de la caméra.
2. Créez l'environnement virtuel et lancez l'application :

```zsh
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python app.py
```

Options utiles :
```zsh
python app.py --camera 1        # Forcer l'index caméra
python app.py --mode 4          # Démarrer en grille 2x2
python app.py --size 392        # Résolution d'inférence IA (plus petit = plus rapide)
```
