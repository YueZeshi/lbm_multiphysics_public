# LBM — Framework de simulation multiphysique par méthode de Boltzmann sur réseau, basé sur Taichi

LBM est un framework de simulation multiphysique fondé sur la méthode de Boltzmann sur réseau (LBM) et sur [Taichi](https://www.taichi-lang.org/), dédié à la **simulation de la pyrolyse de la biomasse**. Il permet la résolution couplée de l'écoulement fluide, de la conduction thermique, des réactions chimiques multi-espèces, des milieux poreux et du transfert thermique radiatif.

---

## État de développement et stabilité

- **Branche d'intégration** : `develop`. Les solveurs 2D/3D (couplage thermique + chimie + poreux) et le solveur axisymétrique partagent un même chargeur de configuration, un même ordre d'initialisation et les mêmes voies de test ; les lectures de publication sont dans `docs/audit/` et `tests/docs/experiments/`.
- **La branche courante est en développement actif** (liste des branches et modèle de fusion : `docs/dev/branch-management.zh.md`) ; les fonctionnalités suivantes ne sont pas encore stables et peuvent changer ou se casser d'un commit à l'autre :
  - LBM strictement axisymétrique : correction du pseudo-flux sur l'axe, opérateur scalaire cylindrique unifié (`_cyl_laplacian_source_correction`) ; un seul format d'écoulement (Guo 2009 strictement transformé) et une seule fermeture scalaire (échange par lien) ; les clés de configuration `flowFormat` / `scalarStreamMode` sont supprimées et lèvent une erreur si présentes. Une suite de tests dédiée existe, mais la migration du chemin de pyrolyse de production est toujours en cours ; la correction CE cylindrique des espèces a été rejetée par la mesure et reste désactivée (crochet expérimental).
  - Système de rôles géométriques : `materialRole` (paroi imperméable vs poreux), chemins de noyau partagés `wall_mask`/`porous_fraction`, métriques strictes de cut cells STL + PLIC, sémantique fusionnée des coefficients Darcy/Forchheimer. Le comportement par défaut reste inchangé, mais les chemins de noyau concernés sont du code entièrement nouveau.
  - Vérifications d'indépendance au maillage et outillage de comparaison inter-formats (couche mince, sphère poreuse ax/3D). Les conclusions sont propres à chaque étude et consignées sous `docs/audit/` et `tests/docs/experiments/` ; ce README ne porte pas leurs lectures.
  - L'interrupteur d'optimisation avancée Taichi `TI_ADV_OPT` : option de performance expérimentale (activée par défaut ; mettre `TI_ADV_OPT=0` pour la désactiver).
- Le contrat stable est celui que décrivent les voies de test courantes (`make test-fast` / `make test-slow`) et les règles d'`CONTRIBUTING.md` ; la promotion se fait par le processus de publication.

---

## Fonctionnalités principales

| Module | Description |
|--------|-------------|
| **Solveur d'écoulement** | D2Q9 (2D) / D3Q19 (3D), modèles de collision BGK (relaxation unique) et **MRT (relaxation multiple)**, viscosité variable de Sutherland, équation d'état des gaz parfaits |
| **Transport thermique** | Modèles de transport scalaire D2Q5/D3Q7, champs de température fluide/solide, propriétés thermiques constantes / polynomiales / NASA7 / de mélange |
| **Réactions chimiques** | Cinétique d'Arrhenius à vitesse finie multi-étapes, réactions en base massique ou molaire, fichiers de mécanisme Cantera |
| **Milieux poreux** | Empilement sphérique (Spherical/Ergun), modèles de traînée Darcy et Darcy-Forchheimer |
| **Transfert thermique radiatif** | Modèle de rayonnement de surface à température uniforme |
| **Conditions aux limites** | NEE (extrapolation hors équilibre), NEBB (rebond hors équilibre), périodique / entrée / sortie / paroi / symétrie |
| **Visualisation** | Sortie VTK/PVD intégrée + lanceur ParaView + visionneuse PyVista intégrée |
| **Accélération IA** | surrogate-pyrolysis, dépôt séparé (modèle de substitution par apprentissage profond fondé sur PyTorch) |

---

## Pile technologique

- **Python 3.12** (`requires-python` figé à `==3.12.*` ; nul besoin de l'installer au préalable, `uv sync` le récupère automatiquement)
- **Taichi** — backend de calcul parallèle accéléré par GPU (CUDA/Vulkan/CPU)
- **Cantera** — base de données de thermodynamique chimique (polynômes NASA7 + fichiers de mécanisme)
- **PyVista / VTK** — visualisation et export de données
- **cadquery** — modélisation géométrique STL (sphère/cylindre/boîte/cône + opérations booléennes)
- **meshio / rtree** — supprimés (aucun import dans tout le projet)
- **click** — point d'entrée en ligne de commande
- **ruamel.yaml** — analyse syntaxique des configurations YAML

> PyTorch ne fait pas partie des dépendances de ce dépôt (le modèle de substitution surrogate-pyrolysis est un dépôt distinct).

---

## Installation

### Prérequis

- Python 3.12 (`pyproject.toml` est figé à `==3.12.*` ; peu importe si votre machine n'a que 3.13/3.14, `uv` récupérera la bonne version)
- [`uv`](https://docs.astral.sh/uv/) (l'unique gestionnaire de dépendances)

### Installation depuis les sources (à exécuter depuis la racine du dépôt, Windows comme Linux) :

```bash
make setup
```

Une seule commande suffit. `make setup` exécute `uv sync` puis vérifie l'environnement de dépendances : il crée `.venv`, installe exactement la pile de solveurs décrite par `uv.lock` ainsi que le backend de la console web (groupe `frontend`) et les outils de développement (groupe `dev`), puis installe ce projet en mode éditable.

- Environnement solveur uniquement (sans console web ni outils de développement) : `uv sync --no-default-groups`
- Contrôle après installation : `make test-fast` (voie par défaut, c'est-à-dire `pytest -m "not slow"`).
- Pas besoin d'exécuter `uv venv` au préalable, ni `pip install -e .`, ni script d'activation.

Cela enregistre les commandes CLI suivantes :

| Commande | Rôle |
|----------|------|
| `lbm` | Lancer une simulation |
| `paraLbm` | Ouvrir les résultats avec le ParaView du système |
| `pvLbm` | Consulter les résultats avec la visionneuse PyVista intégrée |
| `ck2yaml` | Convertir le format Cantera CK en YAML |
| `cti2yaml` | Convertir le format Cantera CTI en YAML |
| `ctml2yaml` | Convertir le format Cantera CTML en YAML |

### Liste des dépendances

Trois bibliothèques d'ancrage sont prioritaires — **taichi / cadquery / pyvista** — et toutes les autres versions en découlent.
La matrice complète des versions et la chaîne de contraintes figurent dans [`docs/dev/dependency-envelope.md`](dev/dependency-envelope.md).

```
Exécution : click, numpy, taichi, scipy, matplotlib, pyevtk, ruamel-yaml,
            ruamel-yaml-clib, cantera, pyvista, cadquery, vtk, pandas, typing-extensions
Développement : pytest, pytest-timeout, ipykernel, ruff, mypy, radon, vulture, pre-commit
Console :   voir [dependency-groups] frontend (fastapi / uvicorn / pydantic /
            python-multipart, etc.)
```

> Le projet **ne dépend pas de torch / torchvision** (retirés des dépendances).
> `meshio` / `rtree` / `pydantic-settings` ont également été retirés (un balayage complet des imports a confirmé zéro utilisation).

---

## Démarrage rapide

### 1. Écrire le fichier de configuration `config.yaml`

Exemple 2D minimal modifié (cavité entraînée par le couvercle) :

```yaml
basic:
  name: lid_driven
  dimension: 2
  arch: gpu
  collisionModel: BGK

module:
  flow: true
  porous_media: false
  temperature: false
  chemistry: false
  radiation: false

flowProperties:
  viscosity:
    type: constant
    value: 1e-5

spaceControl:
  geometry: [0.1, 0.1]
  DX: 0.001

timeControl:
  startTime: 0
  endTime: 10
  DT: 0.001

boundaryCondition:
  left:
    flow: { type: wall }
  right:
    flow: { type: wall }
  down:
    flow: { type: wall }
  up:
    flow: { type: wall, velocity: [0.01, 0] }

initialCondition:
  flow:
    rho: 1.0
    velocity: [0, 0]

outputControl:
  vtk: { interval: 1, path: vtk, clear: true }
  log: { interval: 1 }
  snapshot: { interval: 10, path: snapshot }
```

### 2. Lancer la simulation

```bash
lbm -c config.yaml -v 1
```

### 3. Consulter les résultats

```bash
# Visionneuse PyVista intégrée
pvLbm -d vtk

# Ou le ParaView du système
paraLbm -d vtk
```

### 4. Console web (visualisation frontend)

Configuration graphique des cas, suivi en temps réel, post-traitement et courbes d'échantillonnage. Depuis la racine du dépôt :

```bash
# 1) Démarrer l'API backend — http://127.0.0.1:8000
cd frontend
../.venv/Scripts/python.exe -m uvicorn server.main:app --host 127.0.0.1 --port 8000
# Linux/macOS : ../.venv/bin/python -m uvicorn ...

# 2) Démarrer le serveur de développement frontend — http://localhost:5173
cd frontend/web
npm install   # uniquement la première fois
npm run dev
```

Ouvrez http://localhost:5173 dans un navigateur. Le frontend ne dépend pas directement de Taichi :
toutes les interactions avec le solveur passent par le backend. En production, exécutez `npm run build`
et laissez le backend servir les fichiers statiques. L'emplacement de l'espace de travail peut être
redirigé par la variable d'environnement `LBM_CONSOLE_WORKSPACE` ; contrôle de connectivité :
`python frontend/check_connectivity.py` (nécessite un backend démarré) ; auto-contrôle de migration :
`python frontend/check_migration.py` (sans serveur).
Détails de développement : [`frontend/DEVELOPMENT.md`](../frontend/DEVELOPMENT.md).

---

## Référence des commandes CLI

### `lbm` — lancer une simulation

```
lbm -c config.yaml [-v 0|1|2] [--clear]
```

| Option | Description |
|--------|-------------|
| `-c, --config` | Chemin du fichier de configuration YAML (défaut `config.yaml`) |
| `-v, --verbose` | Niveau de journalisation : 0=warning, 1=info, 2=debug |
| `--clear` | Supprimer les dossiers de résultats de simulation antérieurs |

### `paraLbm` — visualisation ParaView

```
paraLbm -d <dossier de données>
```

Repère automatiquement le fichier `.pvd` du dossier et l'ouvre avec le ParaView installé sur le système.

### `pvLbm` — visualisation intégrée

```
pvLbm -d <dossier de données>
```

Consulte directement les résultats avec la visionneuse PyVista intégrée, sans installer ParaView.

---

## Arborescence du projet

```
lbm/
├── src/
│   ├── cli.py                    # Point d'entrée en ligne de commande
│   ├── LBM/
│   │   ├── app.py                # Orchestration applicative (chargement config → exécution solveur)
│   │   ├── common/               # Mixins et classes de base partagés (_eq/_ibm/_shared_io/_snode, …)
│   │   ├── config/               # Chargement/validation de config + fabrique de cas (_case_factory, config.yaml, …)
│   │   ├── LBM2D/                # Solveur LBM 2D
│   │   │   ├── _core.py          # Classe de base centrale (réseau D2Q9)
│   │   │   ├── _evolution.py     # Collision / streaming
│   │   │   ├── _boundary.py      # Conditions aux limites
│   │   │   ├── _thermal.py       # Transport thermique
│   │   │   ├── _chemical.py      # Réactions chimiques
│   │   │   ├── _scalarField.py   # Classe de base des champs scalaires
│   │   │   ├── _io.py            # Entrées / sorties
│   │   │   ├── _info.py          # Informations / journalisation
│   │   │   ├── _initialize.py    # Initialisation
│   │   │   └── __init__.py       # Classe composite LBM2DSolver
│   │   ├── LBM3D/                # Solveur LBM 3D (D3Q19 + D3Q7)
│   │   ├── LBM_ax/               # Solveur axisymétrique (D2Q9)
│   │   ├── run/                  # SimulationRunner
│   │   ├── util/
│   │   │   ├── flag.py           # Définition des énumérations / indicateurs
│   │   │   ├── constant.py       # Constantes physiques + masses molaires des éléments
│   │   │   └── math.py           # Utilitaires mathématiques
│   │   └── GEO/
│   │       └── STL.py            # Générateur de géométrie STL
│   ├── cantera_tool/
│   └── visualization_tool/
│       ├── PVD.py                # Exportateur PVD/VTK
│       └── PvViewer.py           # Visionneuse PyVista intégrée
├── examples/
│   ├── benchmark/                # Cas de référence (jeu de validation)
│   │   └── BENCHMARK_REFERENCE.md# 📖 Référence de configuration des benchmarks (pièges connus inclus)
│   ├── 2D/                       # Exemples de simulation 2D
│   ├── 3D/                       # Exemples de simulation 3D (dont un cas complet de pyrolyse)
│   └── DPM/                      # Exemples de méthode des particules discrètes (DPM)
├── tests/                        # Tests unitaires
├── scripts/                      # Scripts de développement / validation / CI (entrées Makefile)
├── frontend/                     # Console web (frontend et backend séparés ; hors exécution du solveur)
│   ├── server/                   # Backend FastAPI (routers minces / services épais)
│   ├── web/                      # Frontend React + Vite + TypeScript (sources sous src/)
│   ├── workspace/                # État d'exécution : cases / runs / stl (non versionné)
│   ├── check_connectivity.py     # Contrôle de connectivité (nécessite un backend démarré)
│   ├── check_migration.py        # Auto-contrôle de migration (sans serveur)
│   └── DEVELOPMENT.md            # Guide de développement de la console (contrats de données / pièges)
├── docs/                         # Documentation
│   ├── API.md                    # Référence API → [`api/`](api/) (par module)
│   ├── CONFIG.md                 # Configuration → [`config/`](config/) (par section)
│   ├── audit/                    # Audits de la théorie, du solveur et de l'arbre de travail courant
│   ├── archive/                  # Contexte historique et anciens instantanés de plans
│   ├── reference/                # Notes de référence (les PDF restent locaux, non versionnés)
│   ├── dev/                      # Architecture, analyses approfondies et documents de passation
│   └── INDEX.md                  # Index de la documentation
├── tests/docs/experiments/       # Validations reproductibles et rapports d'expérience
├── data/
│   └── reference/                # Données de référence (rendements de pyrolyse Park 2010)
├── Makefile                      # Entrées de commandes côté solveur (test / lint / typecheck)
├── pyproject.toml                # Configuration du projet
├── CONTRIBUTING.md                     # Guide du développeur et conventions d'architecture (version principale en chinois ; .zh.md en résumé)
└── README.md                     # Point d'entrée anglophone du projet
```

> Pour la carte du code de la console (quel fichier gère quoi, et ce qu'un changement entraîne),
> voir [`frontend/DEVELOPMENT.md`](../frontend/DEVELOPMENT.md).

---

## Citation

Si vous utilisez ce projet dans vos recherches, merci de le citer. Les métadonnées de
citation se trouvent dans [`CITATION.cff`](../CITATION.cff) à la racine du dépôt (rendu
« Cite this repository » sur GitHub et Gitee) :

```bibtex
@software{LBM2026,
  author = {Yue, Zeshi},
  title = {LBM: Multi-Physics Lattice Boltzmann Framework for Biomass Pyrolysis},
  version = {0.2.0},
  year = {2026},
  url = {https://gitee.com/yuezeshi/lbm_multiphysics}
}
```

**Auteur** : Zeshi Yue (岳泽世)
**Courriel** : 609190542@qq.com
**Licence** : MIT
