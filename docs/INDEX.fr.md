# Index de la documentation LBM

> Cet index ne liste que des documents **généraux** : règles, guides, références de configuration et d'API,
> contrats de conception, conventions. Les rapports d'expérience datés, les audits et le journal de
> développement sont des preuves : on les trouve par leur répertoire et par `docs/devlog/INDEX.md`
> (R72/R68) ; ils ne sont volontairement pas énumérés ici — un index qui grandit à chaque cas lie les cas
> à la documentation de base.
> Aucune mention « dernière mise à jour » volontairement : ce genre d'horodatage périt en silence.
> Vérifiez tout chemin ou compte avant de le citer.

---

## 1 Règles (autorité)

| Document | Sujet |
|---|---|
| [../CONTRIBUTING.md](../CONTRIBUTING.md) | Liste unique des règles en vigueur : contraintes `Rxx` / limites arbitrées `Lxx` / index §11 |
| [../CONTRIBUTING.zh.md](../CONTRIBUTING.zh.md) | Aperçu rapide en chinois ; ne doit contenir aucune règle absente du document principal |
| [dev/branch-management.zh.md](dev/branch-management.zh.md) | Modèle de branches, portes de fusion et flux de commit |
| [dev/doc-conventions.md](dev/doc-conventions.md) | Conventions documentaires : langue, nommage, budget de longueur, tableaux |

## 2 Pour commencer

| Document | Sujet |
|---|---|
| [../README.md](../README.md) | Vue d'ensemble : installation, premier lancement, arborescence, licence et citation |
| [README_zh.md](README_zh.md) ｜ [README.en.md](README.en.md) ｜ [README.fr.md](README.fr.md) | La même vue d'ensemble en chinois / anglais / français |
| [CONFIG.md](CONFIG.md) | Configuration minimale fonctionnelle et index des clés |
| [API.md](API.md) | Points d'entrée de l'API Python en bref |
| [tutorials/README.md](tutorials/README.md) | Index des tutoriels ; deux notebooks (démarrage, post-traitement) |

## 3 Guides (`docs/dev/`)

| Document | Sujet |
|---|---|
| [dev/units_guide.md](dev/units_guide.md) | Systèmes d'unités : conversion SI ↔ lattice, usage de `dx`/`dt` |
| [dev/dependency-envelope.md](dev/dependency-envelope.md) | Enveloppe de dépendances, verrouillage `uv.lock`, reproduction |
| [dev/boundary-condition-system.md](dev/boundary-condition-system.md) | Conditions aux limites : types, clés de configuration, correspondance d'implémentation |
| [dev/boundary-condition-theory.md](dev/boundary-condition-theory.md) | Théorie des conditions aux limites : fermetures et dérivations sur les fonctions de distribution |
| [dev/checkpoint_restart_guide.md](dev/checkpoint_restart_guide.md) | Écriture/lecture de checkpoint, redémarrage et marques de compatibilité |
| [dev/conservation_audit_method.md](dev/conservation_audit_method.md) | Méthode d'audit de conservation : quel invariant, plancher de tolérance |
| [dev/validation_guide.md](dev/validation_guide.md) | Validation : définition des voies, discipline des portes, provenance des seuils |
| [dev/sparse-macro-fields.md](dev/sparse-macro-fields.md) | Champs macro parcimonieux : disposition et mise à jour sous masque solide |
| [dev/lbm_ax_axisymmetric_guide.zh.md](dev/lbm_ax_axisymmetric_guide.zh.md) | Guide d'utilisation du solveur axisymétrique (ax) |
| [dev/dpm-experimental-decision.md](dev/dpm-experimental-decision.md) | Voie DPM : disposition expérimentale et sa frontière |
| [dev/error_reference.md](dev/error_reference.md) | Référence d'erreurs : signification des messages et conduite à tenir |

## 4 Référence de configuration (`docs/config/`)

| Document | Sujet |
|---|---|
| [config/index.md](config/index.md) | Vue d'ensemble et ordre de chargement |
| [config/minimal.md](config/minimal.md) | Squelette de configuration minimale |
| [config/basic.md](config/basic.md) | Section `basic` : dimension, format, précision, chemins |
| [config/geometry.md](config/geometry.md) | Section `geometry` : tailles, grilles, zones solides et corps IBM |
| [config/flow.md](config/flow.md) | `flowProperties` : viscosité, équation d'état, canaux de propriétés |
| [config/thermal.md](config/thermal.md) | Section thermique : conductivité, capacité, rayonnement, normalisation de T |
| [config/chemical.md](config/chemical.md) | Section chimie : réactions, espèces, forme de diffusion |
| [config/ic.md](config/ic.md) | Section `initialCondition` |
| [config/bc.md](config/bc.md) | Section `boundaryConditions` |
| [config/output.md](config/output.md) | Sorties : cadence VTK, cadence des checkpoints |
| [config/velocity_profile.md](config/velocity_profile.md) | Profils de vitesse d'entrée (non uniformes / jet) : contrat |
| [config/multiphysics.md](config/multiphysics.md) | Couplage multiphysique : combinaisons de clés lorsque plusieurs sont actives |
| [config/YAML_best_practices.md](config/YAML_best_practices.md) | Conventions YAML et erreurs courantes |

## 5 API Python (`docs/api/`)

| Document | Sujet |
|---|---|
| [api/index.md](api/index.md) | Vue d'ensemble de l'API et points d'entrée publics |
| [api/app.md](api/app.md) | Couche application et orchestration d'exécution |
| [api/cli.md](api/cli.md) | Arguments de ligne de commande et codes de sortie |
| [api/solver-2d.md](api/solver-2d.md) ｜ [api/solver-3d.md](api/solver-3d.md) ｜ [api/slbm.md](api/slbm.md) | Classes de solveur : construction et setters |
| [api/scalar.md](api/scalar.md) | Interface de transport scalaire (température/espèces) |
| [api/chemistry.md](api/chemistry.md) | Sources chimiques et interface de cinétique |
| [api/sampling.md](api/sampling.md) | Échantillonnage, conventions de volume et de volume annulaire |
| [api/enums.md](api/enums.md) | Énumérations : modes de streaming, modèles de collision, de frontière, de force |

## 6 Contrats de conception (`docs/design/`)

| Document | Sujet |
|---|---|
| [design/README.md](design/README.md) | Index des documents de conception et ordre de lecture |
| [design/solver_naming_unification.md](design/solver_naming_unification.md) | Vocabulaire du pipeline : `ab_step_*` / `aa_step_*` / nommage des setters |
| [design/evolution_refresh_device_only.md](design/evolution_refresh_device_only.md) | Rafraîchissement de l'évolution côté dispositif uniquement : contraintes et conséquences |
| [design/ax_nonisothermal_variable_density.md](design/ax_nonisothermal_variable_density.md) | ax non isotherme à densité variable : équations, conventions de variables, frontières |

Les notes de conception datées (organigrammes d'algorithme, rétrospectives, études de faisabilité,
instantanés de classification des gardes, enregistrements de restructuration) sont des **instantanés
historiques** conservés comme preuves selon R72 ; elles ne sont pas listées individuellement ici.

## 7 Théorie, données externes et arbitrages

| Document | Sujet |
|---|---|
| [theory/README.md](theory/README.md) | Dérivations de propriétés/formules déplacées hors du code |
| [reference/pyrolysis_kinetics_schemes.md](reference/pyrolysis_kinetics_schemes.md) | Schémas de cinétique de pyrolyse et provenance des paramètres |
| [TDW_retired.md](TDW_retired.md) | Arbitrages sur les commutateurs retirés et leurs conditions de retrait |

## 8 Conventions et environnement

| Document | Sujet |
|---|---|
| [CONVENTIONS/PATHS.md](CONVENTIONS/PATHS.md) | Conventions de chemins et de gestion de fichiers |

## 9 Intégration automatisation

| Document | Sujet |
|---|---|
| [LBM_TOOLBOX_PLUGIN.en.md](LBM_TOOLBOX_PLUGIN.en.md) | Interface du greffon « toolbox » |

## 10 Preuves et historique (à parcourir par répertoire)

| Emplacement | Contenu |
|---|---|
| [audit/](audit/) | Instantanés d'audit (datés) ; les lectures sont rattachées au commit utilisé |
| [../tests/docs/experiments/](../tests/docs/experiments/) | Rapports d'expérience et registres de mesures (datés) |
| [devlog/INDEX.md](devlog/INDEX.md) | Index du journal de développement (un fichier par jour, en ajout seul) |
| [archive/](archive/) | Archives : index de migration du fichier de règles, contexte ancien |
| [figures/](figures/) | Figures versionnées (générées par script, citées par les rapports) |

Le registre de preuves de la passe de decouplage du 2026-11-01 (phrase d'origine -> traitement -> emplacement de la preuve) est [audit/core_docs_case_decoupling_2026-11-01.md](audit/core_docs_case_decoupling_2026-11-01.md).

Références : les articles ne sont **pas** suivis ici (`.gitignore` les marque local-only, AGENTS R77).
Ne citez une référence qu'à un emplacement vérifiable du dépôt — extrait cité dans le rapport concerné ou
fichier texte sous `tests/docs/experiments/` — jamais à un chemin inventé.
