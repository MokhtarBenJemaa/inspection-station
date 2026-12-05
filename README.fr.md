

# Station d'inspection visuelle temps réel — IA + automate + jumeau numérique
https://github.com/user-attachments/assets/6c9b4edc-cfa8-481c-8777-8373a8470c7a

**Français** · [English](README.md)

Une station d'inspection qui va de l'image jusqu'à l'actionneur : un modèle de détection d'anomalies décide si
chaque pièce est **OK** ou **NOK**, un **automate CODESYS** (Ladder) suit la pièce le long de la ligne, et le
vérin d'un convoyeur simulé dans **Factory I/O** éjecte les pièces défectueuses. Le modèle est entraîné
**uniquement sur des pièces conformes** : il ne voit jamais un défaut pendant l'apprentissage.

![Cartes de chaleur sur MVTec AD bottle](results/heatmaps/grid.png)

## Résultats (Phase 1 — PatchCore sur MVTec AD *bottle*)

| Backbone | AUROC image | AUROC pixel | Latence moyenne / p95 | Taux d'échappement | Taux de faux rejets |
|---|---|---|---|---|---|
| WideResNet50 (layer2+3, coreset 10 %) | **1,000** | **0,986** | **66 / 74 ms** (RTX 2050) | 0 % (0/63) | 5 % (1/20)* |

\* Le seuil est le 99ᵉ percentile des scores des seules images conformes ; sur MVTec, ce sont les mêmes 20 images
conformes de test qui fixent le seuil et mesurent le taux de faux rejets, si bien que ce chiffre est fixé par
construction. Détails et limites : [RESULTS.md](RESULTS.md) (en anglais).

## Architecture

```
 Image (upload / caméra)                       CODESYS Control Win (automate logiciel, cycle 20 ms)
        │                                        ┌────────────────────────────────────────────┐
        ▼                                        │ chien de garde · handshake · FIFO de suivi │
 PatchCore (anomalib) ── verdict ──OPC UA──────► │ indexage · cycle d'éjection · compteurs    │
 Application Streamlit  (chiffré, user/mdp)      └────────────────┬───────────────────────────┘
        ▲                                                         │ Modbus TCP (127.0.0.1:502)
        └──────────── compteurs / état ◄─────────────────────────┘
                                                 Scène Factory I/O : émetteur, 2 convoyeurs,
                                                 2 capteurs, vérin + fins de course, removers
```

* **Python → automate (OPC UA, port 4840) :** `xVerdictNOK`, `xNewPart`, `xHeartbeat`, `xReset` ; l'automate
  répond `xAck`, `xVisionFault` et les compteurs. Handshake demande / acquittement, battement de cœur toutes les 0,5 s.
* **Automate ↔ Factory I/O (Modbus TCP) :** 4 entrées TOR (capteurs et fins de course du vérin), 4 bobines
  (2 convoyeurs, vérin, émetteur).
* **Sûreté par conception (fail-safe) :** pas de battement de cœur pendant 2 s, ou une boîte qui arrive sans
  verdict → la boîte est rejetée.
* **Suivi des pièces :** une FIFO de 16 places (`FB_FifoBool`) applique le *n*-ième verdict à la *n*-ième boîte
  qui arrive au vérin.

## Organisation du dépôt

| Chemin | Contenu |
|---|---|
| `app/` | Interface Streamlit : envoi d'images, carte de chaleur + verdict, envoi à l'automate, compteurs en direct, historique, simulation de ligne |
| `vision/inspector.py` | Inférence locale avec le modèle PatchCore exporté |
| `scripts/phase1_train.py` | Téléchargement de MVTec AD, entraînement de PatchCore, évaluation, export (`models/<catégorie>/`) |
| `phase1_patchcore_colab.ipynb` | Le même pipeline sous forme de notebook Colab |
| `plc_link.py` | Client OPC UA (`PlcLink`) : handshake, battement de cœur, connexion chiffrée |
| `tools/` | Diagnostic OPC UA : liste des politiques de sécurité du serveur (`run_endpoints.bat`), test clavier de la boucle automate sans IA (`run_plc_link.bat`) |
| `plc/` | Programme automate : `InspectionStation.project` (CODESYS V3.5 SP22), `InspectionStation.xml` (export PLCopenXML, lisible sans CODESYS), sources `.st`, référence ST de la première version |
| `factoryio/` | Scène Factory I/O |
| `tests/` | Jeu de données synthétique et tests du pont automate et de l'application |
| `RESULTS.md`, `results/` | Métriques, cartes de chaleur, histogramme des scores |
| `README_vision.md` | Installation détaillée et dépannage de la partie vision (en anglais) |

## Technologies

PatchCore (anomalib 2.8, PyTorch, CUDA) · Streamlit · CODESYS V3.5 SP22 (IEC 61131-3 Ladder + ST) ·
OPC UA (asyncua, politiques Basic256Sha256 / AES) · Modbus TCP · Factory I/O

## Lancer le projet

1. **Modèle :** créer l'environnement virtuel (Python 3.12), installer PyTorch avec CUDA, puis
   `python -m pip install -r requirements.txt`. Entraîner et exporter : `python scripts/phase1_train.py`
   (télécharge MVTec *bottle*, écrit `models/bottle/`).
2. **Automate :** ouvrir `plc/InspectionStation.project` dans CODESYS SP22, créer le certificat du serveur OPC UA
   (*Écran de sécurité*), se connecter, télécharger, lancer.
3. **Factory I/O :** ouvrir `factoryio/inspection_station.factoryio`, pilote *Modbus TCP/IP Server* sur
   127.0.0.1:502, Slave ID identique à celui de l'appareil serveur dans CODESYS, puis Play.
4. **Application :** `streamlit run app/streamlit_app.py`, se connecter avec *Secure* coché, et approuver le
   certificat `vision-plclink` dans CODESYS la première fois.

## Leçons apprises

- **Factory I/O doit écouter sur 127.0.0.1, pas sur l'adresse IP du Wi-Fi.** CODESYS se connecte à 127.0.0.1:502.
  Un serveur lié à l'adresse Wi-Fi refuse cette connexion, et l'adresse Wi-Fi change d'un réseau à l'autre.
- **Le Unit ID Modbus dans CODESYS doit correspondre au Slave ID de Factory I/O**, sinon aucune entrée/sortie
  n'est échangée.
- **Le serveur OPC UA de CODESYS SP22 n'offre que des connexions chiffrées.** Il lui faut un certificat serveur
  (*Écran de sécurité*), et le certificat client (`vision-plclink`) doit être déplacé une fois dans *Fiables*.
- **L'émetteur doit produire exactement une boîte par verdict accepté.** Sinon boîtes et verdicts se décalent
  dans la FIFO, et des pièces sont triées avec le verdict d'une autre.
- **L'inférence doit redimensionner exactement comme l'entraînement.** Dans anomalib 2.8,
  `pre_processor.forward()` redimensionne sans anticrénelage (une variante prévue pour l'export ONNX). Cela
  augmentait les scores des pièces conformes et aurait rejeté 55 % des bouteilles bonnes. `vision/inspector.py`
  utilise la transformation de l'entraînement.
- **Streamlit réexécute tout le script à chaque clic** : la session OPC UA et son battement de cœur vivent donc
  dans un thread asyncio persistant (`app/plc_bridge.py`). Sinon, le chien de garde de l'automate se déclencherait
  entre deux clics.

Installation et dépannage de la partie vision : [README_vision.md](README_vision.md) (en anglais).

## Feuille de route

- [x] Chaîne automate : programme Ladder, suivi FIFO, chien de garde, OPC UA + Modbus, jumeau Factory I/O
- [x] Phase 1 : PatchCore validé sur MVTec AD
- [x] Interface d'envoi d'images reliée à l'automate
- [ ] Verrouillage automate « une seule pièce en ligne à la fois » + capteur de confirmation de l'émetteur
- [ ] Jeu de données propre (webcam, éclairage fixe) et déclenchement caméra en temps réel
- [ ] Supervision : suivi de la dérive et alertes (n8n)
- [ ] Vidéo de démonstration de 90 secondes

## Crédits

Jeu de données : **MVTec AD**, Bergmann et al., *MVTec AD — A Comprehensive Real-World Dataset for Unsupervised
Anomaly Detection*, CVPR 2019, sous licence CC BY-NC-SA 4.0. Le jeu de données et les poids entraînés ne sont pas
inclus : ils se régénèrent avec `scripts/phase1_train.py`. Les images d'exemple de `results/heatmaps/` sont dérivées
de MVTec AD et restent sous CC BY-NC-SA 4.0 (attribution, usage non commercial, partage dans les mêmes conditions).
Méthode : Roth et al., *Towards Total Recall in Industrial Anomaly Detection* (PatchCore), CVPR 2022, via
[anomalib](https://github.com/open-edge-platform/anomalib).

Auteur : Mokhtar Ben Jemaa — élève ingénieur en Informatique Industrielle et Automatique, INSAT (Tunisie).
