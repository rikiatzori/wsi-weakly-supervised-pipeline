# Pipeline weakly supervised per l'analisi di Whole Slide Images

Codice della tesi *"Sviluppo di una pipeline weakly supervised per l'analisi di whole slide images"* di Riccardo Atzori.

La pipeline classifica automaticamente immagini istopatologiche (WSI) di tumori spitzoidi del dataset SOPHIE usando solo l'etichetta dell'intera slide, senza annotazioni a livello cellulare. Confronta diversi modelli di Multiple Instance Learning (MIL) e diversi foundation model istopatologici, usati da soli o combinati con tecniche di fusione.

**Classi:** `SN` (benigno, 0), `SM` (maligno, 1), `STUMP` (incerto, 2).

## Come funziona

1. **Pre-processing:** TRIDENT estrae patch e feature dalle WSI.
2. **Classificazione a livello di patch:** modelli MIL sulle feature dei patch encoder.
3. **Classificazione a livello di slide:** classificatori scikit-learn sulle feature degli slide encoder.
4. **Fusione:** early, weighted e late fusion tra encoder, più early e weighted fusion tra patch di dimensioni diverse (multi-scala).

La valutazione usa una cross-validation a 4 fold raggruppata per paziente e un test set separato.

## Struttura

| Percorso | Contenuto |
| --- | --- |
| `scripts/main.py` | punto di ingresso da riga di comando |
| `scripts/config.py` | percorsi dei dati, encoder, iperparametri |
| `scripts/load_data.py` | lettura di metadati e feature, divisione train/test per paziente |
| `scripts/train_eval_patch_enc.py` | addestramento e valutazione dei modelli MIL |
| `scripts/train_eval_slide_enc.py` | addestramento e valutazione sugli slide encoder |
| `scripts/train_eval_slide_weighted.py` | weighted fusion addestrabile per gli slide encoder |
| `scripts/weighted_fusion.py`, `late_fusion.py`, `multiscale_fusion.py` | tecniche di fusione |
| `scripts/utils.py` | creazione dei modelli, training, metriche, grafici |
| `results/` | metriche e grafici degli esperimenti |

## Installazione

Ambiente usato: Python 3.10.20, PyTorch 2.5.1 (CUDA 12.1), scikit-learn 1.7.2, NumPy 1.26.4, pandas 2.3.3, h5py 3.16.0.

TRIDENT e MIL-Lab non sono inclusi. Vanno scaricati nella cartella principale, nelle versioni usate per la tesi:

```bash
git clone https://github.com/mahmoodlab/trident.git
git -C trident checkout 78d7002f1f8087edb8f18a067be92897b4ac0e8e
pip install -e ./trident

git clone https://github.com/mahmoodlab/MIL-Lab.git
git -C MIL-Lab checkout dfc3c17ca6876a8f9bd33a9162c40f2c22631d9d
pip install -e ./MIL-Lab

pip install pandas openpyxl h5py scikit-learn matplotlib
pip install git+https://github.com/oval-group/smooth-topk future   # richiesti da CLAM (serve una GPU)
```

Per lo slide encoder CHIEF servono anche il suo codice e i suoi pesi, con il percorso indicato in `trident/trident/slide_encoder_models/local_ckpts.json`.

## Dati

Il dataset e le feature estratte **non sono inclusi**. Prima di eseguire, aggiorna in `scripts/config.py`:

- `Percorso_metadati`: file Excel con le colonne `ID` (nome della WSI), `DIAGNOSIS` e `userID` (paziente);
- `percorsi_patch_embedding`, `percorsi_coords_patch_level`, `percorsi_slide_embedding`: cartelle prodotte da TRIDENT;
- `RESULTS_DIR`: cartella dei risultati. I grafici hanno sempre lo stesso nome, quindi ogni esecuzione sovrascrive i precedenti.

| Patch encoder | Ingrandimento | Patch (px) |
| --- | --- | --- |
| `univ1`, `univ2`, `prov-gigapath` | 20x | 256 |
| `conchv1`, `conchv15` | 20x | 512 |
| `virchow` | 20x | 224 |
| `ctranspath` | 10x | 256 |

Slide encoder: `mean-univ2`, `feather`, `prism`, `chief`.

## Uso

```bash
cd scripts

# Un solo patch encoder con ABMIL
python main.py --encoder_type patch --mode single_encoder --model_or_classificator abmil --encoders virchow

# Early fusion tra encoder con stessa patch e stesso ingrandimento
python main.py --encoder_type patch --mode classic_fusion --fusion early --model_or_classificator abmil --encoders univ1 univ2

# Weighted fusion multi-scala
python main.py --encoder_type patch --mode multi_scale_fusion --fusion weighted --model_or_classificator abmil --encoders virchow univ2

# Late fusion: media delle probabilità degli encoder indicati
python main.py --encoder_type patch --mode classic_fusion --fusion late --model_or_classificator abmil --encoders univ1 univ2 virchow

# Slide encoder con random forest
python main.py --encoder_type slide --mode single_encoder --model_or_classificator random_forest --encoders feather
```

- **Modelli MIL** confrontati: `abmil`, `clam`, `dftd`, `dsmil`, `ilra`, `transformer`, `transmil`, `wikg`.
- **Classificatori per gli slide encoder:** `random_forest`, `gradient_boosting`, `extra_trees`, `svm`, `knn`, `mlp`. Con la weighted fusion il nome indicato viene ignorato: si usa un classificatore PyTorch addestrato insieme alla fusione.

## Risultati principali

- I modelli a livello di patch hanno raggiunto un'accuratezza maggiore rispetto agli slide encoder.
- Le tecniche di fusione hanno portato miglioramenti modesti.
- La fusione multi-scala non ha dato miglioramenti significativi.

Il dataset è di dimensioni limitate, quindi i risultati vanno letti con cautela.

## Crediti

Il progetto usa [TRIDENT](https://github.com/mahmoodlab/trident) e [MIL-Lab](https://github.com/mahmoodlab/MIL-Lab) del Mahmood Lab, distribuiti con licenza CC BY-NC-ND 4.0.
