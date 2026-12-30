
import os


# ============================================================
# PERCORSI DATASET
# ============================================================

Percorso_base = r"D:\Datasets\SOPHIE\processed_uni"
Percorso_embeddings = r"D:\Datasets\SOPHIE\processed_CONCHv15\20.0x_512px_0px_overlap\features_conch_v15\\"
Percorso_metadati = r"D:\Datasets\SOPHIE\SOPHIE_dataset\metadata\SOPHIE_DATASET.xlsx"

# Early fusion (concatenazione)

percorsi_patch_embedding = {"univ1": r"D:\Datasets\SOPHIE\processed_UNIv1\20.0x_256px_0px_overlap\features_uni_v1\\",
                      "univ2": r"D:\Datasets\SOPHIE\processed_UNIv2\20.0x_256px_0px_overlap\features_uni_v2\\",
                      "conchv15": r"D:\Datasets\SOPHIE\processed_CONCHv15\20.0x_512px_0px_overlap\features_conch_v15\\",
                      "conchv1": r"D:\Datasets\SOPHIE\processed_CONCHv1\20.0x_512px_0px_overlap\features_conch_v1\\",
                      "prov-gigapath": r"D:\Datasets\SOPHIE\processed_Prov-Gigapath\20.0x_256px_0px_overlap\features_gigapath\\",
                      "virchow": r"D:\Datasets\SOPHIE\processed_Virchow\20.0x_224px_0px_overlap\features_virchow\\",
                      "ctranspath": r"D:\Datasets\SOPHIE\processed_CTransPath\10.0x_256px_0px_overlap\features_ctranspath\\" }


percorsi_coords_patch_level= {"univ1": r"D:\Datasets\SOPHIE\processed_UNIv1\20.0x_256px_0px_overlap\patches\\",
                      "univ2": r"D:\Datasets\SOPHIE\processed_UNIv2\20.0x_256px_0px_overlap\patches\\",
                      "conchv15": r"D:\Datasets\SOPHIE\processed_CONCHv15\20.0x_512px_0px_overlap\patches\\",
                      "conchv1": r"D:\Datasets\SOPHIE\processed_CONCHv1\20.0x_512px_0px_overlap\patches\\",
                      "prov-gigapath": r"D:\Datasets\SOPHIE\processed_Prov-Gigapath\20.0x_256px_0px_overlap\patches\\",
                      "virchow": r"D:\Datasets\SOPHIE\processed_Virchow\20.0x_224px_0px_overlap\patches\\",
                      "ctranspath": r"D:\Datasets\SOPHIE\processed_CTransPath\10.0x_256px_0px_overlap\patches\\" }




percorsi_slide_embedding = {"mean-univ2": r"D:\Datasets\SOPHIE\processed_UNIv2\20.0x_256px_0px_overlap\slide_features_mean-uni_v2\\",
                      "feather": r"D:\Datasets\SOPHIE\processed_CONCHv15\20.0x_512px_0px_overlap\slide_features_feather\\",
                      "prism": r"D:\Datasets\SOPHIE\processed_Virchow\20.0x_224px_0px_overlap\slide_features_prism\\",
                      "chief": r"D:\Datasets\SOPHIE\processed_CTransPath\10.0x_256px_0px_overlap\slide_features_chief\\" }



# ============================================================
# PARAMETRI DATASET
# ============================================================
CLASS_NAMES = ["SN","SM","STUMP"]
NUM_CLASSES = len(CLASS_NAMES)
FEATURE_DIM = {"univ1": 1024, "univ2": 1536, "conchv15": 768,"conchv1": 512, "ctranspath": 768 , 
               "virchow" : 2560 , "prov-gigapath" : 1536 , "chief" :768 ,"mean-univ2" : 1536 ,"feather" : 512,"prism" :1280  }
FEATURE_DIM_COMBINED = 0 
PATCH_SIZE = {"univ1": 256 ,
                      "univ2": 256,
                      "conchv15": 512 ,
                      "conchv1": 512 ,
                      "prov-gigapath": 256 ,
                      "virchow": 224 ,
                      "ctranspath": 256 }
MAGNIFICATION = {
    "univ1": 20,
    "univ2": 20,
    "conchv1": 20,
    "conchv15": 20,
    "virchow": 20,
    "prov-gigapath": 20,
    "ctranspath": 10,
}
# ============================================================
# IPERPARAMETRI TRAINING PATCH ENC
# ============================================================

LEARNING_RATE = [1e-4,5e-5,1e-5]
EPOCHS = [10,15,20] # numero di epoche per l'addestramento 
N_FOLDS = 4 # numero di fold per la cross-validation (usiamo 3 parti per il train e 1 per il test , ovviamente il contenuto delle parti varia )
BATCH_SIZE = 1  # ogni batch è una WSI (le patch hanno dimensioni variabili)
WEIGHT_DECAY = [0,1e-5,1e-4]
DROPOUT = [0.0,0.2,0.3]  # per ora 
EARLY_STOP_PATIENCE = 5
TEST_SIZE = 0.15
SPLIT_SEED = 16


# ============================================================
# IPERPARAMETRI TRAINING SLIDE ENC
# ============================================================

param_grid = {
    "n_estimators": [100, 200, 300],
    "max_depth": [5, 10, 15, None] ,
    "min_samples_split" : [2, 5, 10] ,
    "min_samples_leaf": [1, 2, 4],
    "max_features": ['sqrt', 'log2', 0.3, 0.5]

}


# ============================================================
# PARAMETRI MODELLO MIL
# ============================================================

MIL_MODEL_NAME = "abmil" # Nome del modello MIL da usare (abmil, clam, transmil)
USE_PRETRAINED = True               # usare pesi pre-addestrati FEATHER
MODEL_MAP = { "univ1":"abmil.base.uni.pc108-24k",
              "univ2":"abmil.base.uni_v2.pc108-24k",
              "conch":"abmil.base.conch_v15.pc108-24k",
              "ctranspath":"abmil" }

# ============================================================
# ALTRO
# ============================================================

is_Late_fusion = False

RESULTS_DIR = r"E:\RiccardoA\results\Patch_encoder\\"  # Cartella dove salvare i risultati (metriche, log)

