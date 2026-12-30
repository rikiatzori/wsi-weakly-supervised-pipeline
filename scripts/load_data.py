import csv
import os
import h5py
import torch
import pandas as pd
import config
from sklearn.model_selection import train_test_split
import numpy as np

# Estrazione dati execl
def metadata_read():

    # Lettura dati
    df = pd.read_excel(config.Percorso_metadati) # apro il file excel in lettura, dati ordinati per classificazione tumore
    wsi_names = df['ID'].tolist() # mi salvo gli id per ogni wsi 
    labels = df['DIAGNOSIS'].tolist() # mi salvo i valori in formato stringa dalla colonna delle diagnosi 
    new_labels = []
    # Converto le etichette in interi 0 maligno 1 benigno 2 incerto
    for i in labels:
        if i.startswith("M") :
            new_labels.append(1)    # 1 equivale a diagnosi maligna
        elif i.startswith("N"):
            new_labels.append(0)    # 0 equivale a diagnosi benigna    
        else:
            new_labels.append(2)    # 2 equivale a diagnosi incerta    

    # Gli ID paziente servono per mantenere insieme le WSI dello stesso paziente durante la cross‑validazione, 
    # evitando data leakage. La colonna userID è stata aggiunta manualmente nel file Excel per gestire i casi multi‑WSI.
    patient_ids = df['userID'].tolist() 

    return wsi_names,new_labels,patient_ids

# Suddivisione train/test , rispettando i pazienti
def split_train_test(labels,patient_ids, test_size = config.TEST_SIZE, seed = config.SPLIT_SEED):

  
    # Posizioni (indici di riga) delle WSI nei due insiemi, non ID paziente:
    # load() le usa per scegliere le righe di wsi_names, labels e patient_ids
    train_indices = []
    test_indices = []


    train_patients , \
    test_patients, _,_ = train_test_split(patient_ids , labels , test_size=test_size,\
                                          random_state= seed , stratify = labels)  # stratify evita suddivisioni sbilanciate (es. tutti i cari rari STUMP finiscano nel test set)

    # In questo modo riesco ad evitare che nei due sottoinsiemi appena creati ci sia l'id dello stesso paziente 
    for i,id in enumerate(patient_ids):
        if id in train_patients :
            train_indices.append(i)
        elif id in test_patients:
            test_indices.append(i)
            
    
    return test_indices,train_indices

# Caricamento embeddings singolo encoder
def load(encoder_name,encoder_type ,wsi_names,new_labels,patient_ids,ids_list = None):

    

    # Conversione in embedding
    if ids_list is None:
        ids_list = range(len(wsi_names))
    out_labels =[]
    out_patient_ids =[]

    features_list =  []

    for i in ids_list: # per ogni file .h5 

        if encoder_type == "patch_enc":
            path = config.percorsi_patch_embedding[encoder_name] + wsi_names[i] + ".h5"
        else:
            path = config.percorsi_slide_embedding[encoder_name] + wsi_names[i] + ".h5"

        with  h5py.File(path,"r") as f: # accedo al file in lettura 
            emb = f['features'][:] # mi salvo le feature 
            features_list.append(torch.tensor(emb).unsqueeze(0)) # inserisco le feature in un tensore e alla fine del ciclo avro un array di tensori
        out_labels.append(new_labels[i])
        out_patient_ids.append(patient_ids[i])

    return features_list,out_labels,out_patient_ids

# Applicazione Early fusion / Weighted fusion
def load_features_combined_EF_WF(encoders, encoder_type, wsi_names, new_labels, patient_ids, type_of_fusion, ids_list=None):

    # Carica gli embedding di più encoder e li combina secondo la strategia scelta.

    # Selezione percorsi base
    if ids_list is None:
        ids_list = range(len(wsi_names))

    # Mappa dei percorsi in base al tipo di encoder
    if encoder_type == "patch_enc":
        base_paths = config.percorsi_patch_embedding
    else:  # slide_enc
        base_paths = config.percorsi_slide_embedding


    

    out_labels = []
    out_patient_ids = []
    features_combined = []

    # Ciclo su ogni wsi selezinata
    for idx_wsi in ids_list:
        tensors = []

        # Carica gli embedding per ogni encoder richiesto
        for enc in encoders:
            path = base_paths[enc] + wsi_names[idx_wsi] + ".h5"
            with h5py.File(path, "r") as f:
                emb = f["features"][:]  # array (num_patches, dim) o (dim,)
                tens = torch.tensor(emb).unsqueeze(0)  # aggiunge dimensione batch
                tensors.append(tens)


        if type_of_fusion == "earlyFusion":
            # Early fusion: concatenazione lungo la dimensione delle feature
            # Esempio: univ1 (1, 889, 1024) + univ2 (1, 889, 1536) → (1, 889, 2560)
            combined = torch.cat(tensors, dim=-1)

        elif type_of_fusion == "weightedFusion":

            # Restituisce la lista di tensori: la fusione la fa il modello durante il training
            combined = tensors

        else:
            raise ValueError("Fusion type non riconosciuto. Usare 'earlyFusion' o 'weightedFusion'.")

        # Accumula i risultati
        features_combined.append(combined)
        out_labels.append(new_labels[idx_wsi])
        out_patient_ids.append(patient_ids[idx_wsi])

    # Per early fusion aggiorniamo la dimensione delle feature 
    if type_of_fusion == "earlyFusion" and  encoder_type == "patch_enc":
        # Calcola la dimensione totale concatenata (somma delle dimensioni di tutti gli encoder)
        config.FEATURE_DIM_COMBINED = sum(config.FEATURE_DIM[enc] for enc in encoders)


    return features_combined, out_labels, out_patient_ids
