import h5py
import config
import json
import os
import numpy as np
from pathlib import Path
import load_data as ld
import torch 
import torch.optim 
from collections import defaultdict




# Cache per i mapping: chiave = (ref_encoder, target_encoder) -> mapping (dict)
mapping_cache = {}

# Encoder di riferimento: quello con le patch che coprono meno tessuto (griglia più fitta).
# Si divide per l'ingrandimento perché 256px a 10x coprono il doppio di 256px a 20x.
def get_ref_encoder(encoders):

    return min(encoders, key=lambda e: config.PATCH_SIZE[e] / config.MAGNIFICATION[e])

# Si occupa di caricare le coordinate di una wsi per un determinato encoder 
def load_patch_coords(encoder_name: str) -> dict:

    coords_path = config.percorsi_coords_patch_level[encoder_name]
    coords_dict = {}

    # Scorriamo tutti i file che contengono le features 
    for filename in os.listdir(coords_path):

        if not filename.endswith(".h5"):
            continue
        
    
        # Ogni file rappresenta una wsi
        wsi_name = filename.replace("_patches.h5", "") 

        # Apriamo il file corrente in modalità lettura
        with h5py.File(os.path.join(coords_path, filename), "r") as f:

            # Raccogliamo le coordinate x e y di origine per ogni patch 
            # ottenendo cosi un array di forma (N,2) dove N è il numero di patch
            coords_xy = f["coords"][:] 

            # Le coordinate sono espresse a livello 0 (massima risoluzione), quindi anche il lato
            # della patch deve esserlo. TRIDENT lo salva in patch_size_level0
            # (es. 256px a 20x = 512px su una WSI acquisita a 40x)
            if "patch_size_level0" not in f["coords"].attrs:
                raise KeyError(f"Attributo patch_size_level0 assente in {filename}: rigenera le coordinate con TRIDENT")
            size_level0 = int(f["coords"].attrs["patch_size_level0"])

            # Raccogliamo la superfice totale che raccoglie la wsi in larghezza e altezza
            coords_with_wh = \
                np.hstack([ # invece np.hstack concatena la matrice originale da cui partivamo con quella ottenuta 
                    coords_xy, 
                    np.full((coords_xy.shape[0], 2), size_level0) # np.full crea una matrice shape[0] * 2 riempita con il lato della patch a livello 0
                ])  # shape (N, 4)

            coords_dict[wsi_name] = coords_with_wh  # (x, y, width, height)

            # Es : wsi composta da 3 patch
            """
            coords_xy        +        size_level0 
            [10 , 20]                 [256, 256]
            [30 , 40]                 [256, 256]
            [50 , 60]                 [256, 256]

            [
                [10, 20, 256, 256],
                [30, 40, 256, 256],
                [50, 60, 256, 256]
            ]
            """



    return coords_dict

# Genero il mapping spaziale tra due encoder 
def generate_mapping(ref_encoder, target_encoder):

    """
    Creo un dizionario che per ogni patch dell'encoder target (quello grande)
    mi dice quali patch dell'encoder di riferimento (quello piccolo) la intersecano.
    Questo mi serve poi per aggregare le feature del riferimento sulla griglia del target.
    """

    # Carico le coordinate di tutti e due gli encoder
    ref_coords = load_patch_coords(ref_encoder)
    target_coords = load_patch_coords(target_encoder)

    mapping = {}  # Qui salverò il risultato finale

    # Prendo solo le WSI che hanno coordinate per ENTRAMBI gli encoder
    for wsi_name in set(ref_coords.keys()) & set(target_coords.keys()):

        # Prendo le coordinate di questa specifica WSI per entrambi
        coords_ref = ref_coords[wsi_name]
        coords_target = target_coords[wsi_name]

        mapping[wsi_name] = {}  # Inizializzo il dizionario per questa WSI

        # Costruisco una GRIGLIA per velocizzare il calcolo
        if len(coords_ref) == 0 or len(coords_target) == 0:
            continue
        grid_size = int(coords_ref[0, 2])  # ogni cella ha la dimensione della patch di riferimento (livello 0)
        grid = {}  

        # Per ogni patch del riferimento, la metto nella sua cella
        for idx_ref, (x, y, w, h) in enumerate(coords_ref):

            cell_x = int(x // grid_size)
            cell_y = int(y // grid_size)

            if (cell_x, cell_y) not in grid:
                grid[(cell_x, cell_y)] = []
            grid[(cell_x, cell_y)].append(idx_ref)

        # Per ogni patch del target, cerco le patch dell'encoder di riferimento che la intersecano
        for idx_target, (x, y, w, h) in enumerate(coords_target):

            # Calcolo quali celle della griglia copre questa patch target
            # Si parte da una cella prima: una patch di riferimento che inizia lì può sporgere nel target
            start_cx = int(x // grid_size) - 1
            end_cx = int((x + w) // grid_size)
            start_cy = int(y // grid_size) - 1
            end_cy = int((y + h) // grid_size)

            intersecting_ref = []  # Qui salverò gli indici delle patch riferimento che intersecano

            # Scansiona SOLO le celle che la patch target copre
            for cx in range(start_cx, end_cx + 1):

                for cy in range(start_cy, end_cy + 1):

                    # Prendo tutte le patch riferimento in quella cella
                    for idx_ref in grid.get((cx, cy), []):
                        
                        # Salvo le coordinate 
                        xr, yr, wr, hr = coords_ref[idx_ref]

                        # Controllo se c'è intersezione effettiva tra la patch dell'encoder di 
                        # riferimento e la patch dell'encoder di targt
                        if (xr < x + w and xr + wr > x and
                            yr < y + h and yr + hr > y):

                            intersecting_ref.append(idx_ref)

            # Salvo la lista di intersezioni per questa patch target, es ( wsi:0,patch_target:1 = indice patch riferimento)
            mapping[wsi_name][idx_target] = intersecting_ref

    return mapping

def get_mapping(ref_encoder, target_encoder):

    key = (ref_encoder, target_encoder)

    if key not in mapping_cache:
        mapping_cache[key] = generate_mapping(ref_encoder, target_encoder)
    return mapping_cache[key]

# Caricamento embedding per gli encoder e allineamento spaziale sulla griglia 
def load_multiscale_fused(encoders, encoder_type, wsi_names, new_labels, patient_ids, type_of_fusion, ids_list=None):


    # Se non mi viene detto quali WSI caricare, le prendo tutte
    if ids_list is None:
        ids_list = range(len(wsi_names))

    # Scelgo il riferimento: l'encoder con la patch size più piccola
    # Perché così ho la griglia più fitta e posso allineare tutti gli altri.
    ref_encoder = get_ref_encoder(encoders)

    # Carico gli embedding del riferimento di forma (1, num_patches_ref, dim_ref)
    features_ref, _, _ = ld.load(ref_encoder, encoder_type, wsi_names, new_labels, patient_ids, ids_list)
    features_ref = [t.squeeze(0) for t in features_ref]  # tolgo la dimensione batch (1, ...)

    # Preparo il contenitore per i dati allineati
    # Per ogni encoder, avrò due liste: una per il riferimento e una per il target allineato.
    multiscale_data = {enc: {"ref_emb": [], "target_agg": []} for enc in encoders}

    # Processa un encoder alla volta
    for enc in encoders:

        if enc == ref_encoder:
            # Se è il riferimento, uso gli stessi embedding come "target allineato"
            #     (perché il riferimento è già sulla sua griglia)
            for i, idx_wsi in enumerate(ids_list):
                ref_emb = features_ref[i]  # (num_patches_ref, dim_ref)
                multiscale_data[enc]["ref_emb"].append(ref_emb)
                multiscale_data[enc]["target_agg"].append(ref_emb) 
        else:
            # Se è un target, devo allinearlo sulla griglia del riferimento

            # Carico gli embedding del target
            features_target, _, _ = ld.load(enc, encoder_type, wsi_names, new_labels, patient_ids, ids_list)
            features_target = [t.squeeze(0) for t in features_target]

            # Prendo il mapping spaziale (riferimento → target) dalla cache
            mapping = get_mapping(ref_encoder, enc)

            # Per ogni WSI...
            for i, idx_wsi in enumerate(ids_list):
                wsi_name = wsi_names[idx_wsi]
                ref_emb = features_ref[i]          # (num_patches_ref, dim_ref)
                target_emb = features_target[i]    # (num_patches_target, dim_target)
                # Prendo gli embedding di riferimento e target per questa specifica WSI.
                mapping_wsi = mapping.get(wsi_name, {})

                # Costruisco il mapping inverso: per ogni patch del riferimento,
                # quali patch del target la intersecano.
                inv_mapping = defaultdict(list)
                for patch_target_idx, ref_indices in mapping_wsi.items():
                    for r_idx in ref_indices:
                        inv_mapping[r_idx].append(patch_target_idx)

                # Aggrego il target su ogni patch del riferimento
                agg_target = []
                for r_idx in range(ref_emb.shape[0]):
                    target_indices = inv_mapping.get(r_idx, [])
                    if target_indices:
                        # Prendo le patch target che intersecano questa patch ref
                        target_selected = target_emb[target_indices]  # (n, dim_target)
                        target_agg = torch.mean(target_selected, dim=0)  # media dimensione (dim_target)
                    else:
                        # Se nessuna intersezione, uso zeri
                        target_agg = torch.zeros(target_emb.shape[1])

                    agg_target.append(target_agg)

                # Stack per ottenere (num_patches_ref, dim_target)
                # Ora target_agg_tensor ha lo stesso numero di patch del riferimento.
                target_agg_tensor = torch.stack(agg_target)

                # Salvo nel dizionario: per questo encoder e questa WSI
                multiscale_data[enc]["ref_emb"].append(ref_emb) # l'embedding del riferimento per questa WSI
                multiscale_data[enc]["target_agg"].append(target_agg_tensor) # il target aggregato sulla griglia del riferimento).

    # Preparo etichette e ID paziente per le WSI selezionate
    out_labels = [new_labels[idx] for idx in ids_list]
    out_patient_ids = [patient_ids[idx] for idx in ids_list]

    # Passo tutto alla funzione che applica la fusione (early o weighted)
    return early_or_weighted_fusion(type_of_fusion, ids_list, encoders, multiscale_data, out_labels, out_patient_ids)

# Applica early o weighted fusion tra il riferimento e i target (già allineati).
def early_or_weighted_fusion(type_of_fusion, ids_list, encoders, multiscale_data, out_labels, out_patient_ids):


    # Determina il riferimento una volta (costante)
    ref_encoder = get_ref_encoder(encoders)

    features_combined = []

    for i, idx_wsi in enumerate(ids_list):
        
        if type_of_fusion == "earlyFusion":

            fused_per_encoder = []
            for enc in encoders:
                # Per il riferimento, target_agg contiene già i suoi embedding
                fused_per_encoder.append(multiscale_data[enc]["target_agg"][i])  # (num_patches_ref, dim_enc)

            # Concatena tutti i tensori fusi (uno per encoder)
            final_combined = torch.cat(fused_per_encoder, dim=-1)

            # Aggiungi dimensione batch
            features_combined.append(final_combined.unsqueeze(0))

        elif type_of_fusion == "weightedFusion":

            # Raccogli i tensori allineati: riferimento + tutti i target
            flat_list = []
            # Aggiungi il riferimento una volta
            flat_list.append(multiscale_data[ref_encoder]["ref_emb"][i])   # ref_emb del riferimento
            # Aggiungi i target (escluso il riferimento)
            for enc in encoders:
                if enc != ref_encoder:
                    flat_list.append(multiscale_data[enc]["target_agg"][i])  # target allineato
            # Per weighted fusion, passiamo la lista di tensori al modello
            features_combined.append(flat_list)  # nessun unsqueeze, è già una lista

        else:
            raise ValueError("Fusion type non supportato per multi-scala")

        if type_of_fusion == "earlyFusion":
            config.FEATURE_DIM_COMBINED = features_combined[0].shape[-1]
            

    return features_combined, out_labels, out_patient_ids