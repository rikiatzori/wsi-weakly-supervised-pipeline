import config 
import multiscale_fusion 
import load_data 
import numpy as np 
from sklearn.model_selection import GroupKFold 
from sklearn.metrics import accuracy_score, f1_score, recall_score, precision_score, \
    balanced_accuracy_score, matthews_corrcoef, roc_auc_score, confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc 
from sklearn.preprocessing import label_binarize 
import matplotlib.pyplot as plt 
import torch 
import torch.optim 
from src.builder import create_model 
from sklearn.utils.class_weight import compute_class_weight 
import itertools 
import random 
import os  # aggiunto per join
from sklearn.utils import shuffle
import weighted_fusion as wf


# Funzione di supporto per compatibilità (stessa patch size e mag)
def same_patch_and_mag(encoders : list):

    return all( config.PATCH_SIZE[x] == config.PATCH_SIZE[encoders[0]] and 
                config.MAGNIFICATION[x] == config.MAGNIFICATION[encoders[0]] for x in encoders )

def createModel(lr, do, wd, MIL_model, encoders, fusion_type, experiment_mode="single_encoder"):
    """
    Crea il modello MIL appropriato in base alla modalità di esperimento.
    encoders: lista di nomi di encoder (per single_encoder, lista con un elemento).
    """
    if not encoders:
        raise ValueError("La lista degli encoder non può essere vuota.")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Single encoder
    if experiment_mode == "single_encoder":

        if len(encoders) != 1:
            raise ValueError("Per esperimento con single_encoder, fornire esattamente un encoder.")
        
        model = create_model(
            MIL_model,      # Modello MIL scelto
            num_classes=config.NUM_CLASSES, # numero classi possibili di classificazione SM , SN , STUMP 
            in_dim=config.FEATURE_DIM[encoders[0]], # Dimensione della feature nin base al modello MIL
            dropout=do
        )

    # Early o Weighted fusion 
    elif experiment_mode in ("classic_fusions", "multi-scale_fusions"):

        if experiment_mode == "classic_fusions" and not same_patch_and_mag(encoders):
            raise ValueError("Encoder con patch size o magnification diverse per early fusion classica!")
        
        if fusion_type == "earlyFusion":

            model = create_model(
                MIL_model,
                num_classes=config.NUM_CLASSES,
                in_dim=config.FEATURE_DIM_COMBINED,  # viene aggiornato nel caricamento dei dati
                dropout=do
            )
            
        elif fusion_type == "weightedFusion":

            if experiment_mode == "classic_fusions":

                # Fusione classica (encoder con stessa patch size e mag)
                # Tutti gli encoder sono compatibili spazialmente.
                # list_dims contiene le dimensioni di input di tutti gli encoder secondo l'ordine di arrivo
                list_dims = [config.FEATURE_DIM[enc] for enc in encoders]

            else:
                # Fusione multi-scala (encoder con patch size diverse)
                # Il riferimento è l'encoder con patch size più piccola (griglia più fitta).
                # prima il riferimento, poi i target (tutti gli altri encoder).
                ref_encoder = multiscale_fusion.get_ref_encoder(encoders)

                # Inseriamo in list_dims per primo il tensore corrente che equivale all'encoder con patch size più piccolo,
                # questo perche le informazioni caricate avranno questo ordine
                list_dims = [config.FEATURE_DIM[ref_encoder]] + [config.FEATURE_DIM[enc] for enc in encoders if enc != ref_encoder]

            # Creo l'istanza di Weighted_fusion settando i dati in input 
            fusion = wf.Weighted_fusion(
                list_dims_encoders=list_dims, # dimensioni degli encoder
                output_dim=wf.DIM # dimensione comune 
            )
            # Creazione modello che riceverà il tensore con dimensione comune 
            mil = create_model(MIL_model, num_classes=config.NUM_CLASSES, in_dim=wf.DIM, dropout=do) 
            # Wrapper perche non gestiamo un tensore alla volta ma una lista di tensori
            model = wf.Weighted_fusion_model(fusion, mil)

        else:
            raise ValueError(f"Fusion type '{fusion_type}' non riconosciuto per {experiment_mode}.")

    else:
        raise ValueError(f"Experiment mode '{experiment_mode}' non riconosciuto.")

    model = model.to(device)
    # Creo l'ottimizzatore per aggiornare i pesi del modello durante il training.
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    return model, device, optimizer

def train(WF,train_features , train_labels , device , model , loss_fn , optimizer, ep):


    # Cicliamo sul numero di epoche 
    for epoch in range(ep):

        train_features,train_labels = shuffle(train_features,train_labels)

        # Inizializzo la loss cumulativa per questa epoca
        epoch_loss = 0.0
    
        # Itera su tutte le WSI del training set 
        for feature, label in zip(train_features, train_labels):

            
            if WF:
                # La weighted fusion è abilitata, i dati saranno organizzati in formato di lista di tensori
                feature = [f.to(device) for f in feature]
            else:
                # Sposta il tensore delle patch sulla GPU 
                feature = feature.to(device)
            
            # Converte l'etichetta in un tensore PyTorch e lo sposta su GPU
            # La forma diventa (1,) perché CrossEntropyLoss si aspetta così
            label = torch.tensor([label]).to(device)

            # Forward pass, passa le feature al modello, che restituisce:
            # - results: dizionario con 'logits' (predizioni grezze) e opzionalmente 'loss'
            results, _ = model(feature, loss_fn = loss_fn, label = label)
            
            # Calcola la loss confrontando i logits (predizioni) con l'etichetta vera
            loss = results['loss']

            # Bacward pass, azzera i gradienti accumulati dall'iterazione precedente
            optimizer.zero_grad()
            
            # Calcola i gradienti (derivate della loss rispetto ai pesi del modello)
            loss.backward()
            
            # Aggiorna i pesi del modello usando i gradienti calcolati
            optimizer.step()

            # Aggiunge la loss di questa singola WSI alla loss totale dell'epoca
            epoch_loss += loss.item()


        print(f"Train-Loss from epoch : {epoch} ==> {loss.item()}")


    # Dopo aver processato tutte le WSI del training set, stampa la loss media dell'epoca
    print(f"-----------Epoch {epoch+1}/{ep} - Loss: {epoch_loss/len(train_features):.4f}-----------\n\n")   

def eval(WF,test_features , test_labels , device , model , all_predictions , all_labels_list , loss_fn):

    all_probs = []

    # Itera su tutte le WSI del test set
    for feature, label in zip(test_features, test_labels):
         
        if WF:
                feature = [f.to(device) for f in feature]
        else:
            # Sposta il tensore delle patch sulla GPU (se disponibile)
            feature = feature.to(device)
        
        
        # Forward pass: il modello calcola le predizioni
        # results: dizionario con 'logits' (predizioni grezze)
        results, _ = model(feature, loss_fn = loss_fn , label = torch.tensor([label]).to(device))
        
        # Calcolo probabilità
        probs = torch.softmax(results['logits'], dim=1).cpu().numpy()[0]

        # Aggiunge la probabilità alla lista
        all_probs.append(probs)
        loss = results["loss"]
        print(f"Test-Loss: {loss}")
        
        # Trova la classe con il valore più alto nei logits
        # dim=1 → guarda lungo le 3 classi (SN, SM, STUMP)
        # .numpy()[0] → converte in array NumPy e prende il primo (unico) elemento
        prediction = torch.argmax(results['logits'], dim=1).cpu().numpy()[0]
        
        # Aggiunge la predizione alla lista
        all_predictions.append(prediction)
        
        # Aggiunge l'etichetta vera alla lista (label è già un intero)
        all_labels_list.append(label)

    print("\n\n")


    return all_predictions,all_labels_list,all_probs

def load_type(mode, fusion_type, encoders : list, wsi_names, new_labels, patient_ids, train_ids, test_ids,encoder_type):
    """
        - Se load_type == "single_encoder", carica un singolo encoder.
        - Se load_type == "multi-scale_fusions", allinea gli encoder sulla griglia del più piccolo
          (es. Virchow 224px) per poi applicare early/weighted fusion tra scale diverse.
        - Altrimenti, carica e combina più encoder (early/weighted fusion classica) tramite
          load_data.load_features_combined_EF_WF.
    """
    # Per il caricamento de dati richiamo le rispettive funzioni 2 volte , la prima per i dati di train e la seconda per quelli di test

    if mode == "single_encoder":

        if len(encoders) == 1:
            
            train_val_features, train_val_labels, train_val_patients = load_data.load(
                encoders[0],encoder_type, wsi_names, new_labels, patient_ids, ids_list=train_ids
            )
            test_features, test_labels, test_patients = load_data.load(
                encoders[0], encoder_type, wsi_names, new_labels, patient_ids, ids_list=test_ids
            )
        else :  raise ValueError("Hai selezioneto un numero di encoder errato \n")

    elif(mode == "multi-scale_fusions"):
            
            if len(encoders) >= 2:

                train_val_features, train_val_labels, train_val_patients = multiscale_fusion.load_multiscale_fused(
                encoders , encoder_type, wsi_names, new_labels, patient_ids,fusion_type, ids_list=train_ids
                )
                test_features, test_labels, test_patients = multiscale_fusion.load_multiscale_fused(
                    encoders, encoder_type, wsi_names, new_labels, patient_ids,fusion_type, ids_list=test_ids
                )
            else:  raise ValueError("Hai un solo encoder , non puoi effettuare una fusione \n")

    else:

        if len(encoders) >= 2 :

            if encoder_type == "patch_enc" and same_patch_and_mag(encoders) : # Fusione tra encoder della stessa scala

                train_val_features, train_val_labels, train_val_patients = load_data.load_features_combined_EF_WF(
                encoders,encoder_type, wsi_names, new_labels, patient_ids, fusion_type, ids_list=train_ids
                )
                test_features, test_labels, test_patients = load_data.load_features_combined_EF_WF(
                encoders,encoder_type, wsi_names, new_labels, patient_ids, fusion_type, ids_list=test_ids
                )
            
            elif encoder_type == "slide_enc": # Fusione tra encoder che hanno diversa scala

                train_val_features, train_val_labels, train_val_patients = load_data.load_features_combined_EF_WF(
                encoders,encoder_type, wsi_names, new_labels, patient_ids, fusion_type, ids_list=train_ids
                )
                test_features, test_labels, test_patients = load_data.load_features_combined_EF_WF(
                encoders,encoder_type, wsi_names, new_labels, patient_ids, fusion_type, ids_list=test_ids
                )

            else: raise ValueError("Encoder con patch size o magnification diverse: usa la fusione multi-scala \n")
        
        else :  raise ValueError("Hai un solo encoder , non puoi effettuare una fusione \n")

    return (train_val_features, train_val_labels, train_val_patients,
            test_features, test_labels, test_patients)

def plot(all_accuracies, all_f1_scores, all_sensitivities, all_balanced_acc,all_labels_global, all_cm, all_probs_global):
    """
    Genera tre tipi di grafico:
    1. Boxplot delle metriche principali (accuracy, F1, sensitivity, balanced accuracy) sui fold.
    2. Matrice di confusione media (somma delle matrici di ogni fold).
    3. Curva ROC (una per classe) usando tutte le probabilità dei validation fold aggregate.
    """
    # Boxplot
    data_to_plot = [all_accuracies, all_f1_scores, all_sensitivities, all_balanced_acc]
    boxplot_labels = ["Accuracy", "F1-score", "Sensitivity SM", "Balanced acc"]
    plt.figure(figsize=(8,6))
    try:
        plt.boxplot(data_to_plot, tick_labels=boxplot_labels, showmeans=True, meanline=True)
    except TypeError:
        plt.boxplot(data_to_plot, labels=boxplot_labels, showmeans=True, meanline=True)
    plt.title("Distribuzione delle metriche sui 4 fold")
    plt.ylabel("Punteggio")
    plt.grid(axis="y", linestyle="--", alpha=0.7)
    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    plt.savefig(os.path.join(config.RESULTS_DIR, "boxplot_metrics_folds.png"))
    plt.show()

    # Confusion matrix media (somma delle matrici dei fold)
    mean_cm = np.sum(all_cm, axis=0)
    disp = ConfusionMatrixDisplay(confusion_matrix=mean_cm, display_labels=config.CLASS_NAMES)
    disp.plot(cmap=plt.cm.Blues, values_format="d")
    plt.title("Confusion Matrix")
    plt.savefig(os.path.join(config.RESULTS_DIR, "confusion_matrix_folds.png"))
    plt.show()

    # ROC curve globale
    y_true_bin = label_binarize(all_labels_global, classes=[0,1,2])
    y_probs_global = np.array(all_probs_global)
    plt.figure(figsize=(8,6))
    for i, cl in enumerate(config.CLASS_NAMES):
        fpr, tpr, _ = roc_curve(y_true_bin[:, i], y_probs_global[:, i])
        roc_auc_val = auc(fpr, tpr)
        plt.plot(fpr, tpr, label=f"{cl} (AUC = {roc_auc_val:.2f})")
    plt.plot([0,1], [0,1], "k--", label="Random guess")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC curve (global validation)")
    plt.legend(loc="lower right")
    plt.savefig(os.path.join(config.RESULTS_DIR, "roc_curve_global.png"))
    plt.show()

def metric_calc(val_labels,val_pred,val_probs):

    # Matrice di confusione per le 3 classi
    # è una tabella che confronta le etichette vere con quelle predette dal modello per le 3 classi
    cm = confusion_matrix(val_labels, val_pred, labels=[0,1,2]) 

    # Metriche principali
    accuracy = accuracy_score(val_labels, val_pred) 
    sensitivity = recall_score(val_labels, val_pred, labels=[1], average='micro', zero_division=0)  # per classe SM
    f1 = f1_score(val_labels, val_pred, average='weighted', zero_division=0) 
    precision = precision_score(val_labels, val_pred, average='weighted', zero_division=0) 
    balanced_acc = balanced_accuracy_score(val_labels, val_pred) 
    mcc = matthews_corrcoef(val_labels, val_pred) 


    # Specificità per classe: TN / (TN + FP)
    specificity = []
    for c in range(3):
        tp = cm[c, c]                            # veri positivi: classe c predetta come c
        fp = cm[:, c].sum() - tp                 # altre classi predette come c
        fn = cm[c, :].sum() - tp                 # classe c predetta come altro
        tn = cm.sum() - tp - fp - fn             # tutto il resto
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0
        specificity.append(spec)


    # ROC-AUC (macro media)
    try:
        roc_auc = roc_auc_score(val_labels, np.array(val_probs), multi_class='ovr', average='macro')
    except ValueError:
        roc_auc = 0.0

    return accuracy,sensitivity,f1,precision,balanced_acc,mcc,specificity,roc_auc,cm

def metrics_print(acc,f1,sens,prec,bal_acc,mcc,roc_auc,spec,cm):

    print(f"  Accuracy : {acc:.4f}")
    print(f"  F1-score : {f1:.4f}")
    print(f"  Sensitivity (SM) : {sens:.4f}")
    print(f"  Precision : {prec:.4f}")
    print(f"  Balanced accuracy : {bal_acc:.4f}")
    print(f"  MCC : {mcc:.4f}")
    print(f"  ROC-AUC : {roc_auc:.4f}")
    print(f"  Specificity : - SN {spec[0]:.4f} , - SM {spec[1]:.4f} , - STUMP {spec[2]:.4f}")
    print(f"  Confusion matrix :\n{cm}")
    print("=================================================\n")