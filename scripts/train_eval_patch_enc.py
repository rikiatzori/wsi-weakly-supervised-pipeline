import config 
import utils  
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

random.seed(16)  # per la generazione casuale di Python
np.random.seed(16) # per NumPy (es. split, shuffle).
torch.manual_seed(16) # per PyTorch su CPU (inizializzazione pesi, dropout).
torch.cuda.manual_seed_all(16) # per PyTorch su tutte le GPU.
torch.backends.cudnn.deterministic = True 
torch.backends.cudnn.benchmark = False 




def cross_validation(experiment_mode:str,MIL_model:str ,fusion_type = None, encoders = None): 

    # Aggiorniamo il tipo di fusione scelto
    if fusion_type == "weightedFusion":
        is_weighted_fusion = True
    else:
        is_weighted_fusion = False

    # Imposta il dispositivo dove andremo a spostare i tensori per l'addestramento
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Lettura metadati
    # Ricava le liste di : - nomi delle WSI - etichette - ID paziente dal file Excel
    wsi_names, new_labels, patient_ids = load_data.metadata_read()


    # Split Train-Eval | Test
    # Suddivide i pazienti in due gruppi: train_eval (per CV) e test (indipendente)
    test_ids, train_ids = load_data.split_train_test(new_labels, patient_ids)


    # Carica i dati per training+validation e per il test set in base alla modalità scelta.
    # Il formato dell'output dipende da experiment_mode e fusion_type:
    # - singleEncoder: per ogni WSI, un tensore (embedding del singolo encoder).
    # - early fusion (classica o multi-scala): per ogni WSI, un tensore fuso (concatenazione).
    # - weighted fusion (classica o multi-scala): per ogni WSI, una lista di tensori
    #   (uno per encoder), che verranno fusi dal modello durante il forward.

    train_val_features, train_val_labels, train_val_patients,\
    test_features, test_labels, test_patients = utils.load_type(experiment_mode, fusion_type, encoders,
                                                                wsi_names, new_labels, patient_ids,
                                                                train_ids, test_ids, encoder_type = "patch_enc")
    
    """
    if experiment_mode in ["multi-scale_fusions", "classic_fusions"] and train_val_features:
        if isinstance(train_val_features[0], torch.Tensor):
            np.save(f"fusion_{'_'.join(encoders)}.npy", train_val_features[0].cpu().numpy())
        elif isinstance(train_val_features[0], list):
            # Per weighted fusion, salva il primo tensore della lista come esempio
            np.save(f"fusion_{'_'.join(encoders)}.npy", train_val_features[0][0].cpu().numpy())
  
   """          
    
    # Crea un oggetto GroupKFold per la cross-validation rispettando i gruppi (pazienti)
    # - n_splits=4: divide i dati in 4 fold 
    # - GroupKFold garantisce che TUTTI i campioni dello stesso gruppo (es. stesso patient_id)
    #   finiscano nello stesso fold (train o test), evitando data leakage
    gkf = GroupKFold(n_splits=config.N_FOLDS)


    # IPERPARAMETRI (già ottimizzati)
    lr = 5e-05   # learning rate
    ep = 20      # epoche
    wd = 1e-05   # weight decay (regolarizzazione L2)
    do = 0.3     # dropout

    # Bilanciamento classi 
    # per dare più importanza alle classi meno rappresentate (es. STUMP)
    class_weights = compute_class_weight(
        class_weight="balanced",                 # autocalcola i pesi
        classes=np.unique(train_val_labels),     # Specifica le tre classi (0,1,2).
        y=train_val_labels                       # etichette del training set per calcolare le frequenze
    )
    # Converte i pesi in tensore PyTorch e li sposta su GPU/CPU
    class_weights = torch.tensor(class_weights, dtype=torch.float).to(device)



    print("="*50) 
    print("\nStart Cross-validation\n") 

    # GRID_SEARCH   
    #best_mean_f1 = 0
    #for lr,wd,do,ep in itertools.product(config.LEARNING_RATE,config.WEIGHT_DECAY,config.DROPOUT,config.EPOCHS):

    # Liste metriche per fold
    all_accuracies = [] 
    all_sensitivities = [] 
    all_f1_scores = [] 
    all_precision = [] 
    all_balanced_acc = [] 
    all_mcc = [] 
    all_roc_auc = [] 
    all_specificity_SN = [] 
    all_specificity_SM = [] 
    all_specificity_STUMP = [] 
    all_cm = [] 

    # Liste per aggregazione globale (tutti i validation messi insieme)
    all_probs_global = [] 
    all_labels_global = [] 
    all_preds_global = [] 


    # Cross-Validation (4-fold)
    for i, (train_idx, val_idx) in enumerate( gkf.split(X=train_val_features, y=train_val_labels, groups=train_val_patients) ):

        print(f"-----------{i} FOLD-----------\n") 

        
        # Split del fold corrente
        # Seleziona le feature e le etichette per training e validation di questo fold

        # Train set per il fold corrente
        fold_train_features = [train_val_features[j] for j in train_idx] 
        fold_train_labels = [train_val_labels[j] for j in train_idx] 

        # Test set per il fold corrente
        fold_val_features = [train_val_features[j] for j in val_idx] 
        fold_val_labels = [train_val_labels[j] for j in val_idx] 


        # Creazione modello
    
        model, device, optimizer = utils.createModel(lr, do, wd, MIL_model, encoders, fusion_type, experiment_mode) 

        # Calcoliamo la loss per ogni classe SN, SM, STUMP , bilanciando il contributo di STUMP rispetto alle classi piu recenti
        loss_fn = torch.nn.CrossEntropyLoss(weight=class_weights)   # loss con pesi per classi sbilanciate

     
        # Train
        model.train() 
        print("\n-----------START TRAIN-----------\n") 

        utils.train(is_weighted_fusion,fold_train_features, fold_train_labels, device, model, loss_fn, optimizer, ep) 

        print("\n-----------END TRAIN-----------\n") 



        # 4. Valuation su questo fold
        model.eval() 
        val_pred = [] 
        val_labels = [] 
        
        with torch.no_grad(): 
            print("\n-----------START VALUATION-----------\n")

            val_pred, val_labels, val_probs = utils.eval(is_weighted_fusion,fold_val_features, fold_val_labels, device, model,[], [], loss_fn) 
            
            print("\n-----------END VALUATION-----------\n")



            # Accumula probabilità, etichette e predizioni di tutti i fold
            all_probs_global.extend(val_probs) 
            all_labels_global.extend(val_labels) 
            all_preds_global.extend(val_pred) 


            # Calcolo metriche per fold corrente

            accuracy,\
            sensitivity,\
            f1,\
            precision,\
            balanced_acc,\
            mcc,\
            specificity,\
            roc_auc,cm = utils.metric_calc(val_labels=val_labels,val_pred=val_pred,val_probs=val_probs)
           


            # Accumulo metriche per plot finali
            all_accuracies.append(accuracy)
            all_sensitivities.append(sensitivity)
            all_f1_scores.append(f1)
            all_precision.append(precision)
            all_balanced_acc.append(balanced_acc)
            all_mcc.append(mcc)
            all_roc_auc.append(roc_auc)
            all_cm.append(cm)


            # Stampo risultati per fold corrente
            print(f"\nMetriche per Fold {i+1}\n==================================")
            utils.metrics_print(accuracy,f1,sensitivity,precision,balanced_acc,mcc,roc_auc,specificity,cm)




    # 9. Metriche globali tra tutti i fold

    # Calcola le stesse metriche ma aggregando tutti i validation dei fold
    print("\n" + "="*50)

    # Invece di tutto il blocco di calcolo metriche globali
    global_acc,\
    global_sens,\
    global_f1,\
    global_prec,\
    global_bal_acc,\
    global_mcc,\
    specificity_global,\
    global_roc_auc,\
    global_cm = utils.metric_calc(all_labels_global, all_preds_global, all_probs_global)

    # Stampa metriche globali
    print(f"Metriche globali\n==================================")
    utils.metrics_print(global_acc,global_f1,global_sens,global_prec,global_bal_acc,global_mcc,global_roc_auc,specificity_global,global_cm)
    print("\n\nEnd Cross-validation\n\n")
    print("="*50)


    """
        # GRID SEARCH (commentata, non usata in questa esecuzione)
        # Usata per trovare i migliori iperparametri
        #mean_f1 = np.mean(all_f1_scores)   # dopo tutti i fold
        #if mean_f1 > best_mean_f1:
        #    best_mean_f1 = mean_f1
        #    best_params = (lr, wd, do, ep)
        #    print(best_params)

    """

    utils.plot(all_accuracies,all_f1_scores,all_sensitivities,all_balanced_acc,all_labels_global,all_cm,all_probs_global)

    # Valutazione finale sul test set indipendente
    final_evaluation(test_features, test_labels, lr, do, wd, ep,encoders, \
                     class_weights,  device, train_val_features,  train_val_labels, \
                     fusion_type,is_weighted_fusion,MIL_model,experiment_mode)


def final_evaluation(test_features, test_labels, lr, do, wd, ep,encoders ,
                     class_weights, device, train_val_features, train_val_labels,
                     fusion_type,is_weighted_fusion,MIL_model,experiment_mode):
    
    # Creazione modello per la valutazione finale 
    model, _, optimizer = utils.createModel(lr, do, wd, MIL_model,encoders,fusion_type,experiment_mode)
    
    model = model.to(device)
    # Loss su pesi bilanciati
    loss_fn = torch.nn.CrossEntropyLoss(weight=class_weights)

    print("="*50)
    print("Esperimento su datset di test\n")
    print("\n-----------START TRAIN-----------\n") 

    utils.train(is_weighted_fusion,train_val_features, train_val_labels, device, model, loss_fn, optimizer, ep)

    print("\n-----------END TRAIN-----------\n") 


    model.eval()
    test_pred = []
    test_labels_list = []
    test_probs = []
    with torch.no_grad():

        print("\n-----------START VALUATION-----------\n")

        test_pred, test_labels_list, test_probs = utils.eval(is_weighted_fusion,test_features, test_labels, device, model,test_pred, test_labels_list, loss_fn)

        print("\n-----------END VALUATION-----------\n")
    

    y_true = test_labels_list  # Etichette vere
    y_pred = test_pred          # Etichette prodotte dal modello nella classificazione
    y_probs = np.array(test_probs) # Appartenenza ad ogni classe in percentuale



    # Salvataggio files Late fusion solo per single encoder
    if config.is_Late_fusion :

        np.save(f"{config.RESULTS_DIR}/probabilities_{encoders[0]}.npy",np.array(y_probs))
        np.save(f"{config.RESULTS_DIR}/labels.npy",np.array(y_true))
        np.save(f"{config.RESULTS_DIR}/predictions_{encoders[0]}.npy",np.array(y_pred))


    acc,\
    sens,\
    f1,\
    prec,\
    bal_acc,\
    mcc,\
    specificity,\
    roc_auc,\
    cm = utils.metric_calc(val_labels=y_true,val_pred=y_pred,val_probs=y_probs)
      

    # Stampa risultati finali 
    print("\n" + "="*50)
    print(f"\nMetriche finali di test su dataset indipendente\n==================================")
    utils.metrics_print(acc, f1, sens, prec, bal_acc, mcc, roc_auc, specificity, cm)


    # Nel caso di trovassimo in una weighted fusion dobbiamo riconoscere quando ogni 
    # encoder ha avuto il suo peso nella classificazione
    if is_weighted_fusion :

        fusion_module = model.fusion
        raw_weights = fusion_module.weights.detach().cpu()
        norm_weights = torch.softmax(raw_weights, dim=0).numpy()

        print("\nPesi degli encoder nella weighted fusion (softmax):")

        for name, w in zip(encoders, norm_weights):
            print(f"  {name}: {w:.4f}")




