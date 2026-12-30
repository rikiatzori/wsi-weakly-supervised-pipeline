import config 
import utils  
import load_data 
import weighted_fusion as wf
import numpy as np 
import train_eval_slide_weighted as slide_weighted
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
import os 
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier, ExtraTreesClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import cross_val_score, GridSearchCV
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier


random.seed(16) 
np.random.seed(16) 
torch.manual_seed(16) 
torch.cuda.manual_seed_all(16) 
torch.backends.cudnn.deterministic = True 
torch.backends.cudnn.benchmark = False 

# Mappa dei classificatori (definita una volta fuori dal loop)
CLASSIFIER_MAP = {
    "random_forest": RandomForestClassifier,
    "gradient_boosting": lambda: GradientBoostingClassifier(
    learning_rate=0.01,
    n_estimators=200,
    random_state=16
),
    "extra_trees": ExtraTreesClassifier,
    "svm": lambda: SVC(probability=True, random_state=16),
    "knn": KNeighborsClassifier,
    "mlp": MLPClassifier
}

def cross_validation(experiment_mode: str, classifier_name: str, encoders: list, fusion_type: str = None):
    """
    Esegue cross‑validazione per slide encoder.
    experiment_mode: "single_encoder", "classic_fusions"
    classifier_name: nome del classificatore (es. "random_forest")
    encoders: lista di nomi di encoder
    fusion_type: "early_fusion" o "weighted_fusion" (se applicabile)
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # LETTURA METADATI
    wsi_names, new_labels, patient_ids = load_data.metadata_read()

    # SPLIT TRAIN-VAL / TEST
    test_ids, train_ids = load_data.split_train_test(new_labels, patient_ids)

    # CARICAMENTO DATI (usa encoders come lista)
    train_val_features, train_val_labels, train_val_patients,\
    test_features, test_labels, test_patients = utils.load_type(
        mode=experiment_mode,
        fusion_type=fusion_type,      
        encoders=encoders,             # lista di encoder
        wsi_names=wsi_names,
        new_labels=new_labels,
        patient_ids=patient_ids,
        train_ids=train_ids,
        test_ids=test_ids,
        encoder_type="slide_enc"
    )

    if fusion_type == "weightedFusion":
        slide_weighted.run(encoders, train_val_features, train_val_labels, train_val_patients,
                           test_features, test_labels)
        return
    
    # CONVERSIONE A NUMPY
    X_train_features = np.array([t.cpu().detach().numpy().flatten() for t in train_val_features])
    Y_train_labels = np.array(train_val_labels)
    X_test_features = np.array([t.cpu().detach().numpy().flatten() for t in test_features])
    Y_test_labels = np.array(test_labels)
 
    # CROSS‑VALIDAZIONE
    gkf = GroupKFold(n_splits=config.N_FOLDS)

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

    all_probs_global = [] 
    all_labels_global = [] 
    all_preds_global = [] 

    for i, (train_idx, val_idx) in enumerate(gkf.split(X_train_features, Y_train_labels, train_val_patients)):
        X_train = X_train_features[train_idx]
        Y_train = Y_train_labels[train_idx]
        X_val = X_train_features[val_idx]
        Y_val = Y_train_labels[val_idx]

        # Istanzia il classificatore
        clf = CLASSIFIER_MAP[classifier_name]()
        clf.fit(X_train, Y_train)

        Y_preds = clf.predict(X_val)
        Y_probs = clf.predict_proba(X_val)

        all_probs_global.extend(Y_probs) 
        all_labels_global.extend(Y_val) 
        all_preds_global.extend(Y_preds) 

        cm = confusion_matrix(Y_val, Y_preds, labels=[0,1,2])
        accuracy = accuracy_score(Y_val, Y_preds)
        sensitivity = recall_score(Y_val, Y_preds, labels=[1], average='micro', zero_division=0)
        f1 = f1_score(Y_val, Y_preds, average='weighted', zero_division=0)
        precision = precision_score(Y_val, Y_preds, average='weighted', zero_division=0)
        balanced_acc = balanced_accuracy_score(Y_val, Y_preds)
        mcc = matthews_corrcoef(Y_val, Y_preds)
        try:
            roc_auc = roc_auc_score(Y_val, Y_probs, multi_class="ovr", average="macro")
        except:
            roc_auc = 0.0

        # Specificità per classe: TN / (TN + FP)
        specificity = []
        for c in range(3):
            tp = cm[c, c]                            # veri positivi: classe c predetta come c
            fp = cm[:, c].sum() - tp                 # altre classi predette come c
            fn = cm[c, :].sum() - tp                 # classe c predetta come altro
            tn = cm.sum() - tp - fp - fn             # tutto il resto
            spec = tn / (tn + fp) if (tn + fp) > 0 else 0
            specificity.append(spec)

        all_accuracies.append(accuracy)
        all_sensitivities.append(sensitivity)
        all_f1_scores.append(f1)
        all_precision.append(precision)
        all_balanced_acc.append(balanced_acc)
        all_mcc.append(mcc)
        all_roc_auc.append(roc_auc)
        all_specificity_SN.append(specificity[0])
        all_specificity_SM.append(specificity[1])
        all_specificity_STUMP.append(specificity[2])
        all_cm.append(cm)

        print(f"\nFold {i+1}\n==================================")
        print(f"  Accuracy : {accuracy:.4f}")
        print(f"  F1-score : {f1:.4f}")
        print(f"  Sensitivity (SM) : {sensitivity:.4f}")
        print(f"  Precision : {precision:.4f}")
        print(f"  Balanced accuracy : {balanced_acc:.4f}")
        print(f"  MCC : {mcc:.4f}")
        print(f"  ROC-AUC : {roc_auc:.4f}")
        print(f"  Specificity : - SN {specificity[0]:.4f} , - SM {specificity[1]:.4f} , - STUMP {specificity[2]:.4f}")
        print(f"  Confusion matrix :\n{cm}")
        print("=================================================\n")

    # METRICHE GLOBALI
    print("\n" + "="*50)
    print("METRICHE GLOBALI SUI VALIDATION FOLD (tutti insieme)")
    print("="*50)

    global_cm = confusion_matrix(all_labels_global, all_preds_global, labels=[0,1,2])
    global_acc = accuracy_score(all_labels_global, all_preds_global)
    global_f1 = f1_score(all_labels_global, all_preds_global, average='weighted', zero_division=0)
    global_sens = recall_score(all_labels_global, all_preds_global, labels=[1], average='micro', zero_division=0)
    global_prec = precision_score(all_labels_global, all_preds_global, average='weighted', zero_division=0)
    global_bal_acc = balanced_accuracy_score(all_labels_global, all_preds_global)
    global_mcc = matthews_corrcoef(all_labels_global, all_preds_global)

    try:
        global_roc_auc = roc_auc_score(all_labels_global, np.array(all_probs_global), multi_class='ovr', average='macro')
    except:
        global_roc_auc = 0.0

    specificity_global = []
    for c in range(3):
        tp = global_cm[c, c]
        fp = global_cm[:, c].sum() - tp
        fn = global_cm[c, :].sum() - tp
        tn = global_cm.sum() - tp - fp - fn
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0
        specificity_global.append(spec)

    print(f"Accuracy: {global_acc:.4f}")
    print(f"F1-score (weighted): {global_f1:.4f}")
    print(f"Sensitivity (SM): {global_sens:.4f}")
    print(f"Precision (weighted): {global_prec:.4f}")
    print(f"Balanced accuracy: {global_bal_acc:.4f}")
    print(f"MCC: {global_mcc:.4f}")
    print(f"ROC-AUC (macro): {global_roc_auc:.4f}")
    print(f"Specificity SN: {specificity_global[0]:.4f}, SM: {specificity_global[1]:.4f}, STUMP: {specificity_global[2]:.4f}")
    print(f"Confusion matrix (global):\n{global_cm}")

    print("FINE CROSS_VALIDATION")
    print("="*50)

    #utils.plot(all_accuracies, all_f1_scores, all_sensitivities, all_balanced_acc,all_labels_global, all_cm, all_probs_global)

    # VALUTAZIONE FINALE
    final_evaluation(X_train_features, Y_train_labels, X_test_features, Y_test_labels, classifier_name, fusion_type,encoders)


def final_evaluation(X_train_features, Y_train_labels, X_test_features, Y_test_labels, classifier_name, fusion_type,encoders):
    """
    Addestra il modello finale su tutto train+val e valuta sul test set.
    """
    clf = CLASSIFIER_MAP[classifier_name]()
    clf.fit(X_train_features, Y_train_labels)

    Y_preds = clf.predict(X_test_features)
    Y_truths = Y_test_labels
    Y_probs = clf.predict_proba(X_test_features)

    if config.is_Late_fusion:
        np.save(f"{config.RESULTS_DIR}/probabilities_{encoders[0]}.npy",np.array(Y_probs))
        np.save(f"{config.RESULTS_DIR}/labels.npy",np.array(Y_truths))
        np.save(f"{config.RESULTS_DIR}/predictions_{encoders[0]}.npy",np.array(Y_preds))
    
    metrics = {
        'accuracy': accuracy_score(Y_truths, Y_preds),
        'f1_weighted': f1_score(Y_truths, Y_preds, average='weighted', zero_division=0),
        'sensitivity_sm': recall_score(Y_truths, Y_preds, labels=[1], average='micro', zero_division=0),
        'precision_weighted': precision_score(Y_truths, Y_preds, average='weighted', zero_division=0),
        'balanced_accuracy': balanced_accuracy_score(Y_truths, Y_preds),
        'mcc': matthews_corrcoef(Y_truths, Y_preds),
        'confusion_matrix': confusion_matrix(Y_truths, Y_preds, labels=[0,1,2])
    }

    if Y_probs.shape[1] == 3:
        try:
            metrics['roc_auc_macro'] = roc_auc_score(Y_truths, Y_probs, multi_class='ovr', average='macro')
        except ValueError:
            metrics['roc_auc_macro'] = 0.0

    cm = metrics['confusion_matrix']
    for i, name in enumerate(config.CLASS_NAMES):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        tn = cm.sum() - tp - fp - fn
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0
        metrics[f'specificity_{name.lower()}'] = spec

    print("\n" + "="*50)
    print("RISULTATI FINALI SUL TEST INDIPENDENTE")
    print("="*50)
    for key, value in metrics.items():
        if key != "confusion_matrix":
            print(f"{key}: {value:.4f}")
        else:
            print(f"{key}:\n{value}")


