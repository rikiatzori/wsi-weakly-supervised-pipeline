import config
import load_data
import utils
import train_eval_patch_enc as train_patch_enc
import train_eval_slide_enc as train_slide_enc
import numpy as np
from sklearn.model_selection import GroupKFold
from sklearn.metrics import accuracy_score, f1_score, recall_score
import torch
import torch.optim
from src.builder import create_model
from sklearn.metrics import accuracy_score, f1_score, recall_score
import itertools
import random
from sklearn.metrics import accuracy_score, f1_score, recall_score, precision_score, \
    balanced_accuracy_score, matthews_corrcoef, roc_auc_score, confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc 
from sklearn.preprocessing import label_binarize 

import matplotlib.pyplot as plt 

def late_fusion(encoder_type,encoders,MIL_model = None,cls = None):

    probs = []
    
    if(encoder_type=="patch"):

        for i in encoders:
            print("\n")
            print("="*50)
            print(f"Current Encoder : {i}")
            print("\n\n")
            train_patch_enc.cross_validation("single_encoder",MIL_model,encoders= [i])
            probs.append(np.load(f"{config.RESULTS_DIR}/probabilities_{i}.npy"))
    else:
        for i in encoders:
            print("\n")
            print("="*50)
            print(f"Current Encoder : {i} ")
            print("\n\n")
            train_slide_enc.cross_validation("single_encoder",classifier_name=cls,encoders= [i])
            probs.append(np.load(f"{config.RESULTS_DIR}/probabilities_{i}.npy"))



    labels = np.load(f"{config.RESULTS_DIR}/labels.npy") # le etichette sopo uguali per tutti

    probs_avg= np.mean(probs,axis=0)

    preds = np.argmax(probs_avg,axis = 1)


    # Calcolo metriche con metric_calc
    acc, sens, f1, prec, bal_acc, mcc, specificity, roc_auc, cm = utils.metric_calc(
        val_labels=labels,
        val_pred=preds,
        val_probs=probs_avg
    )

    # Stampa con metrics_print
    print("\n" + "="*50)
    print("LATE FUSION - RISULTATI")
    print("="*50)
    utils.metrics_print(
        acc=acc,
        f1=f1,
        sens=sens,
        prec=prec,
        bal_acc=bal_acc,
        mcc=mcc,
        roc_auc=roc_auc,
        spec=specificity,
        cm=cm
    )

