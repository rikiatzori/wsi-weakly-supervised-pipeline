"""Weighted fusion addestrabile per gli slide encoder."""
import numpy as np
import torch
from sklearn.model_selection import GroupKFold
from sklearn.utils.class_weight import compute_class_weight

import config
import utils
import weighted_fusion as wf

# Iperparametri: valori di partenza, da scegliere con la cross-validation e mai sul test
LR = 1e-4
EPOCHS = 20
WEIGHT_DECAY = 1e-4
DROPOUT = 0.3


def build(encoders, train_labels, device):
    """Crea modello, loss e ottimizzatore nuovi."""
    fusion = wf.Weighted_fusion([config.FEATURE_DIM[e] for e in encoders], wf.DIM)
    model = wf.Weighted_fusion_classifier(fusion, config.NUM_CLASSES, DROPOUT).to(device)

    # Pesi delle classi calcolati solo sulle slide di training
    classes = np.unique(train_labels)
    weights = np.ones(config.NUM_CLASSES)
    weights[classes] = compute_class_weight("balanced", classes=classes, y=train_labels)
    loss_fn = torch.nn.CrossEntropyLoss(
        weight=torch.tensor(weights, dtype=torch.float).to(device))

    # model.parameters() comprende proiezioni, pesi degli encoder e classificatore
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    return model, loss_fn, optimizer


def fit_and_predict(encoders, X_train, y_train, X_eval, y_eval, device):
    """Addestra su X_train e predice su X_eval usando lo STESSO modello."""
    model, loss_fn, optimizer = build(encoders, y_train, device)
    model.train()
    utils.train(True, X_train, y_train, device, model, loss_fn, optimizer, EPOCHS)

    model.eval()
    with torch.no_grad():
        preds, labels, probs = utils.eval(True, X_eval, y_eval, device, model, [], [], loss_fn)
    return model, preds, labels, probs


def print_metrics(labels, preds, probs):
    acc, sens, f1, prec, bal_acc, mcc, spec, roc_auc, cm = utils.metric_calc(labels, preds, probs)
    utils.metrics_print(acc, f1, sens, prec, bal_acc, mcc, roc_auc, spec, cm)
    return acc, sens, f1, bal_acc, cm


def run(encoders, X, y, patients, X_test, y_test):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    accs, senss, f1s, bals, cms = [], [], [], [], []
    all_labels, all_preds, all_probs = [], [], []

    # Cross-validation: a ogni fold un modello nuovo
    gkf = GroupKFold(n_splits=config.N_FOLDS)
    for i, (tr, va) in enumerate(gkf.split(X, y, patients)):
        _, preds, labels, probs = fit_and_predict(
            encoders, [X[j] for j in tr], [y[j] for j in tr],
            [X[j] for j in va], [y[j] for j in va], device)

        print(f"\nMetriche per Fold {i + 1}\n==================================")
        acc, sens, f1, bal_acc, cm = print_metrics(labels, preds, probs)
        accs.append(acc); senss.append(sens); f1s.append(f1); bals.append(bal_acc); cms.append(cm)
        all_labels.extend(labels); all_preds.extend(preds); all_probs.extend(probs)

    print("\nMetriche globali\n==================================")
    print_metrics(all_labels, all_preds, all_probs)
    utils.plot(accs, f1s, senss, bals, all_labels, cms, all_probs)

    # Modello finale: addestrato su train+validation, valutato sul test
    model, preds, labels, probs = fit_and_predict(encoders, X, y, X_test, y_test, device)
    print("\nMetriche finali di test su dataset indipendente\n==================================")
    print_metrics(labels, preds, probs)

    pesi = torch.softmax(model.fusion.weights.detach().cpu(), dim=0).numpy()
    print("\nPesi degli encoder nella weighted fusion (softmax):")
    for name, w in zip(encoders, pesi):
        print(f"  {name}: {w:.4f}")
