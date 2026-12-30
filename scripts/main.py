import argparse
import train_eval_patch_enc
import train_eval_slide_enc
import config
import late_fusion as lf
import utils

# rrt escluso: nella versione di MIL-Lab usata accetta solo feature di dimensione 1024
MODELLI_MIL = ["abmil", "clam", "dftd", "dsmil", "ilra", "transformer", "transmil", "wikg"]

# Altri modi accettati per scrivere i nomi dei classificatori
ALIAS_CLASSIFICATORI = {
    "randomforest": "random_forest",
    "gradientboosting": "gradient_boosting",
    "extratrees": "extra_trees",
    "k-nn": "knn"
}

def controlla_argomenti(parser, args):

    # Ferma subito le combinazioni non valide, prima di caricare i dati
    if args.encoder_type == "patch":
        encoder_validi = list(config.percorsi_patch_embedding)
        modelli_validi = MODELLI_MIL
    else:
        encoder_validi = list(config.percorsi_slide_embedding)
        modelli_validi = list(train_eval_slide_enc.CLASSIFIER_MAP)
        args.model_or_classificator = ALIAS_CLASSIFICATORI.get(args.model_or_classificator, args.model_or_classificator)

    if args.model_or_classificator not in modelli_validi:
        parser.error(f"Modello '{args.model_or_classificator}' non valido per {args.encoder_type}. Scegli tra: {', '.join(modelli_validi)}")

    for enc in args.encoders:
        if enc not in encoder_validi:
            parser.error(f"Encoder '{enc}' non valido per {args.encoder_type}. Scegli tra: {', '.join(encoder_validi)}")

    if len(set(args.encoders)) != len(args.encoders):
        parser.error("Hai indicato lo stesso encoder più volte")

    if (args.mode != "single_encoder" or args.fusion == "late") and len(args.encoders) < 2:
        parser.error("Per una fusione servono almeno due encoder")

    if args.encoder_type == "patch" and args.mode == "classic_fusion" and args.fusion != "late" \
        and not utils.same_patch_and_mag(args.encoders):
        parser.error("Encoder con patch size o ingrandimento diversi: usa --mode multi_scale_fusion")

def main():

    config.is_Late_fusion = False

    parser = argparse.ArgumentParser(description="Esegue esperimenti su SOPHIE ")
    
    # 1. Tipo di encoder (obbligatorio)
    parser.add_argument("--encoder_type", type=str, required=True,
                        choices=["patch", "slide"],
                        help="Tipo di encoder: patch o slide")
    
    # 2. Modalità dell'esperimento (obbligatorio)
    parser.add_argument("--mode", type=str, required=True,
                        choices=["single_encoder", "classic_fusion", "multi_scale_fusion"],
                        help="Tipo di esperimento: single_encoder, classic_fusion, multi_scale_fusion")
    
    # 3. Modello (MIL per patch, classificatore sklearn per slide)
    #    Per patch: vedi MODELLI_MIL
    #    Per slide: random_forest, gradient_boosting, extra_trees, svm, knn, mlp
    #    (con la weighted fusion slide viene ignorato: si usa un classificatore PyTorch)
    parser.add_argument("--model_or_classificator", type=str, required=True,
                        help="Modello: per patch es. abmil; per slide es. random_forest")
    
    # 4. Lista di encoder (obbligatoria, almeno uno)
    parser.add_argument("--encoders", type=str, nargs="+", required=True,
                        help="Lista di encoder (es. --encoders univ1 conchv15)")
    
    # 5. Tipo di fusione (solo per modalità fusion)
    parser.add_argument("--fusion", type=str, default=None,
                        choices=["early", "weighted","late"],
                        help="Tipo di fusione")
    
    args = parser.parse_args()
    
    # ------------------------------
    # Controlli di coerenza
    # ------------------------------
    if args.mode != "single_encoder" and args.fusion is None:
        parser.error(f"Per la modalità '{args.mode}' devi specificare il tipo di fusione")
    
    if args.mode == "single_encoder" and len(args.encoders) > 1 and args.fusion!= "late":
        parser.error("In modalità 'single_encoder' indica un solo encoder")

    if args.encoder_type == "slide" and args.mode == "multi_scale_fusion" :
        parser.error(f"Per la modalità '{args.encoder_type}' la fusione multi-scala non esiste")

    controlla_argomenti(parser, args)


    # ------------------------------
    # Preparazione parametri
    # ------------------------------
    if args.mode == "single_encoder":
        experiment_mode = "single_encoder"
        fusion_type = None
        encoders = [args.encoders[0]]  # solo il primo

    elif args.mode == "classic_fusion":
        experiment_mode = "classic_fusions"
        # Mappa il tipo di fusione
        if args.fusion == "early":
            fusion_type = "earlyFusion"
        elif args.fusion == "late":
            fusion_type = "lateFusion"
        else:
            fusion_type = "weightedFusion"
        encoders = args.encoders

    else:  # multi_scale_fusion
        experiment_mode = "multi-scale_fusions"
        if args.fusion == "early":
            fusion_type = "earlyFusion"
        else:
            fusion_type = "weightedFusion"
        encoders = args.encoders
    

    if args.fusion == "late":
        config.is_Late_fusion = True
        if args.encoder_type == "patch":

            lf.late_fusion(encoder_type=args.encoder_type,encoders=args.encoders,MIL_model=args.model_or_classificator)
        else:
            lf.late_fusion(encoder_type=args.encoder_type,encoders=args.encoders,cls=args.model_or_classificator)
            

    # ------------------------------
    # Esecuzione in base al tipo di encoder
    # ------------------------------
    elif args.encoder_type == "patch":

        # Patch encoder → usa modelli MIL
        train_eval_patch_enc.cross_validation(
            experiment_mode=experiment_mode,
            MIL_model=args.model_or_classificator,
            fusion_type=fusion_type,
            encoders=encoders
        )
    
    
    else:

        # Slide encoder → usa classificatori sklearn
        train_eval_slide_enc.cross_validation(
            experiment_mode=experiment_mode,
            classifier_name=args.model_or_classificator,  # es. random_forest, gradient_boosting
            fusion_type=fusion_type,
            encoders=encoders
        )

if __name__ == "__main__":
    main()