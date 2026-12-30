import torch
import torch.nn as nn
import torch.nn.functional as F

# Dimensione comune dello spazio di proiezione per tutti gli encoder
DIM = 512


class Weighted_fusion(nn.Module):
    """
    Modulo per weighted fusion di embedding provenienti da encoder diversi.
    
    Questo modulo:
    1. Con layer separati andiamo a proiettare ogni encoder in una dimensione di output comune
    2. Apprende un peso per ogni encoder (normalizzato con softmax)
    3. Combina i vettori proiettati mediante somma pesata
    """

    # Inizializzo il la rete neurale con l'insieme di dimensioni dei vari encoder e la dimensione in output
    # Creo una serie di layer lineari , ognuno per ogni encoder 
    def __init__(self, list_dims_encoders: list, output_dim: int = DIM):
        
        super().__init__()
        
        # Crea un layer lineare separato per ogni encoder

        self.projections = nn.ModuleList([
            nn.Linear(dim, output_dim) for dim in list_dims_encoders
        ])
        
        # Pesi addestrabili per ogni encoder
        # Inizializzati con valori uguali, nessun encoder è favorito
        self.weights = nn.Parameter(
            torch.ones(len(list_dims_encoders)) / len(list_dims_encoders)
        )

    # Forward pass del modulo di weighted fusion
    def forward(self, embeddings_list: list):

        # Normalizza i pesi con softmax: rende i pesi positivi e li fa sommare a 1
        norm_weights = torch.softmax(self.weights, dim=0)
        
        combined = None
        
        # Itera su ogni encoder e sul suo embedding
        for current_encoder, emb in enumerate(embeddings_list):

            # Proietta l'embedding nello spazio comune
            # Input: patch encoder => (num_patches, dim_i) -> Output: (num_patches, output_dim)
            # Input: slide encoder => (dim_i,) -> Output: (output_dim,)

            proj = self.projections[current_encoder](emb)
            
            # Moltiplica la proiezione per il peso normalizzato dell'encoder
            weighted_proj = proj * norm_weights[current_encoder]
            
            # Somma progressivamente tutti i vettori pesati
            if combined is None:
                combined = weighted_proj
            else:
                combined = combined + weighted_proj
        
        return combined # siingolo tensore combinato (num_patches,512)

# Questo si occupa di ottenere la lista di tensori per ogni encoder e di rendere il Modello MIL pronto
class Weighted_fusion_model(nn.Module):

    def __init__(self,fusion,mil):
        super().__init__()
        self.fusion = fusion
        self.mil = mil

# Riceve la lista di tensori (input originale)
# Li passa a fusion
# Il tensore combinato viene passato a mil (modello MIL)
  
    def forward(self,embeddings_list,loss_fn=None,label=None):
        combined = self.fusion(embeddings_list) # Andiamo a fondere la lista di tensori in un unico combinato richiamando la classe Weighted_fusion
        # Aggiunge la dimensione batch solo se manca: (num_patches, 512) -> (1, num_patches, 512)
        if combined.dim() == 2:
            combined = combined.unsqueeze(0)
        return self.mil(combined,loss_fn=loss_fn,label=label) # Rendiamo il modello MIL pronto a ricevere tensori di quella dimensione

class Weighted_fusion_classifier(nn.Module):

    def __init__(self, fusion, num_classes, dropout=0.3):
        super().__init__()
        self.fusion = fusion                  # la tua Weighted_fusion, invariata
        self.classifier = nn.Sequential(
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(DIM, num_classes)       # da 512 numeri a 3 classi
        )

    def forward(self, embeddings_list, loss_fn=None, label=None):
        combined = self.fusion(embeddings_list).reshape(1, -1)
        logits = self.classifier(combined)
        loss = loss_fn(logits, label) if loss_fn is not None else None
        return {"logits": logits, "loss": loss}, {}