import torch
import torch.nn.functional as F
from torch import Tensor

def rank_claims(
        query_embedding: Tensor,
        claim_embeddings: Tensor,
        claim_ids: list[str],
        *,
        top_k: int = 10,
) -> list[tuple[str, float]]: # claim and score

    if not query_embedding.ndim == 2:
        raise ValueError("query_embedding must be a 2D tensor")
    if not query_embedding.shape[0] == 1:
        raise ValueError("query_embedding must have a single row")
    if not claim_embeddings.ndim == 2:
        raise ValueError("claim_embeddings must be a 2D tensor")
    if not query_embedding.shape[1] == claim_embeddings.shape[1]:
        raise ValueError("query_embedding and claim_embeddings must have the same number of columns")
    if len(claim_ids) != claim_embeddings.shape[0]:
        raise ValueError("Number of claim IDs must match the number of claim embeddings")

    query_normalized = F.normalize(query_embedding, p=2, dim=1) # p=2 L2 normalizasyonu demek
    claim_embeddings_normalized = F.normalize(claim_embeddings, p=2, dim=1) # Vektörlerin benzerliğini büyüklüğünden bağımsız değerlendirmek için L2 normalizasyonu 

    scores = query_normalized @ claim_embeddings_normalized.T # dot product cosine similarity
    # [1,D] @ [N,D].T = [1,N]


    if type(top_k) is not int or top_k < 1:
        raise ValueError("top_k must be a positive integer")
    # Aday sayısı azsa mevcut adayların tamamını döndür.
    k = min(top_k, claim_embeddings.shape[0])
    # en yüksek k skoru seçmek
    values, indices = torch.topk(
        scores.squeeze(0), # squeeze(0) [1,n]'i [n] yapıyor ki indices tek bir sayı olsun olmazsa aşağıdaki forda hata verir
        k=k,
        largest=True,
        sorted=True
    )

    return [
        (claim_ids[index], score)
        for index, score in zip(indices.tolist(), values.tolist())
    ]
# Yüksek benzerlik , iddianın doğru olduğunu veya sorguyu desteklediğini göstermez.
# birbirini reddeden 2 cümle de benzer çıkabilir.
# bu fonksiyon, sonraki inceleme için ilgili adayları seçmeye uygun
