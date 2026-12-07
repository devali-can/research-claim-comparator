import json
from pathlib import Path
from time import perf_counter

from rcc.contracts.claims import PaperClaim
from rcc.contracts.project import ResearchProject
from rcc.evren_adapter import embed_texts
from rcc.retrieval import rank_claims

project_path = Path("artifacts/multihop-rerank-example/project.json")
results_path = Path("artifacts/full-paper-thinking-false/results.json")

project = ResearchProject.model_validate_json(
    project_path.read_text(encoding="utf-8")
)
units_by_id = {unit.id: unit for unit in project.units}

print("Proje birimleri:", list(units_by_id))  # ['H01', 'C01']

results = json.loads(results_path.read_text(encoding="utf-8"))

# Dosyadaki blok sırasını ve her blok içindeki claim sırasını koru.
paper_claims: list[PaperClaim] = [
    PaperClaim.model_validate(saved_claim["claim"])
    for block_record in results["blocks"].values()
    for saved_claim in block_record["claims"]
]

print("Toplam makale claim sayısı:", len(paper_claims))
print("İlk üç claim ID:", [claim.id for claim in paper_claims[:3]])

# Kimlikler ve metinler aynı listeden, aynı sırayla üretilir.
claim_ids = [claim.id for claim in paper_claims]
claim_texts = [claim.text for claim in paper_claims]
claims_by_id = {claim.id: claim for claim in paper_claims}
targets_by_unit = {"H01": ("PC92", "PC93"), "C01": ("PC78",)}
api_seconds: dict[str, float] = {}

print("Makale claim'leri embed ediliyor...")
started = perf_counter()
claim_embeddings = embed_texts(claim_texts)
api_seconds["makale"] = perf_counter() - started
print(
    f"Makale tensor: {list(claim_embeddings.shape)}, "
    f"dtype={claim_embeddings.dtype}, API süresi: {api_seconds['makale']:.3f} sn"
)

for unit_id, target_ids in targets_by_unit.items():
    unit = units_by_id[unit_id]
    print(f"\n{unit_id} embed ediliyor...")
    started = perf_counter()
    query_embedding = embed_texts([unit.text])
    api_seconds[unit_id] = perf_counter() - started
    print(f"{unit_id} metni: {unit.text}")
    print(
        f"Sorgu tensor: {list(query_embedding.shape)}, "
        f"dtype={query_embedding.dtype}, API süresi: {api_seconds[unit_id]:.3f} sn"
    )

    # Makale tensor'ü iki sorgu için de tekrar kullanılır.
    top_matches = rank_claims(
        query_embedding, claim_embeddings, claim_ids, top_k=5
    )
    print(f"Taranan aday: {len(paper_claims)}; ilk 5 sonuç:")
    for position, (claim_id, score) in enumerate(top_matches, start=1):
        print(
            f"{position}. {claim_id} | skor={score:.6f} | "
            f"{claims_by_id[claim_id].text}"
        )

    top_ids = {claim_id for claim_id, _ in top_matches}
    target_matches = top_matches
    if any(target_id not in top_ids for target_id in target_ids):
        print("Hedef kontrolü: aynı tensor'lerle tam sıralama; yeni API çağrısı yok.")
        target_matches = rank_claims(
            query_embedding, claim_embeddings, claim_ids, top_k=len(paper_claims)
        )
    positions_by_id = {
        claim_id: (position, score)
        for position, (claim_id, score) in enumerate(target_matches, start=1)
    }
    for target_id in target_ids:
        position, score = positions_by_id[target_id]
        print(f"Hedef {target_id}: sıra={position}/{len(paper_claims)}, skor={score:.6f}")

# Süreler embed_texts çağrısını, JSON okumayı ve tensor dönüşümünü kapsar.
print(f"\nToplam API çağrısı: {len(api_seconds)}")
print(f"Toplam API çağrı süresi: {sum(api_seconds.values()):.3f} sn")
