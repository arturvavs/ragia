# %%
from docling.chunking import HybridChunker
from docling.document_converter import DocumentConverter
from transformers import AutoTokenizer
from fastembed import TextEmbedding, SparseTextEmbedding, LateInteractionTextEmbedding
from dotenv import load_dotenv
from tqdm import tqdm
import os
import qdrant_client
import uuid
from qdrant_client import models

# %%
load_dotenv()

DENSE_MODEL = "intfloat/multilingual-e5-large"
SPARSE_MODEL = "Qdrant/BM25"
COLBERT_MODEL = "colbert-ir/colbertv2.0"

QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
QDRANT_CLUSTER_ENDPOINT = os.getenv("QDRANT_CLUSTER_ENDPOINT")


client = qdrant_client.QdrantClient(
    url=QDRANT_CLUSTER_ENDPOINT,
    api_key=QDRANT_API_KEY,

)

dense_model = TextEmbedding(DENSE_MODEL)
sparse_model = SparseTextEmbedding(SPARSE_MODEL)
colbert_model = LateInteractionTextEmbedding(COLBERT_MODEL)

while True:
    query = input('Entre com uma pergunta:')
    dense_query = list(dense_model.passage_embed(query))[0].tolist()
    sparse_query = list(sparse_model.passage_embed(query))[0].as_object()
    colbert_query = list(colbert_model.passage_embed(query))[0].tolist()

    results = client.query_points(
        collection_name='ragia',
        prefetch={
            'prefetch':[
                {'query': dense_query, 'using':'dense', 'limit':10},
                {'query': sparse_query, 'using':'sparse', 'limit':10}
            ],
            'query':models.FusionQuery(fusion=models.Fusion.RRF)
        },
        query= colbert_query,
        using='colbert',
        limit=3
    )

    for r in results.points:
        print(r.score, r.payload["text"])