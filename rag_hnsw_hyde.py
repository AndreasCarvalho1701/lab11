import argparse
import os
from dataclasses import dataclass

import faiss
import numpy as np
from openai import OpenAI
from sentence_transformers import CrossEncoder, SentenceTransformer


@dataclass(frozen=True)
class Fragmento:
    codigo: str
    titulo: str
    texto: str


FRAGMENTOS = [
    Fragmento(
        "MED-001",
        "Enxaqueca com aura",
        "Cefaleia pulsátil unilateral, fotofobia, fonofobia e náusea, podendo ser precedida por escotomas cintilantes ou parestesias transitórias.",
    ),
    Fragmento(
        "MED-002",
        "Cefaleia tensional",
        "Dor em pressão bilateral, intensidade leve a moderada, sem piora relevante ao esforço físico e geralmente sem vômitos.",
    ),
    Fragmento(
        "MED-003",
        "Sinusite bacteriana aguda",
        "Rinorreia purulenta, dor facial em peso, febre e piora após melhora inicial sugerem rinossinusite bacteriana.",
    ),
    Fragmento(
        "MED-004",
        "Hipoglicemia",
        "Sudorese fria, tremores, palpitações, fome intensa e confusão mental podem indicar glicemia capilar reduzida.",
    ),
    Fragmento(
        "MED-005",
        "Crise asmática",
        "Sibilância expiratória, dispneia, tosse seca e uso de musculatura acessória caracterizam exacerbação asmática.",
    ),
    Fragmento(
        "MED-006",
        "Pneumonia comunitária",
        "Febre, tosse produtiva, taquipneia, dor pleurítica e crepitações focais sugerem pneumonia adquirida na comunidade.",
    ),
    Fragmento(
        "MED-007",
        "Refluxo gastroesofágico",
        "Pirose retroesternal, regurgitação ácida e piora pós-prandial ou ao deitar são compatíveis com refluxo gastroesofágico.",
    ),
    Fragmento(
        "MED-008",
        "Gastrite aguda",
        "Epigastralgia em queimação, náuseas e desconforto após anti-inflamatórios podem indicar gastrite ou dispepsia.",
    ),
    Fragmento(
        "MED-009",
        "Apendicite aguda",
        "Dor migratória para fossa ilíaca direita, anorexia, náuseas e sinal de Blumberg positivo indicam suspeita de apendicite.",
    ),
    Fragmento(
        "MED-010",
        "Infecção urinária baixa",
        "Disúria, polaciúria, urgência miccional e dor suprapúbica sem febre alta são achados típicos de cistite.",
    ),
    Fragmento(
        "MED-011",
        "Pielonefrite",
        "Febre, calafrios, dor lombar, náuseas e punho-percussão lombar dolorosa sugerem infecção urinária alta.",
    ),
    Fragmento(
        "MED-012",
        "Anemia ferropriva",
        "Fadiga, palidez cutaneomucosa, queda de cabelo, unhas frágeis e ferritina baixa sugerem deficiência de ferro.",
    ),
    Fragmento(
        "MED-013",
        "Hipertensão arterial",
        "Pressões persistentemente elevadas em medidas adequadas, com avaliação de risco cardiovascular e lesão de órgão-alvo.",
    ),
    Fragmento(
        "MED-014",
        "Acidente vascular cerebral",
        "Déficit neurológico focal súbito, assimetria facial, disartria ou hemiparesia exigem avaliação emergencial para AVC.",
    ),
    Fragmento(
        "MED-015",
        "Vertigem posicional paroxística benigna",
        "Vertigem breve desencadeada por mudança de posição, sem perda auditiva, associada a nistagmo posicional.",
    ),
    Fragmento(
        "MED-016",
        "Otite média aguda",
        "Otalgia, febre, irritabilidade e membrana timpânica abaulada ou hiperemiada sugerem otite média aguda.",
    ),
    Fragmento(
        "MED-017",
        "Dermatite atópica",
        "Prurido crônico, xerose e lesões eczematosas em áreas flexurais são compatíveis com dermatite atópica.",
    ),
    Fragmento(
        "MED-018",
        "Herpes zoster",
        "Dor neuropática em faixa, seguida de vesículas agrupadas em dermátomo unilateral, sugere reativação por varicela-zoster.",
    ),
    Fragmento(
        "MED-019",
        "Trombose venosa profunda",
        "Edema assimétrico de membro inferior, dor em panturrilha, calor local e fatores de risco trombótico sugerem TVP.",
    ),
    Fragmento(
        "MED-020",
        "Síndrome coronariana aguda",
        "Dor torácica opressiva, irradiação para braço esquerdo ou mandíbula, sudorese e náuseas exigem investigação cardíaca.",
    ),
    Fragmento(
        "MED-021",
        "Ansiedade aguda",
        "Palpitações, sensação de falta de ar, tremores, medo intenso e parestesias podem ocorrer em crise de ansiedade.",
    ),
    Fragmento(
        "MED-022",
        "Depressão maior",
        "Humor deprimido, anedonia, alteração de sono, culpa, fadiga e prejuízo funcional por pelo menos duas semanas.",
    ),
    Fragmento(
        "MED-023",
        "Desidratação",
        "Mucosas secas, sede, oligúria, taquicardia e hipotensão postural indicam perda hídrica clinicamente relevante.",
    ),
    Fragmento(
        "MED-024",
        "Dengue",
        "Febre alta, mialgia intensa, dor retro-orbitária, exantema e plaquetopenia são achados frequentes em dengue.",
    ),
]


def gerar_documento_hipotetico(query: str, provider: str) -> str:
    if provider == "openai":
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY não foi configurada.")

        client = OpenAI(api_key=api_key)
        resposta = client.chat.completions.create(
            model=os.getenv("OPENAI_MODEL", "gpt-4.1-mini"),
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Transforme queixas coloquiais em um parágrafo técnico de manual médico. "
                        "Não dê diagnóstico definitivo; use linguagem clínica e termos de busca."
                    ),
                },
                {"role": "user", "content": query},
            ],
            temperature=0.2,
            max_tokens=140,
        )
        return resposta.choices[0].message.content.strip()

    query_normalizada = query.lower()
    if any(palavra in query_normalizada for palavra in ["cabeça", "latej", "luz", "enxaqueca"]):
        return (
            "Paciente relata cefaleia pulsátil, com incômodo à luminosidade compatível com fotofobia. "
            "O quadro pode vir acompanhado de fonofobia, náusea e limitação das atividades, sendo relevante "
            "comparar com descrições técnicas de enxaqueca e cefaleias primárias."
        )
    if any(palavra in query_normalizada for palavra in ["urinar", "xixi", "ard", "banheiro"]):
        return (
            "Paciente relata disúria, polaciúria e urgência miccional, com desconforto suprapúbico. "
            "A descrição deve ser comparada com manuais de cistite e outras infecções do trato urinário."
        )
    if any(palavra in query_normalizada for palavra in ["peito", "braço", "mandíbula", "suor"]):
        return (
            "Paciente relata dor torácica opressiva, possível irradiação para membro superior ou mandíbula, "
            "sudorese e náusea, exigindo comparação com síndrome coronariana aguda."
        )

    return (
        f"Paciente relata: {query}. O documento hipotético deve usar linguagem clínica, sintomas associados, "
        "sinais de alarme e termos técnicos equivalentes para aproximar a busca dos fragmentos de manual."
    )


def normalizar(vetores: np.ndarray) -> np.ndarray:
    vetores = vetores.astype("float32")
    faiss.normalize_L2(vetores)
    return vetores


def criar_indice_hnsw(vetores: np.ndarray, m: int, ef_construction: int, ef_search: int) -> faiss.IndexHNSWFlat:
    dimensao = vetores.shape[1]
    indice = faiss.IndexHNSWFlat(dimensao, m, faiss.METRIC_INNER_PRODUCT)
    indice.hnsw.efConstruction = ef_construction
    indice.hnsw.efSearch = ef_search
    indice.add(vetores)
    return indice


def imprimir_ranking(titulo: str, ranking: list[tuple[int, float]], limite: int) -> None:
    print(f"\n{titulo}")
    print("-" * len(titulo))
    for posicao, (idx, score) in enumerate(ranking[:limite], start=1):
        frag = FRAGMENTOS[idx]
        print(f"{posicao:02d}. {frag.codigo} | score={score:.4f} | {frag.titulo}")
        print(f"    {frag.texto}")


def executar_pipeline(args: argparse.Namespace) -> None:
    print(f"Query original: {args.query}")

    documento_hyde = gerar_documento_hipotetico(args.query, args.hyde_provider)
    print("\nDocumento hipotético gerado para HyDE")
    print("------------------------------------")
    print(documento_hyde)

    embedder = SentenceTransformer(args.embedding_model)
    textos = [f"{f.titulo}. {f.texto}" for f in FRAGMENTOS]
    vetores_base = normalizar(embedder.encode(textos, convert_to_numpy=True, show_progress_bar=False))

    indice = criar_indice_hnsw(
        vetores_base,
        m=args.hnsw_m,
        ef_construction=args.ef_construction,
        ef_search=args.ef_search,
    )

    vetor_query = normalizar(embedder.encode([documento_hyde], convert_to_numpy=True, show_progress_bar=False))
    scores, ids = indice.search(vetor_query, args.top_k)
    candidatos = [(int(idx), float(score)) for idx, score in zip(ids[0], scores[0]) if idx >= 0]
    imprimir_ranking("Top-10 recuperados pelo HNSW + bi-encoder", candidatos, args.top_k)

    cross_encoder = CrossEncoder(args.cross_encoder_model)
    pares = [(args.query, textos[idx]) for idx, _ in candidatos]
    scores_cross = cross_encoder.predict(pares)
    reranqueados = sorted(
        [(idx, float(score)) for (idx, _), score in zip(candidatos, scores_cross)],
        key=lambda item: item[1],
        reverse=True,
    )
    imprimir_ranking("Top-3 após re-ranking com cross-encoder", reranqueados, 3)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Pipeline RAG com HNSW, HyDE e Cross-Encoder.")
    parser.add_argument(
        "--query",
        default="dor de cabeça latejante e luz incomodando",
        help="Pergunta coloquial feita pelo usuário.",
    )
    parser.add_argument(
        "--hyde-provider",
        choices=["template", "openai"],
        default="template",
        help="Use 'openai' para chamar um LLM real via OPENAI_API_KEY; 'template' mantém a demo reprodutível.",
    )
    parser.add_argument("--embedding-model", default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--cross-encoder-model", default="cross-encoder/mmarco-mMiniLMv2-L12-H384-v1")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--hnsw-m", type=int, default=32)
    parser.add_argument("--ef-construction", type=int, default=80)
    parser.add_argument("--ef-search", type=int, default=64)
    return parser.parse_args()


if __name__ == "__main__":
    executar_pipeline(parse_args())
