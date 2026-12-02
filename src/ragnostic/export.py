"""Export a pipeline config as a LangChain or LlamaIndex starting-point snippet.

These are *starting points*: framework APIs move, and some Ragnostic components have no
exact equivalent (alpha fusion vs weighted RRF, the offline hash embedder). Every
approximation is called out in a comment in the generated code.
"""

from __future__ import annotations

from ragnostic.models import PipelineConfig

DEFAULT_EMBED_MODEL = "BAAI/bge-small-en-v1.5"


def _embed_model(cfg: PipelineConfig) -> tuple[str, str]:
    if cfg.embedder.type == "st" and cfg.embedder.model:
        return cfg.embedder.model, ""
    return (
        DEFAULT_EMBED_MODEL,
        "# NOTE: Ragnostic evaluated its offline hash embedder; use your real embedding model.\n",
    )


def to_langchain(cfg: PipelineConfig) -> str:
    c, r, rr = cfg.chunker, cfg.retriever, cfg.reranker
    model, embed_note = _embed_model(cfg)
    lines = [
        f"# Ragnostic config {cfg.config_hash()} ({cfg.short_label()}) as a LangChain starting point.",
        "# Verify against your installed LangChain version.",
        "from langchain_huggingface import HuggingFaceEmbeddings",
        "from langchain_community.vectorstores import FAISS",
    ]
    if c.type == "markdown_heading":
        lines += [
            "from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter",
            "",
            'headers = [("#", "h1"), ("##", "h2"), ("###", "h3")]',
            "md_splitter = MarkdownHeaderTextSplitter(headers, strip_headers=False)",
            f"sub_splitter = RecursiveCharacterTextSplitter(chunk_size={c.size}, chunk_overlap={c.overlap})",
            "chunks = sub_splitter.split_documents(",
            "    [d for doc in docs for d in md_splitter.split_text(doc.page_content)]",
            ")",
        ]
    else:
        note = ""
        if c.type == "sentence":
            note = f"  # approximates Ragnostic's {c.size}-sentence windows (~{c.size * 70} chars)"
            size, overlap = c.size * 70, c.overlap * 70
        else:
            size, overlap = c.size, c.overlap
        unit = "  # Ragnostic sizes were in approximate tokens" if c.unit == "tokens" else ""
        lines += [
            "from langchain_text_splitters import RecursiveCharacterTextSplitter",
            "",
            f"splitter = RecursiveCharacterTextSplitter(chunk_size={size}, chunk_overlap={overlap}){note}{unit}",
            "chunks = splitter.split_documents(docs)",
        ]
    lines += [
        "",
        embed_note + f'embeddings = HuggingFaceEmbeddings(model_name="{model}")',
        "vectorstore = FAISS.from_documents(chunks, embeddings)",
    ]
    pool, k = r.candidate_pool, cfg.top_k
    if rr.type == "mmr":
        dense = (
            f'dense = vectorstore.as_retriever(search_type="mmr", '
            f'search_kwargs={{"k": {k}, "fetch_k": {pool}, "lambda_mult": {rr.lambda_:g}}})'
        )
    else:
        dense = f'dense = vectorstore.as_retriever(search_kwargs={{"k": {pool if rr.type == "cross_encoder" else k}}})'
    if r.type in ("bm25", "hybrid"):
        lines += [
            "",
            "from langchain_community.retrievers import BM25Retriever",
            "bm25 = BM25Retriever.from_documents(chunks)",
            f"bm25.k = {pool if rr.type == 'cross_encoder' else k}",
        ]
    if r.type == "dense":
        lines += ["", dense, "retriever = dense"]
    elif r.type == "bm25":
        lines += ["retriever = bm25"]
    else:
        w_dense = 0.5 if r.fusion == "rrf" else r.alpha
        lines += [
            "",
            dense,
            "from langchain.retrievers import EnsembleRetriever",
            "# EnsembleRetriever uses weighted reciprocal-rank fusion"
            + (
                "" if r.fusion == "rrf" else "; Ragnostic used min-max score fusion with this alpha"
            ),
            f"retriever = EnsembleRetriever(retrievers=[dense, bm25], weights=[{w_dense:g}, {1 - w_dense:g}])",
        ]
    if rr.type == "cross_encoder":
        lines += [
            "",
            "from langchain.retrievers import ContextualCompressionRetriever",
            "from langchain.retrievers.document_compressors import CrossEncoderReranker",
            "from langchain_community.cross_encoders import HuggingFaceCrossEncoder",
            f'reranker = CrossEncoderReranker(model=HuggingFaceCrossEncoder(model_name="{rr.model}"), top_n={k})',
            "retriever = ContextualCompressionRetriever(base_compressor=reranker, base_retriever=retriever)",
        ]
    lines += [
        "",
        f"# Pack at most ~{cfg.context_budget_tokens} tokens of the top-{k} chunks, in rank order,",
        "# stopping at the first chunk that doesn't fit (that is what Ragnostic measured).",
    ]
    return "\n".join(lines) + "\n"


def to_llamaindex(cfg: PipelineConfig) -> str:
    c, r, rr = cfg.chunker, cfg.retriever, cfg.reranker
    model, embed_note = _embed_model(cfg)
    k, pool = cfg.top_k, r.candidate_pool
    fetch = pool if rr.type != "none" else k
    lines = [
        f"# Ragnostic config {cfg.config_hash()} ({cfg.short_label()}) as a LlamaIndex starting point.",
        "# Verify against your installed LlamaIndex version.",
        "from llama_index.core import VectorStoreIndex, Settings",
        "from llama_index.embeddings.huggingface import HuggingFaceEmbedding",
    ]
    if c.type == "markdown_heading":
        lines += [
            "from llama_index.core.node_parser import MarkdownNodeParser",
            "parser = MarkdownNodeParser()  # then sub-split long sections",
        ]
    else:
        lines += [
            "from llama_index.core.node_parser import SentenceSplitter",
            "# SentenceSplitter sizes are in tokens; Ragnostic sizes were "
            + ("approximate tokens" if c.unit == "tokens" else "characters (~4-5 chars per token)"),
            f"parser = SentenceSplitter(chunk_size={c.size if c.unit == 'tokens' else max(64, c.size // 4)}, "
            f"chunk_overlap={c.overlap if c.unit == 'tokens' else c.overlap // 4})",
        ]
    lines += [
        "nodes = parser.get_nodes_from_documents(documents)",
        "",
        embed_note + f'Settings.embed_model = HuggingFaceEmbedding(model_name="{model}")',
        "index = VectorStoreIndex(nodes)",
        f"dense = index.as_retriever(similarity_top_k={fetch})",
    ]
    if r.type in ("bm25", "hybrid"):
        lines += [
            "from llama_index.retrievers.bm25 import BM25Retriever",
            f"bm25 = BM25Retriever.from_defaults(nodes=nodes, similarity_top_k={fetch})",
        ]
    if r.type == "dense":
        lines.append("retriever = dense")
    elif r.type == "bm25":
        lines.append("retriever = bm25")
    else:
        mode = "reciprocal_rerank" if r.fusion == "rrf" else "relative_score"
        weights = "" if r.fusion == "rrf" else f", retriever_weights=[{r.alpha:g}, {1 - r.alpha:g}]"
        lines += [
            "from llama_index.core.retrievers import QueryFusionRetriever",
            f'retriever = QueryFusionRetriever([dense, bm25], mode="{mode}", num_queries=1, '
            f"similarity_top_k={fetch}{weights})",
        ]
    if rr.type == "cross_encoder":
        lines += [
            "",
            "from llama_index.core.postprocessor import SentenceTransformerRerank",
            f'postprocessors = [SentenceTransformerRerank(model="{rr.model}", top_n={k})]',
        ]
    elif rr.type == "mmr":
        lines += [
            "",
            f"# MMR (lambda {rr.lambda_:g}): use a vector store that supports MMR queries.",
        ]
    lines.append(
        f"# Context budget: ~{cfg.context_budget_tokens} tokens of the top-{k} nodes, in rank order."
    )
    return "\n".join(lines) + "\n"
