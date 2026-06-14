# =============================================================================
# RAG Pipeline — Retrieval Augmented Generation from a PDF Document
# =============================================================================
#
# Workflow
# --------
#  Stage 1  PDF Ingestion        Read a PDF and extract per-page text
#  Stage 2  Text Chunking        Split pages into sentence-level chunks
#  Stage 3  Embedding            Encode chunks with a sentence-transformer
#  Stage 4  Semantic Search      Dot-product retrieval over stored embeddings
#  Stage 5  LLM Generation       Load a local Gemma model; generate answers
#  Stage 6  Full RAG Pipeline    Retrieve -> Augment prompt -> Generate
#  Stage 7  RAGAS Evaluation     Score the pipeline on precision/recall/faithfulness
#
# Requirements
# ------------
#  pip install torch pymupdf spacy sentence-transformers transformers
#  pip install accelerate bitsandbytes tqdm pandas ragas datasets langchain-community
#  python -m spacy download en_core_web_sm
#
# Usage
# -----
#  python rag_pipeline.py
#
# Notes
#  - GPU strongly recommended for embedding and LLM inference
#  - Hugging Face token required for gated models (e.g. Gemma)
#  - Set OPENAI_API_KEY env var before running RAGAS evaluation
# =============================================================================


# -- Imports -------------------------------------------------------------------

import os
import re
import random
import textwrap
from time import perf_counter as timer

import numpy as np
import pandas as pd
import torch
import fitz                                    # PyMuPDF
from tqdm.auto import tqdm
from sentence_transformers import SentenceTransformer, util
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from huggingface_hub import login


# -- Device setup --------------------------------------------------------------

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Running on device: {DEVICE}")

# Check available GPU memory and choose an appropriate model size
if torch.cuda.is_available():
    gpu_bytes = torch.cuda.get_device_properties(0).total_memory
    gpu_gb    = round(gpu_bytes / (2 ** 30))
    print(f"Available GPU memory: {gpu_gb} GB")

    if gpu_gb < 5:
        print("Less than 5 GB VRAM — quantization required.")
        USE_QUANT = True
        MODEL_ID  = "google/gemma-2b-it"
    elif gpu_gb < 8:
        print("5–8 GB VRAM — using Gemma 2B with 4-bit quantization.")
        USE_QUANT = True
        MODEL_ID  = "google/gemma-2b-it"
    elif gpu_gb < 19:
        print("8–19 GB VRAM — using Gemma 2B in float16.")
        USE_QUANT = False
        MODEL_ID  = "google/gemma-2b-it"
    else:
        print("19 GB+ VRAM — using Gemma 7B in float16.")
        USE_QUANT = False
        MODEL_ID  = "google/gemma-7b-it"
else:
    USE_QUANT = False
    MODEL_ID  = "google/gemma-2b-it"
    print("No GPU detected — LLM inference will be slow.")

print(f"Selected model  : {MODEL_ID}")
print(f"Use quantization: {USE_QUANT}")


# =============================================================================
# STAGE 1 -- PDF Ingestion
# =============================================================================
# Read a PDF page by page, clean up whitespace, and collect basic text stats
# for each page (character count, word count, estimated token count).
# Token count is approximated as len(text) / 4, which matches the rough
# 1 token per 4 characters heuristic used by most tokenizers.
# =============================================================================

PDF_PATH = "human-nutrition-text.pdf"

# Download the PDF if it is not already present
if not os.path.exists(PDF_PATH):
    print("Downloading PDF corpus...")
    url      = "https://pressbooks.oer.hawaii.edu/humannutrition2/open/download?type=pdf"
    import requests
    response = requests.get(url)
    if response.status_code == 200:
        with open(PDF_PATH, 'wb') as fh:
            fh.write(response.content)
        print(f"PDF saved to {PDF_PATH}")
    else:
        raise RuntimeError(f"Download failed with status {response.status_code}")
else:
    print(f"PDF already present at {PDF_PATH}")


def clean_text(raw: str) -> str:
    """Replace newlines with spaces and strip leading/trailing whitespace."""
    return raw.replace("\n", " ").strip()


def read_pdf_pages(pdf_path: str) -> list:
    """
    Open a PDF and return a list of page dictionaries containing:
      page_number           : adjusted page index
      page_char_count       : number of characters on the page
      page_word_count       : number of whitespace-delimited words
      page_sentence_count   : rough sentence count (split on '. ')
      page_token_count      : estimated token count  (chars / 4)
      text                  : cleaned page text
    """
    doc   = fitz.open(pdf_path)
    pages = []
    for page_num, page in tqdm(enumerate(doc), desc='Reading pages', total=len(doc)):
        raw  = page.get_text()
        text = clean_text(raw)
        pages.append({
            "page_number"          : page_num - 41,   # PDF content starts at page 42
            "page_char_count"      : len(text),
            "page_word_count"      : len(text.split()),
            "page_sentence_count"  : len(text.split(". ")),
            "page_token_count"     : len(text) / 4,
            "text"                 : text,
        })
    return pages


pages_and_texts = read_pdf_pages(PDF_PATH)
print(f"Loaded {len(pages_and_texts)} pages from PDF")

# Quick stats
stats_df = pd.DataFrame(pages_and_texts)
print(stats_df[["page_char_count", "page_word_count", "page_token_count"]].describe().round(2))


# =============================================================================
# STAGE 2 -- Text Chunking
# =============================================================================
# Split each page into individual sentences using spaCy's sentencizer, then
# group consecutive sentences into fixed-size windows (chunks).
# Small chunks (below MIN_CHUNK_TOKENS) are discarded as they tend to be
# headers, footers, or figure captions that add noise to retrieval.
# =============================================================================

from spacy.lang.en import English

CHUNK_SIZE      = 10   # sentences per chunk
MIN_CHUNK_TOKENS = 30  # minimum tokens a chunk must have to be kept

# Build a lightweight spaCy pipeline (sentencizer only — no heavy NLP needed)
nlp = English()
nlp.add_pipe("sentencizer")


def sentencize(text: str, nlp_model) -> list:
    """Return a list of sentence strings extracted from text."""
    return [str(sent) for sent in nlp_model(text).sents]


def batch_into_chunks(sentences: list, chunk_size: int) -> list:
    """Partition a list of sentences into sequential windows of chunk_size."""
    return [sentences[i : i + chunk_size] for i in range(0, len(sentences), chunk_size)]


# Attach sentences and chunks to every page dictionary
for page in tqdm(pages_and_texts, desc='Chunking pages'):
    page["sentences"]      = sentencize(page["text"], nlp)
    page["sentence_chunks"] = batch_into_chunks(page["sentences"], CHUNK_SIZE)
    page["num_chunks"]     = len(page["sentence_chunks"])


# Flatten: each chunk becomes its own record in pages_and_chunks
pages_and_chunks = []

for page in tqdm(pages_and_texts, desc='Flattening chunks'):
    for chunk_sentences in page["sentence_chunks"]:
        # Re-join sentences and normalise spacing around full stops
        joined = "".join(chunk_sentences).replace("  ", " ").strip()
        joined = re.sub(r"\.([A-Z])", r". \1", joined)

        pages_and_chunks.append({
            "page_number"       : page["page_number"],
            "sentence_chunk"    : joined,
            "chunk_char_count"  : len(joined),
            "chunk_word_count"  : len(joined.split()),
            "chunk_token_count" : len(joined) / 4,
        })


# Drop chunks that are too short to be informative
chunk_df      = pd.DataFrame(pages_and_chunks)
pages_and_chunks = (
    chunk_df[chunk_df["chunk_token_count"] > MIN_CHUNK_TOKENS]
    .to_dict(orient="records")
)
print(f"Chunks after filtering: {len(pages_and_chunks)}")


# =============================================================================
# STAGE 3 -- Embedding
# =============================================================================
# Encode every text chunk into a dense vector using a sentence-transformer.
# Batched encoding is significantly faster than encoding one chunk at a time,
# especially on GPU.
#
# The embeddings are saved to a CSV so this expensive step only runs once.
# On subsequent runs the CSV is loaded directly.
# =============================================================================

EMBED_MODEL_NAME  = "all-mpnet-base-v2"
EMBEDDINGS_CSV    = "chunk_embeddings.csv"
EMBED_BATCH_SIZE  = 32

embedding_model = SentenceTransformer(
    model_name_or_path = EMBED_MODEL_NAME,
    device             = DEVICE,
)
print(f"Embedding model loaded: {EMBED_MODEL_NAME}")


if os.path.exists(EMBEDDINGS_CSV):
    # Load pre-computed embeddings to avoid re-running the encoder
    print(f"Loading saved embeddings from {EMBEDDINGS_CSV}")
    saved_df = pd.read_csv(EMBEDDINGS_CSV)
    saved_df['embedding'] = saved_df['embedding'].apply(
        lambda v: np.fromstring(v.strip('[]'), sep=' ')
    )
    pages_and_chunks = saved_df.to_dict(orient='records')
else:
    # Encode all chunks in a single batched pass
    print(f"Encoding {len(pages_and_chunks)} chunks (batch_size={EMBED_BATCH_SIZE})...")
    text_chunks = [c['sentence_chunk'] for c in pages_and_chunks]
    chunk_embeddings = embedding_model.encode(
        text_chunks,
        batch_size       = EMBED_BATCH_SIZE,
        convert_to_tensor = False,
        show_progress_bar = True,
    )
    for chunk, emb in zip(pages_and_chunks, chunk_embeddings):
        chunk['embedding'] = emb

    # Persist embeddings so they can be reloaded without re-encoding
    emb_df = pd.DataFrame(pages_and_chunks)
    emb_df.to_csv(EMBEDDINGS_CSV, index=False)
    print(f"Embeddings saved to {EMBEDDINGS_CSV}")


# Stack all embedding vectors into a single (N, D) tensor for fast retrieval
embeddings = torch.tensor(
    np.array([c['embedding'] for c in pages_and_chunks]),
    dtype = torch.float32,
).to(DEVICE)
print(f"Embedding matrix shape: {embeddings.shape}")


# =============================================================================
# STAGE 4 -- Semantic Search
# =============================================================================
# Encode the user's query with the same embedding model, then compute a
# dot-product similarity score between the query vector and every chunk
# vector.  The top-k highest-scoring chunks are returned as context.
#
# Why dot product?
#   When both vectors are L2-normalised (as sentence-transformers outputs
#   are by default) dot product equals cosine similarity, giving scores in
#   the range [-1, 1]. It is also extremely fast for large embedding tables.
# =============================================================================


def similarity_scores(query: str, emb_matrix: torch.Tensor,
                      model: SentenceTransformer, top_k: int = 5,
                      show_time: bool = True):
    """
    Embed a query and return the top-k most similar chunk scores and indices.

    Parameters
    ----------
    query      : natural-language question
    emb_matrix : (N, D) tensor of pre-computed chunk embeddings
    model      : sentence-transformer used to embed query
    top_k      : number of results to return
    show_time  : print retrieval latency if True

    Returns
    -------
    scores, indices : top-k similarity scores and their positions in emb_matrix
    """
    q_vec  = model.encode(query, convert_to_tensor=True)
    t0     = timer()
    scores = util.dot_score(q_vec, emb_matrix)[0]
    if show_time:
        print(f"[Retrieval] {len(emb_matrix)} chunks scored in {timer()-t0:.5f}s")
    return torch.topk(scores, k=top_k)


def display_top_results(query: str, emb_matrix: torch.Tensor,
                        chunks: list, top_k: int = 5):
    """Print the top-k retrieved chunks with their similarity scores."""
    scores, indices = similarity_scores(query, emb_matrix, embedding_model, top_k)
    print(f"Query: {query}\n")
    print("Results:")
    for rank, (score, idx) in enumerate(zip(scores, indices), start=1):
        print(f"  [{rank}] Score: {score:.4f}")
        print(f"       Page : {chunks[idx]['page_number']}")
        print(textwrap.fill(
            f"       Text : {chunks[idx]['sentence_chunk']}", width=90
        ))
        print()


# Similarity measure reference implementations
def dot_product_sim(v1: torch.Tensor, v2: torch.Tensor) -> torch.Tensor:
    """Scalar dot product between two 1-D tensors."""
    return torch.dot(v1, v2)


def cosine_sim(v1: torch.Tensor, v2: torch.Tensor) -> torch.Tensor:
    """Cosine similarity: dot product divided by the product of L2 norms."""
    return torch.dot(v1, v2) / (torch.norm(v1) * torch.norm(v2))


# Demo search
demo_query = "macronutrients and their functions"
display_top_results(demo_query, embeddings, pages_and_chunks)


# =============================================================================
# STAGE 5 -- Local LLM Setup
# =============================================================================
# Load a Gemma instruction-tuned model from Hugging Face.
# 4-bit quantization (BitsAndBytes) is applied when GPU memory is limited
# (< 8 GB VRAM), halving the memory footprint at a small accuracy cost.
#
# Flash Attention 2 gives faster attention computation on Ampere+ GPUs
# (compute capability >= 8.0). SDPA is used as the fallback.
#
# Set your Hugging Face token via:  export HF_TOKEN=hf_...
# =============================================================================

HF_TOKEN = os.environ.get("HF_TOKEN", "")
if HF_TOKEN:
    login(token=HF_TOKEN)
else:
    print("[WARN] HF_TOKEN not set — gated model download may fail.")

# Optional 4-bit quantization config
quant_cfg = BitsAndBytesConfig(
    load_in_4bit            = True,
    bnb_4bit_compute_dtype  = torch.float16,
) if USE_QUANT else None

# Use Flash Attention 2 when available, otherwise fall back to SDPA
from transformers.utils import is_flash_attn_2_available
attn_impl = (
    "flash_attention_2"
    if is_flash_attn_2_available() and torch.cuda.get_device_capability(0)[0] >= 8
    else "sdpa"
)
print(f"Attention implementation: {attn_impl}")

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

llm_model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    torch_dtype          = torch.float16,
    quantization_config  = quant_cfg,
    attn_implementation  = attn_impl,
    low_cpu_mem_usage    = True,
).to(DEVICE)

print(f"LLM loaded: {MODEL_ID}")


# Helper: count model parameters
def count_parameters(model: torch.nn.Module) -> int:
    """Return total number of trainable parameters in a PyTorch model."""
    return sum(p.numel() for p in model.parameters())


# Helper: estimate GPU memory footprint
def model_memory_gb(model: torch.nn.Module) -> dict:
    """
    Estimate memory consumption of a PyTorch model by summing the byte sizes
    of all parameters and registered buffers.
    """
    param_bytes  = sum(p.nelement() * p.element_size() for p in model.parameters())
    buffer_bytes = sum(b.nelement() * b.element_size() for b in model.buffers())
    total_bytes  = param_bytes + buffer_bytes
    return {
        "bytes" : total_bytes,
        "MB"    : round(total_bytes / 1024 ** 2, 2),
        "GB"    : round(total_bytes / 1024 ** 3, 2),
    }

print(f"Parameters : {count_parameters(llm_model):,}")
print(f"Memory     : {model_memory_gb(llm_model)}")


# =============================================================================
# STAGE 6 -- Full RAG Pipeline
# =============================================================================
# Three components work together:
#
#  1. prompt_builder  -- formats retrieved chunks into a structured prompt
#  2. rag_answer      -- retrieves context, builds prompt, generates answer
#  3. ask             -- user-facing wrapper with clean output formatting
#
# Prompt design
# -------------
# The base prompt instructs the model to extract relevant passages before
# answering, discourages hallucination, and includes two worked examples so
# the model understands the expected answer format (few-shot prompting).
# =============================================================================

BASE_PROMPT = (
    "Based on the context items provided, answer the query below.\n"
    "Extract relevant information from the context before composing your answer.\n"
    "Return only the final answer — do not include your internal reasoning.\n"
    "Aim for clear, thorough explanations.\n"
    "\nExample 1:\n"
    "Query: What are the fat-soluble vitamins?\n"
    "Answer: The fat-soluble vitamins are A, D, E and K. They dissolve in fat,\n"
    "are stored in the liver and fatty tissue, and each plays a distinct role:\n"
    "Vitamin A supports vision and immune function; Vitamin D promotes calcium\n"
    "absorption; Vitamin E acts as an antioxidant; Vitamin K is essential for\n"
    "blood clotting and bone metabolism.\n"
    "\nExample 2:\n"
    "Query: What causes type 2 diabetes?\n"
    "Answer: Type 2 diabetes develops when cells become resistant to insulin,\n"
    "often driven by a prolonged energy surplus, a diet rich in refined sugars\n"
    "and saturated fats, and insufficient physical activity. Over time the\n"
    "pancreas cannot compensate and blood glucose rises chronically.\n"
    "\nNow answer the following:\n"
)


def prompt_builder(query: str, context_items: list) -> str:
    """
    Construct a retrieval-augmented prompt by prepending retrieved context
    chunks as a bullet list before the user query.

    Parameters
    ----------
    query         : the user's question
    context_items : list of chunk dicts returned by similarity_scores()

    Returns
    -------
    Formatted prompt string ready to be tokenized.
    """
    context_block = "- " + "\n- ".join(c["sentence_chunk"] for c in context_items)
    return BASE_PROMPT + f"\nContext:\n{context_block}\n\nQuery: {query}\nAnswer:"


def rag_answer(query: str, top_k: int = 5, temperature: float = 0.7,
               max_new_tokens: int = 512, clean_output: bool = True) -> tuple:
    """
    End-to-end RAG query handler.

    Steps
    -----
    1. Retrieve the top-k most relevant chunks via dot-product similarity.
    2. Attach retrieval scores to each context item for transparency.
    3. Format a retrieval-augmented prompt with the context.
    4. Tokenize the prompt and run the LLM with temperature sampling.
    5. Decode the output and strip the prompt and special tokens.

    Returns
    -------
    (answer_text, context_items)
    """
    scores, indices = similarity_scores(
        query, embeddings, embedding_model, top_k=top_k
    )
    context_items = [pages_and_chunks[i] for i in indices]
    for item, score in zip(context_items, scores):
        item['retrieval_score'] = score.cpu().item()

    prompt    = prompt_builder(query, context_items)
    input_ids = tokenizer(prompt, return_tensors='pt').to(DEVICE)

    with torch.inference_mode():
        output_ids = llm_model.generate(
            **input_ids,
            temperature     = temperature,
            do_sample       = True,
            max_new_tokens  = max_new_tokens,
        )

    decoded = tokenizer.decode(output_ids[0])
    if clean_output:
        decoded = decoded.replace(prompt, "").replace("<bos>", "").replace("<eos>", "")
        decoded = decoded.replace("Sure, here is the answer to the user query:\n\n", "")
    return decoded.strip(), context_items


def ask(query: str, temperature: float = 0.7, max_new_tokens: int = 512):
    """
    Convenience wrapper: runs rag_answer() and pretty-prints the result.
    """
    print('Query:', query)
    answer, ctx = rag_answer(query, temperature=temperature,
                             max_new_tokens=max_new_tokens)
    print("\nAnswer:")
    print(textwrap.fill(answer, width=90))
    print("\nContext sources:")
    for i, item in enumerate(ctx, start=1):
        print(f"  [{i}] Page {item['page_number']} | score {item['retrieval_score']:.4f}")
    return answer, ctx


# Sample queries (mix of nutrition-domain questions)
SAMPLE_QUERIES = [
    "What are macronutrients and what roles do they play in the human body?",
    "How do vitamins and minerals differ in their contributions to health?",
    "Describe how nutrients are digested and absorbed in the human body.",
    "What role does dietary fibre play in digestion?",
    "Explain energy balance and its importance in weight management.",
    "How often should newborns be breastfed?",
    "What are the symptoms of pellagra?",
    "How does saliva contribute to digestion?",
    "What is the recommended daily protein intake based on body weight?",
    "What are micronutrients?",
]

# Run a random query as a pipeline smoke test
test_query = random.choice(SAMPLE_QUERIES)
ask(test_query)


# =============================================================================
# STAGE 7 -- RAGAS Evaluation
# =============================================================================
# Assess pipeline quality across four complementary metrics:
#
#  context_precision   Fraction of retrieved chunks that are relevant
#  context_recall      Fraction of ground-truth info present in context
#  answer_relevancy    How well the generated answer addresses the query
#  faithfulness        How grounded the answer is in the retrieved context
#
# RAGAS uses an LLM as judge; set OPENAI_API_KEY in your environment.
# =============================================================================

import os
from datasets import Dataset
from ragas import evaluate
from ragas.metrics import (
    context_precision,
    context_recall,
    answer_relevancy,
    faithfulness,
)

# Reference questions with curated ground-truth answers
EVAL_PAIRS = [
    (
        "How often should infants be breastfed?",
        "Newborns (birth to 28 days) typically need eight to twelve feedings per day. Between one and three months of age the infant feeds more efficiently and the number of daily feedings often decreases even as total milk intake remains the same.",
    ),
    (
        "What are the symptoms of pellagra?",
        "Pellagra, caused by niacin deficiency, initially presents with fatigue, reduced appetite, and indigestion. These early signs are followed by the four Ds: diarrhoea, dermatitis, dementia, and in severe untreated cases, death.",
    ),
    (
        "How does saliva assist with digestion?",
        "Saliva coats food particles during chewing and delivers salivary amylase, an enzyme that cleaves bonds in disaccharides, oligosaccharides, and starches, breaking them down into shorter glucose chains (dextrins and maltose) before the food reaches the stomach.",
    ),
    (
        "What is the recommended daily protein intake based on body weight?",
        "Protein needs can be estimated with the formula: (body weight in lbs / 2.2) x 0.8 g per kg. Note that using actual rather than ideal body weight may overestimate the requirement for people who are overweight.",
    ),
    (
        "What are micronutrients?",
        "Micronutrients are nutrients required by the body in smaller quantities than macronutrients but are still essential for normal physiological function. They include all essential vitamins and minerals.",
    ),
]


def build_eval_record(question: str, ground_truth: str) -> dict:
    """Run the RAG pipeline on one question and package the result for RAGAS."""
    answer, ctx = rag_answer(question)
    return {
        "question"    : question,
        "answer"      : answer,
        "contexts"    : [c["sentence_chunk"] for c in ctx],
        "ground_truth": ground_truth,
    }


print("Generating RAG answers for evaluation...")
eval_records = []
for q, gt in EVAL_PAIRS:
    print(f"  Processing: {q[:60]}...")
    eval_records.append(build_eval_record(q, gt))

# RAGAS requires an OpenAI-compatible LLM-as-judge
os.environ.setdefault("OPENAI_API_KEY", os.environ.get("OPENAI_API_KEY", ""))

eval_dataset = Dataset.from_pandas(pd.DataFrame(eval_records))

ragas_results = evaluate(
    dataset = eval_dataset,
    metrics = [context_precision, context_recall, answer_relevancy, faithfulness],
)

results_df = ragas_results.to_pandas()

# Identify numeric metric columns
metric_cols = [
    c for c in results_df.columns
    if c not in ('user_input', 'retrieved_contexts', 'response', 'reference')
    and pd.to_numeric(results_df[c], errors='coerce').notna().any()
]

# Per-question breakdown
print("\n" + "=" * 70)
print("  RAG EVALUATION RESULTS")
print("=" * 70)

display_df = pd.DataFrame()
display_df['Question'] = [
    f"Q{i+1}: {row[:55]}{'...' if len(row) > 55 else ''}"
    for i, row in enumerate(results_df['user_input'])
]
for col in metric_cols:
    display_df[col.replace('_', ' ').title()] = results_df[col].round(3)

print(display_df.to_string(index=False))

# Average scores with performance labels
print("\nAverage Scores")
print("-" * 50)
avg_scores = {}
for col in metric_cols:
    avg = results_df[col].mean()
    avg_scores[col] = avg
    label = 'Excellent' if avg >= 0.8 else 'Good' if avg >= 0.6 else 'Fair' if avg >= 0.4 else 'Poor'
    print(f"  {col.replace('_', ' ').title():<28}: {avg:.3f}  {label}")

# Best / worst metric + actionable recommendation
best  = max(avg_scores, key=avg_scores.get)
worst = min(avg_scores, key=avg_scores.get)
print("\nKey Insights")
print("-" * 50)
print(f"  Best  : {best.replace('_', ' ').title()} ({avg_scores[best]:.3f})")
print(f"  Worst : {worst.replace('_', ' ').title()} ({avg_scores[worst]:.3f})")

if avg_scores.get('context_precision', 0) > 0.7 and avg_scores.get('answer_relevancy', 0) < 0.3:
    print("  -> Good retrieval but weak generation. Revise the prompt template.")
if avg_scores.get('context_recall', 0) < 0.5:
    print("  -> Low context recall. Try a finer chunk size or a stronger embedding model.")

# Save full results for later inspection
RESULTS_CSV = "rag_evaluation_results.csv"
export_df = pd.DataFrame(eval_records)
for col in metric_cols:
    export_df[col] = results_df[col].values
export_df.to_csv(RESULTS_CSV, index=False)
print(f"\nDetailed results saved to {RESULTS_CSV}")
print("=" * 70)
