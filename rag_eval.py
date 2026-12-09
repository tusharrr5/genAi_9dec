from load import load_pdf
from embed import build_vector_store 
from split import split_txt
from retrive import ask
import time

pdf_path="/Users/depeshsikarwar/Desktop/GenAI/lec03/sample.pdf"
GOLDEN_SET = [
    (
        "What is Document Ingestion?",
        "Document Ingestion is the process of extracting information from documents for use in Generative AI pipelines.",
        "extracting information"
    ),
    (
        "Which parser libraries are used for PDF files?",
        "The parser libraries used for PDF files are pypdf and pdfplumber.",
        "pypdf / pdfplumber"
    ),
    (
        "What information should be retained in metadata when chunking multi-page PDFs for RAG?",
        "Page numbers and section headings should be retained in chunk metadata to ensure retrieved passages can be accurately cited.",
        "page numbers and section headings"
    )
]

store = build_vector_store(split_text(load_pdf(pdf_path)))

hits, rrs, grounded, correctness, times = [],[],[],[],[]
for question, ref_answer, ref_chunk in golden_set:
    start = time.time()

    chunks = retrieve(store, question)
    context = "/n/n".join(c.page_content for c in chunks)
    answer = ask(question, chunks)

    times.append(time.time() - start)
    rank = next((i for i, c in enumerate(chunks, 1) if ref_chunk.lower() in c.page_content.lower() ), None)

    times.append(time.time() - start)

      
    hits.append(1 if rank else 0)
    rrs.append(1/rank if rank else 0)

    grounded.append(1 if ref_chunk.lower() in context.lower() else 0)

    correctness.append(1 if ref_answer.lower() in answer.lower() else 0)

    print(f"Question: {question}")
    print(f"Answer: {answer}")
    print(f"Context: {context}")
    print(f"Rank: {rank}")
    print(f"Hits: {hits}")
    print(f"RRs: {rrs}")
    print(f"Grounded: {grounded}")
    print(f"Correctness: {correctness}")
    print(f"Times: {times}")
    