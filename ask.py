import os
from dotenv import load_dotenv

from langchain_google_genai import ChatGoogleGenerativeAI

from load import load_pdf
from chunk import split_text
from embed import build_vector_store

load_dotenv()


llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash-lite",
    temperature=0
)



def ask(question, context):

    prompt = f"""
    Answer the question using only the given context.

    If the answer is not available in the context,
    say "I don't know based on the provided document."

    Context:
    {context}

    Question:
    {question}

    Answer:
    """

    answer = llm.invoke(prompt)

    return answer.content


if __name__ == "__main__":

    
    text = load_pdf(
        "sample pdf/employee_policy_rulebook_sample.pdf"
    )

    
    texts = split_text(text)

    
    store = build_vector_store(texts)

    print("Chat with your PDF! Type 'exit' to stop.")

    
    while True:

        question = input("\nQuestion: ")

        if question.lower().strip() == "exit":
            print("Goodbye!")
            break

       
        results = store.similarity_search(
            question,
            k=3
        )

        context = "\n\n".join(
            r.page_content for r in results
        )

       
        response = ask(question, context)

        print("\nAnswer:")
        print(response)