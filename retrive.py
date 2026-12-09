from load import load_pdf
from embed import build_vector_store 
from split import split_txt

def ask(store,question,k=3):
    results = store.similarity_search(question,k=k)
    context=""
    for r in results:
        context+=r.page_content
    print(context)

if __name__ == "__main__":
    store=build_vector_store(split_txt(load_pdf("/User/depeshsikarwar/Desktop/GenAI/lec03/sample.xlsx")))
question=input("question:")
print(ask(store,question))


