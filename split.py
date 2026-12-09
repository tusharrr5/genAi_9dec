from langchain_text_splitters import RecusiveCharacterTextSplitter
from load import load_pdf

def split_txt(text):
    splitter=RecusiveCharacterTextSplitter(chunk_size=100,chunk_overlap=20)
    return splitter.split_text(text)

if __name__=="__main__":
    chunks=load_pdf("/Users/depeshsikarwar/Desktop/GenAI/lec03/sample.pdf")
    print(len(chunks))
    print(chunks[0].page_content)