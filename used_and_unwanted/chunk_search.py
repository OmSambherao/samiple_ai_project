import os 
import numpy
from openai import OpenAI
from dotenv import load_dotenv
import json

load_dotenv() 

client = OpenAI(
    base_url=os.getenv("BASE_URL"),
    api_key=os.getenv("API_KEY")
)

EMBEDDING_MODEL = os.getenv("EMBED_MODEL")
VECTOR_STORE_FILE = os.getenv("VECTOR_STORE_FILE")
KB_FOLDER = os.getenv("KB_FOLDER")


# ------------------cosine similarity function between two vector ----------------
def get_cosine_similarity ( a, b ) : 

    dot_prod = numpy.dot(a, b)
    norm_a = numpy.linalg.norm(a)
    norm_b = numpy.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot_prod / (norm_a * norm_b)

#-------------------- get embedding by embedding model ----------------------
def get_embedding(text) :
    response = client.embeddings.create(
                model=EMBEDDING_MODEL , 
                input=text
            )
    return response.data[0].embedding

#------------------ loading the document -----------------
def load_document( folder = KB_FOLDER ) :
    document = []

    for filename in sorted( os.listdir( folder )) :
        if not filename.endswith('.txt') :
            continue 

        path = os.path.join(folder , filename ) 
        with open(path , 'r' , encoding='utf-8') as f :
            document.append(
                {
                    "source" : filename , 
                    "text" : f.read()
                }
            )
    
    return document        

#---------------------- add embeding in chunks  
def add_embedding( chunks ) :
    for chunk  in chunks :
        vector = get_embedding( chunk["text"])
        chunk["vector"] = vector

    return chunks      

#-------------- search function ----------------------
def search( query , chunks , top_k = 3 ) :
    query_vector = get_embedding( query )
    result = [] 
    for chunk in chunks :
        score = get_cosine_similarity( chunk["vector"] , query_vector )
        result.append( {
            "score" : float(score) , 
            "source" : chunk["source"] , 
            "chunk_id" : chunk["chunk_id"] , 
            "text" : chunk["text"] , 
            "size" :len( chunk["text"])
        })

    result.sort(key=lambda rec: rec["score"], reverse=True)
    return result[:top_k]     

#------------------- chunking ----------------------
def chunk_document( document ) :
    chunk =[] 
    chunk_id = 0 

    for part in document["text"].split("\n\n") :

        if part.strip():

            chunk.append( {
                "source": document["source"] , 
                "chunk_id" : chunk_id , 
                "text" : part , 
                "size" : len( part )
            })
            chunk_id += 1 

    return chunk 

def create_chunks() :
    chunks = [] 
    documents = load_document()

    for doc in documents :
        chunks.extend(chunk_document( doc ))

    return chunks 

#------------------- saving chunks  ----------------------

def save_vector_store( chunks ):
    with open( VECTOR_STORE_FILE , "w" , encoding="utf-8") as f :
        json.dump( chunks , f , indent=4 )

def load_vector_store() :
    with open( VECTOR_STORE_FILE , "r" , encoding="utf-8") as f :
        return json.load( f ) 
# testing 


user_query = "how many days i can take a paternity leave ?"


chunks = []


if os.path.exists( VECTOR_STORE_FILE ) :
    chunks = load_vector_store()
    print(f"Vector store loaded with {len(chunks)} chunks")
else :
    chunks = create_chunks()
    add_embedding( chunks )
    save_vector_store( chunks )
    print(f"Vector store created with {len(chunks)} chunks")


result = search( user_query , chunks )
for res in result :
    print( f" {res["score"]:.2f} { res["source"]}")
    print (f"{res["text"]}")