import os 
import numpy
from openai import OpenAI
from dotenv import load_dotenv


load_dotenv() 

client = OpenAI(
    base_url=os.getenv("BASE_URL"),
    api_key=os.getenv("API_KEY")
)

EMBEDDING_MODEL = os.getenv("EMBED_MODEL")

KB_FOLDER = os.getenv("KB_FOLDER")


# ------------------cosine similarity function between two vector ----------------
def get_cosine_similarity ( a, b ) : 

    dot_prod = numpy.dot(a, b)
    norm_a = numpy.linalg.norm(a)
    norm_b = numpy.linalg.norm(b)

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


    response = client.embeddings.create(
                model=EMBEDDING_MODEL , 
                input=text
            )
    return response.data[0].embedding

# add embeding in document 
def add_embedding( documents ) :
    for doc in documents :
        vector = get_embedding( doc["text"])
        doc["vector"] = vector

    return documents     

#-------------- search function ----------------------

def search( query , documents , top_k = 3 ) :
    query_vector = get_embedding( query )
    result = [] 
    for doc in documents :
        score = get_cosine_similarity( doc["vector"] , query_vector )
        result.append( {
            "score" : float(score) , 
            "source" : doc["source"] , 
            "text" : doc["text"] , 
            "size" :len( doc["text"])
        })

    result.sort(key=lambda rec: rec["score"], reverse=True)
    return result[:top_k]     


# testing 


user_query = "how many days i can take a paternity leave ?"

documents = load_document() 
add_embedding( documents )

result = search( user_query , documents )
for res in result :
    print( f" {res["score"]:.2f} { res["source"]}")