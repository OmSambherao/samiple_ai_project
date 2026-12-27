# simentic search 
import os
from openai import OpenAI
import numpy
from dotenv import load_dotenv

load_dotenv()

client = OpenAI(
    base_url=os.getenv("BASE_URL"),
    api_key=os.getenv("API_KEY")
)

def get_embedding(text):
    response = client.embeddings.create(
        model="nomic-embed-text",
        input=text
    )

    # Extract the actual embedding vector
    return response.data[0].embedding


def get_cosine_similarity(a, b):

    dot_prod = numpy.dot(a, b)
    norm_a = numpy.linalg.norm(a)
    norm_b = numpy.linalg.norm(b)

    return dot_prod / (norm_a * norm_b)


text1 = "i am good boy"
text2 = "good boys like to play cricket"
text3 = "water"

a = get_embedding(text1)
b = get_embedding(text2)
c = get_embedding(text3)

print("Similarity 1:", get_cosine_similarity(a, b))
print("Similarity 2:", get_cosine_similarity(a, c))
print("Similarity 3:", get_cosine_similarity(b, c))
