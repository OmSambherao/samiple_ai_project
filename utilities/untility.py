import os 
from dotenv import load_dotenv

load_dotenv()

DEBUG = os.getenv("DEBUG", "False").lower() in ("true", "1", "t")


START_SEQ ="\033[90m"
END_SEQ ="\033[0m"
def log( text ):
    if DEBUG is True:
        print( f"   {START_SEQ}{text}{END_SEQ}" )