from datetime import datetime
import json
import string 
import requests 
from ddgs import DDGS
from rag import search
from utilities.untility import log

# ddgs => is a Python library that allows you to perform searches using the DuckDuckGo search engine. It provides a simple interface to send queries and retrieve search results programmatically.



def get_current_time():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")  

def get_city_weather(city):
    url = f"https://wttr.in/{city}?format=3"
    response = requests.get(url)
    if response.status_code == 200:
        return response.text
    else:
        return "Could not retrieve weather information."

def browser_search(query):

    try:
        results = DDGS().text(
            query,
            max_results=5
        )

        if not results:
            return "No search results found."

        search_results = []

        for result in results:
            search_results.append({
                "title": result.get("title"),
                "url": result.get("href"),
                "snippet": result.get("body")
            })

        return search_results

    except Exception as e:
        return f"Search error: {str(e)}"

def search_knowledge_base(query):
    result = search(query , 4) 

    log(f"knowledge_base : search {query}")

    blocks =[] 

    for r in result :
        filename = r["source"]
        chunk_id = r["chunk_id"]
        text = r["text"]
        header = f" #file_name = #{filename} #id= {chunk_id} "
        block = f"{header}\n{text}"
        blocks.append(block)

    return "\n\n".join(blocks)        
# tools = [ {} , {} , {} ]
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_current_time",
            "description": "Get the current time",
            "parameters": {
                "type": "object" , 
                "properties": {
                },

            }
        }
    } , 
    {
        "type": "function",
        "function": {
            "name": "get_city_weather",
            "description": "Get the current weather for a given city",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {
                        "type": "string",
                        "description": "The name of the city to get the weather for"
                    }
                },
                "required": ["city"]
            }
        }
    }
    , 

    {
        "type": "function",
        "function": {
            "name": "browser_search",
            "description": "Search the internet for information about a topic. Use this when the user asks for current information, latest news, or information you don't know. Return a list of search results with titles, URLs, and snippets.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The search query"
                    }
                },
                "required": ["query"]
            }
        }
    }
    , 

    {
        "type": "function",
        "function": {
            "name": "search_knowledge_base",
            "description" : "Searches the Zorvex Technologies company knowledge base: leave, medical, HR, hiring, tech, incident "
                            "reports and travel expense policies. Use it for any question about company policies or documents. "
                            "Returns the most relevant passages with their source.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The user's question, rewritten as a short, self-contained search query.",
                    }
                },
                "required": ["query"],
            },
        },
    }    
]

FUNCTION_NAME_TO_FUNCTION_MAP = {
    "get_current_time": get_current_time ,
    "get_city_weather": get_city_weather , 
    "browser_search": browser_search , 
    "search_knowledge_base": search_knowledge_base
}


def execute_tool(tool_call):

    tool_name = tool_call.function.name
    tool_arguments = json.loads(tool_call.function.arguments)
    log("------------[DEBUG]-------------")
    log(f"Tool requested: {tool_name} | Arguments: {tool_arguments}")

    try:
        function = FUNCTION_NAME_TO_FUNCTION_MAP.get(tool_name)

        if function is None:
            result = f"Tool '{tool_name}' not found"
        else:
            result = function(**tool_arguments)

    except Exception as error:
        result = f"Error executing {tool_name}: {error}"

    log(f"Tool result: {result}")

    return {
        "role": "tool",
        "tool_call_id": tool_call.id,
        "name": tool_name,
        "content": result if isinstance(result, str) else json.dumps(result)
    }

