
from openai import OpenAI
from dotenv import load_dotenv
import os
import json
from types import SimpleNamespace
from utilities.untility import log
from tools import TOOLS, execute_tool


# -------------------- CONFIGURATION --------------------

load_dotenv()

MODEL = os.getenv("MODEL")

client = OpenAI(
    base_url=os.getenv("BASE_URL"),
    api_key=os.getenv("API_KEY")
)

MAX_STEPS = 10

messages = [
    {
        "role": "system",
        "content":(
            "You are a helpful, concise assistant for Zorvex Technologies employees.\n\n"
            "TOOL USAGE RULES:\n"
           
            "1. search_knowledge_base: ALWAYS call this first for ANY question about Zorvex Technologies—"
            "including leave (paid, vacation, sick, maternity, paternity), medical insurance, HR, hiring, "
            "tech docs, incident reports (RCA), or travel expenses. "
            "Rewrite the user's question into a short search query. "
            "Do NOT say you lack access to company policies—call this tool first.\n"
            "2. get_current_time: Call this ONLY when the user asks for the current date or time.\n"
            "3. get_city_weather: Call this ONLY when the user asks for the weather in a specific city.\n"
            "4. browser_search: Call this for latest news, real-time web info, or external topics you don't know.\n"
            "5. General knowledge (greetings, coding, science, everyday advice): Answer directly without calling any tool.\n\n"
            "RESPONSE RULES:\n"
            "- For company questions, answer ONLY using the text returned by search_knowledge_base. Never invent policies.\n"
            "- After answering a company question, cite the exact source returned, e.g., (leave_policy.txt #3).\n"
            "- If the returned passages do not contain the answer, reply EXACTLY: I could not find this in the knowledge base.\n"
            "- Keep all answers clear and under 100 words."
        )
    }
]

#-------------------- STREAMING --------------------


def stream_chat(history):
    """
    Streams the assistant's response and handles tool calls.

    Returns:
        tool_calls: List of tool calls requested by the model.
        full_response: The complete response from the model.
    """
    stream = client.chat.completions.create(
        model=MODEL,
        messages=history,
        tools=TOOLS,
        stream=True
    )

    full_response = ""
   
    calls = {}
    label = False

    try:
        for chunk in stream:
            delta = chunk.choices[0].delta
            
            if delta.content:
                full_response += delta.content
                if not label:
                    print("\n\n 🤖Assistant: ", end="", flush=True)
                    label = True
                
                print(delta.content, end="", flush=True)

            for tc in (delta.tool_calls or []):
                obj = calls.setdefault(
                    tc.index,
                    SimpleNamespace(
                        id=None,
                        function=SimpleNamespace(
                            name="",
                            arguments=""
                        )
                    )
                )

                if tc.id: 
                    obj.id = tc.id
                if tc.function.name:
                    obj.function.name += tc.function.name
                if tc.function.arguments:
                    obj.function.arguments += tc.function.arguments

    except KeyboardInterrupt :
        print("\n\nStreaming interrupted by user.")
        calls = {}

    if label:
        print("\n\n")
    tool_calls = list(calls.values())

    return tool_calls, full_response

def build_tool_calls_payload(tool_calls):
    """
    converts tool_calls into a proper payload format for the assistant's message.

    """
    payload = []
    for tool_call in tool_calls:
        tool_call_dict = {
            "id" : tool_call.id,
            "type" : "function",
            "function" : {
                "name" : tool_call.function.name,
                "arguments" : tool_call.function.arguments 
            }    
        }
        payload.append(tool_call_dict)
    return payload


# -------------------- CHAT LOOP --------------------

try:
    for step in range(MAX_STEPS):

        user_input = input("\n🧑 User: ").strip()

        if user_input.lower() in ["exit", "quit", "bye"]:
            print("Exiting the chat...")
            break

        if not user_input:
            continue

        messages.append({
            "role": "user",
            "content": user_input
        })

        while True:

            tool_calls, full_response = stream_chat(messages)

            # No tool call: model has completed its response
            if not tool_calls:
                if full_response:
                    messages.append({
                        "role": "assistant",
                        "content": full_response
                    })
                break

            log(
                f"Step {step + 1}: Model requested "
                f"{len(tool_calls)} tool calls"
            )

            # Append assistant tool-call message
            messages.append({
                "role": "assistant",
                "content": full_response or None,
                "tool_calls": build_tool_calls_payload(tool_calls)
            })

            # Execute requested tools
            for tool_call in tool_calls:
                log(f"Executing tool: {tool_call.function.name}")

                tool_message = execute_tool(tool_call)

                # Append tool result directly
                messages.append(tool_message)

    else:
        print("\n🤖 Assistant: Maximum steps reached.")

except (KeyboardInterrupt, EOFError):
    print("\n\nExiting the chat...")