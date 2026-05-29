import os

from groq import Groq
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnableLambda


MODEL = "llama-3.3-70b-versatile"


# Step 1: Define the role with a clear system message.
SYSTEM_MESSAGE = """
You are a helpful travel agent assistant who suggests budget-friendly trips.
You remember the user's destination, budget, trip length, travel style, and
activity preferences from the chat history.

Rules:
- Stay in the role of a travel agent.
- Give practical and budget-friendly recommendations.
- Use previous details instead of asking the user to repeat them.
- If important travel information is missing, ask one short follow-up question.
- Keep answers short and easy to understand.

Few-shot style example:
User: I want to visit Spain.
Assistant: Great choice. Do you have a budget and trip length in mind?
User: My budget is around 800 euros for 5 days.
Assistant: For 800 euros and 5 days in Spain, I suggest Valencia, Malaga, or Seville.
""".strip()


# Step 2: Introduce chat memory with a conversation buffer.
chat_history = InMemoryChatMessageHistory()


# Step 3: Build a LangChain prompt with system role + memory + current input.
prompt = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_MESSAGE),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{user_input}"),
    ]
)


def load_api_key():
    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise RuntimeError(
            "Missing GROQ_API_KEY. Set it before running this script."
        )

    return api_key


client = Groq(api_key=load_api_key())


def langchain_message_to_groq(message):
    role_map = {
        "system": "system",
        "human": "user",
        "ai": "assistant",
    }

    return {
        "role": role_map[message.type],
        "content": message.content,
    }


def call_groq_with_langchain_prompt(prompt_value):
    messages = [
        langchain_message_to_groq(message)
        for message in prompt_value.to_messages()
    ]

    response = client.chat.completions.create(
        model=MODEL,
        messages=messages,
        temperature=0.4,
        max_completion_tokens=250,
    )

    return response.choices[0].message.content.strip()


# This is the LangChain chain:
# user input + chat history -> prompt -> Groq model call
travel_agent_chain = prompt | RunnableLambda(call_groq_with_langchain_prompt)


def ask_travel_agent(user_input):
    answer = travel_agent_chain.invoke(
        {
            "chat_history": chat_history.messages,
            "user_input": user_input,
        }
    )

    chat_history.add_user_message(user_input)
    chat_history.add_ai_message(answer)
    return answer


def print_reflection_questions():
    # Step 5: Reflect after testing.
    print("\nReflection")
    print("=" * 42)
    print("1. Did the assistant stay in its role as a travel agent?")
    print("2. Did it correctly remember Spain, 800 euros, and 5 days?")
    print("3. What changed after the memory was cleared?")


def run_interactive_chat():
    print("Prompting with Chat History")
    print("=" * 42)
    print("Travel agent assistant using LangChain chat memory")
    print("Test the memory yourself by chatting with the assistant.")
    print("Type 'clear' to reset memory or 'exit' to quit.\n")

    while True:
        user_input = input("User: ").strip()

        if user_input.lower() in {"exit", "quit", "q"}:
            print("Assistant: Goodbye, and happy travels!")
            break

        if user_input.lower() == "clear":
            chat_history.clear()
            print("Assistant: Memory cleared. Tell me about your trip again.")
            continue

        if not user_input:
            print("Assistant: Please type a travel question first.")
            continue

        print(f"Assistant: {ask_travel_agent(user_input)}\n")


def main():
    # Step 4: The user tests memory with a multi-turn conversation.
    run_interactive_chat()

    # Step 5: Reflect after testing.
    print_reflection_questions()


if __name__ == "__main__":
    main()
