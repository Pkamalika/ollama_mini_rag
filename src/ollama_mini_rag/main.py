
from pathlib import Path
from rag import create_knowledge_base, get_answer


# Locate personal information file
ROOT = Path(__file__).resolve().parent.parent.parent

PERSONAL_INFO = ROOT / "data" / "personal_info.txt"


def main():

    print("=" * 50)
    print("       KAMALIKA'S PERSONALIZED CHATBOT")
    print("=" * 50)

    # Check personal information file
    if not PERSONAL_INFO.exists():
        print("Error: personal_info.txt not found!")
        return

    # Create knowledge base
    create_knowledge_base(PERSONAL_INFO)

    print("\nChatbot is ready!")
    print("Ask me anything about Kamalika.")
    print("Type 'exit' to stop the chatbot.\n")

    while True:

        question = input("You: ").strip()

        if question.lower() in ["exit", "quit", "bye"]:
            print("\nChatbot: Goodbye! Have a nice day!")
            break

        if not question:
            continue

        try:
            answer = get_answer(question)

            print("\nChatbot:", answer)
            print()

        except Exception as error:
            print("\nError:", error)
            print("Please check whether Ollama is running.\n")


if __name__ == "__main__":
    main()
