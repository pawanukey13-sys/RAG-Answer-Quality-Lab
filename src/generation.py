import json
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError
# Local Ollama configuration
OLLAMA_URL = "http://localhost:11434/api/chat"
OLLAMA_MODEL = "llama3.2:1b"

def build_context(retrieved_chunks):
    """
    Prepare retrieved document chunks as context for the LLM.
    """
    if not retrieved_chunks:
        return "", []
    context_parts = []
    sources = []

    for index, chunk in enumerate(retrieved_chunks, start=1):

        metadata = chunk["metadata"]
        source = metadata.get("source", "Unknown")
        page = metadata.get("page", "Unknown")
        # Give every retrieved chunk a source label
        context_parts.append(
            f"[Source {index}: {source}, Page {page}]\n"
            f"{chunk['text']}"
        )

        source_info = {
            "source": source,
            "page": page
        }

        if source_info not in sources:
            sources.append(source_info)

    context = "\n\n".join(context_parts)

    return context, sources


def generate_answer(query, retrieved_chunks, model_name=OLLAMA_MODEL):
    """
    Generate a document-grounded answer using Ollama.
    """

    if not query.strip():
        raise ValueError("Question cannot be empty.")

    if not retrieved_chunks:
        return {
            "answer": "I could not find relevant information in the provided documents.",
            "sources": []
        }

    #Prepare retrieved text
    context, sources = build_context(retrieved_chunks)

    #  Define instructions for the LLM
    system_prompt = """
    You are a document question-answering assistant.

    Answer the user's question using ONLY the supplied document context.

    Rules:
    1. Do not use outside knowledge.
    2. Do not invent or assume information.
    3. If the answer is not present in the context,
       clearly say that the information was not found.
    4. Give a direct and concise answer.
    5. Cite supporting chunks using their source labels.
    6. When asked to list items, include all Matching items explicitly present in the retrived context.
    7. Do not return only first matching item.
    """

    user_prompt = f"""
    Question:
    {query}

    Retrieved document context:
    {context}

    Answer the question using the provided context.
    """

    # Prepare API request
    payload = {
        "model": model_name,
        "messages": [
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": user_prompt
            }
        ],
        "stream": False,
        "options": {
            "temperature": 0
        }
    }

    request = Request(
        OLLAMA_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST"
    )

    # Step 4: Send request to Ollama
    try:
        with urlopen(request, timeout=180) as response:
            response_data = json.loads(
                response.read().decode("utf-8")
            )

    except HTTPError as error:
        error_details = error.read().decode(
            "utf-8", errors="replace"
        )
        raise RuntimeError(
            f"Ollama HTTP error {error.code}: {error_details}"
        ) from error

    except URLError as error:
        raise RuntimeError(
            "Cannot connect to Ollama. Make sure the Ollama "
            "application is running."
        ) from error

    # Extract generated answer
    answer = (
        response_data.get("message", {})
        .get("content", "")
        .strip()
    )

    if not answer:
        raise RuntimeError("Ollama returned an empty answer.")

    return {
        "answer": answer,
        "sources": sources
    }


if __name__ == "__main__":

    # Import our existing retrieval functions
    from src.retrivqal import (
        load_embedding_model,
        load_vector_database,
        retrieve_chunks
    )

    # Load  embedding model
    embedding_model = load_embedding_model()

    # Connect to Chromadb
    collection = load_vector_database()

    # Ask a question
    user_query = input(
        "\nAsk a question about your document: "
    ).strip()

    #Retrieve relevant chunks
    retrieved_chunks = retrieve_chunks(
        user_query,
        embedding_model,
        collection,
        top_k=3
    )

    # Generate  answer
    response = generate_answer(
        user_query,
        retrieved_chunks
    )

    # Display the answer
    print("\n------- FINAL ANSWER -------")
    print(response["answer"])

    print("\n======= SOURCES ==========")

    for source in response["sources"]:
        print(
            f"File: {source['source']} | "
            f"Page: {source['page']}"
        )
