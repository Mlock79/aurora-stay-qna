
from langchain_openai import ChatOpenAI
import os

# Retrieve the top-k relevant chunks from the vector store
def retrieve(query: str, k: int = 2,vectorstore=None) -> list[str]:
    results = vectorstore.similarity_search(query, k=k)

    # Return each chunk with its content and metadata
    return [
        f"Content:\n{r.page_content}\n\nMetadata:\n{r.metadata}"
        for r in results
    ]

# Define the generation function that prompts the LLM with retrieved context
def generate(query, retrieved_chunks,model) -> str:

    # Prompt text changed to match the version tested in the notebook
    prompt = f"""
    You are an AI assistant answering questions about hotel policies.

    User Query:
    {query}

    Retrieved Policy Information:
    {retrieved_chunks}

    Rules:
    How to use the retrieved information:
    1. Use only the retrieved information to answer. Do not use outside knowledge.
    2. Do not guess or assume details that are not stated.
    3. If the answer is not in the retrieved information, reply: "The policy documents provided do not contain this information. Please look it up manually or escalate to the back-office helpdesk."
    4. If only part of what was asked can be answered, answer that part and say what is missing. Do not mention missing information the user did not ask about.
    5. If the rule differs by property and none is named, give the general rule first, then say which property details are needed.
    6. If the retrieved information conflicts, say so and give both versions.

    How to write the answer:
    7. Answer the question directly in the first sentence.
    8. Include any relevant conditions, exceptions, deadlines, or fees mentioned in the retrieved information. If none are mentioned, do not comment on them.
    9. End with the file name of each source document used, taken from its metadata. Example: "Source: aurorastay_room_and_property_information.pdf"

    Answer:
    """

    return model.invoke(prompt)

# Define the full RAG pipeline combining retrieval and generation
def rag(
    query: str,
    k: int = 2,
    model_name: str = "gpt-4o-mini",
    temperature: float = 0.0,
    top_p: float = 1.0,
    max_tokens: int = 512,
    vectorstore=None
):
    # Create the generator model
    model = ChatOpenAI(
        model=model_name,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        openai_api_key=os.getenv('OPENAI_API_KEY'),
        openai_api_base=os.getenv('OPENAI_API_BASE')
    )

    # Retrieve relevant chunks
    retrieved_chunks = retrieve(query=query, k=k,vectorstore=vectorstore)

    # Generate answer using retrieved chunks
    answer = generate(
        query=query,
        retrieved_chunks=retrieved_chunks,
        model=model
    )

    return answer.content, retrieved_chunks
