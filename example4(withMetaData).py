from sentence_transformers import SentenceTransformer
import chromadb
from datetime import date




model = SentenceTransformer("all-MiniLM-L6-v2")

client = chromadb.Client()
collection = client.create_collection(name="hr_policies")



documents = [
    # General rule
    "Remote Work Policy:\nEmployees may work remotely up to two days per week.",

    # Exception
    "Remote Work Policy – Exception:\nEmployees on probation are not allowed to work remotely.",

    # Another general rule
    "Leave Policy:\nEmployees are entitled to 20 days of paid annual leave."
]

metadatas = [
    {
        "rule_type": "general",
        "department": "HR",
        "access_level": "internal",
        "effective_from": "2024-01-01"
    },
    {
        "rule_type": "exception",
        "applies_to": "probation",
        "department": "HR",
        "access_level": "internal"
    },
    {
        "rule_type": "general",
        "department": "HR",
        "access_level": "internal",
        "effective_from": "2024-01-01"
    }
]

embeddings = model.encode(documents).tolist()

collection.add(
    documents=documents,
    metadatas=metadatas,
    embeddings=embeddings,
    ids=["remote_general", "remote_exception", "leave_general"]
)



system_context = {
    "user_department": "HR",
    "access_level": "internal",
    "employment_status": "probation"  # try changing to "permanent"
}



def infer_metadata_from_query(query: str):
    inferred = {}

    if "new employee" in query.lower():
        inferred["employment_status"] = "probation"

    return inferred



def build_metadata_filter(system_context, inferred_metadata):
    where = {}

    # Always enforce access control
    where["access_level"] = system_context["access_level"]

    # Optional narrowing — only if certain
    if system_context.get("user_department"):
        where["department"] = system_context["user_department"]

    return where



def retrieve_general(query):
    query_embedding = model.encode(query).tolist()

    return collection.query(
        query_embeddings=[query_embedding],
        n_results=5
    )

def retrieve_exceptions(query, system_context):
    if system_context.get("employment_status") != "probation":
        return None

    query_embedding = model.encode(query).tolist()

    return collection.query(
        query_embeddings=[query_embedding],
        n_results=3,
        where={
            "rule_type": "exception",
            "applies_to": "probation",
            "access_level": system_context["access_level"]
        }
    )



