
from langchain_text_splitters import RecursiveCharacterTextSplitter

# 1. Simulate a long document (Context)
# Notice it has structure: Headers, Paragraphs, and Lists.
long_text = """
# COMPANY HANDBOOK 2024

## 1. LEAVE POLICY
Employees are entitled to 20 days of paid annual leave per year. 
Requests must be submitted 2 weeks in advance.
Unused leave does NOT carry over to the next year.

## 2. REMOTE WORK
Remote work is allowed on Tuesdays and Thursdays.
You must be online on Slack between 10 AM and 4 PM.
Exceptions can be made for medical appointments.

## 3. SECURITY
1. Never share passwords.
2. Lock your screen when leaving your desk.
3. Report phishing emails immediately to security@company.com.
"""

# 2. Configure the Splitter
# chunk_size: Target size of each chunk (in characters)
# chunk_overlap: How much context to repeat between chunks (CRITICAL!)
splitter = RecursiveCharacterTextSplitter(
    chunk_size=250,      
    chunk_overlap=30,    # Repeats the last 30 chars in the next chunk
    separators=["\n\n", "\n", ".", " "] # Priority list of where to cut
)

# 3. Perform the Split
chunks = splitter.create_documents([long_text])

# 4. Inspect the results
print(f"Original Text Length: {len(long_text)}")
print(f"Number of Chunks: {len(chunks)}\n")

for i, chunk in enumerate(chunks):
    print(f"--- Chunk {i+1} ---")
    print(chunk.page_content)
    print(f"[Size: {len(chunk.page_content)} chars]")
    print("")