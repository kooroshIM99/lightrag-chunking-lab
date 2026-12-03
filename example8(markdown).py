# example_math_book.py

from langchain_text_splitters import MarkdownHeaderTextSplitter

# 1. Assume we converted the PDF to Markdown (using Marker/LlamaParse)
# Notice how the structure is preserved.
markdown_text = """
# Chapter 3: Differentiation

The derivative measures the rate of change.

## 3.1 The Power Rule
For any real number n, the derivative of x^n is nx^(n-1).
Example: d/dx(x^2) = 2x.

## 3.2 The Chain Rule
The chain rule is used for composite functions.
Formula: d/dx f(g(x)) = f'(g(x)) * g'(x).

# Chapter 4: Integration
Integration is the reverse of differentiation.
"""

# 2. Define the Hierarchy you want to capture
headers_to_split_on = [
    ("#", "Chapter"),       # Level 1 Header
    ("##", "Section"),      # Level 2 Header
    ("###", "Subsection"),  # Level 3 Header
]

# 3. Initialize the Splitter
splitter = MarkdownHeaderTextSplitter(
    headers_to_split_on=headers_to_split_on, 
    strip_headers=False # Keep the header in the text too
)

# 4. Split the text
chunks = splitter.split_text(markdown_text)

# 5. Inspect the "Automatic Metadata"
for chunk in chunks:
    print(f"CONTENT: {chunk.page_content}")
    print(f"METADATA: {chunk.metadata}")
    print("-" * 30)