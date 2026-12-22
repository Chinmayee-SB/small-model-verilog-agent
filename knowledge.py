import queryPinecone

from utils import askLLM_with_history


import re
import ast


def extract_code(text):
    pattern = r"```(?:\w+)?\s*([\s\S]*?)```"
    matches = re.findall(pattern, text)
    return [m.strip() for m in matches]


def parse_queries(text):
    """Parse RAG queries from an LLM response without executing model text."""
    candidates = extract_code(text)
    candidates.append(text)

    for candidate in candidates:
        try:
            tree = ast.parse(candidate)
        except SyntaxError:
            continue

        for node in tree.body:
            if not isinstance(node, ast.Assign):
                continue
            if not any(isinstance(target, ast.Name) and target.id == "queries" for target in node.targets):
                continue
            try:
                queries = ast.literal_eval(node.value)
            except (ValueError, SyntaxError):
                continue
            if isinstance(queries, dict):
                queries = list(queries.values())
            if isinstance(queries, (list, tuple)) and queries:
                return [str(query) for query in queries]

    for candidate in candidates:
        quoted_queries = re.findall(r"['\"]([^'\"]+)['\"]", candidate)
        if quoted_queries:
            return quoted_queries[:5]

        line_queries = []
        for line in candidate.splitlines():
            line = re.sub(r"^\s*(?:[-*]|\d+[.)])\s*", "", line).strip()
            if line:
                line_queries.append(line)
        if line_queries:
            return line_queries[:5]

    raise ValueError(f"Could not parse queries from LLM response:\n{text}")


def getKnowledge(query_text, mymodel, mytop_k=5):
    if not queryPinecone.knowledge_available():
        # Skip the two LLM calls (query rewrite + summary) when there is no
        # knowledge source at all.
        print("[knowledge] no knowledge source configured; skipping retrieval")
        return ""
    history = [
        {
            "role": "system",
            "content": "You are an expert in verilog design.",
        },
    ]

    prompt = f"""
You are a knowledge retrieval agent for verilog design. Given a query, you will first convert the knowledge query into several RAG query and then, you will summary the retrieval documents.
Here is the query: {query_text}
The knowledge base contains many textbooks about verilog design and may have the specific domain knowledge for a certain module.
First analysis the query and revise it into several sub-queries to retrieve relevant knowledge. 
You should return the queries only in the following python format:
```python
queries = ["query1", "query2", ...]
```
Do not change the variable name "queries". At most 5 elements in queries.
"""
    query_result = askLLM_with_history(prompt, history,mymodel)
    print("Query decomposition result:")
    print(query_result)
    history = history + [{"role": "assistant", "content": query_result}]
    queries = parse_queries(query_result)
    print("Decomposed queries:")
    print(queries)

    results = queryPinecone.queryPinecone(queries, mytop_k)
    print("Retrieved results:")
    for res in results:
        print(res)
        print("-----")
    new_prompt = "Now I have retrieved the following relevant knowledge documents:\n"
    for res in results:
        new_prompt += res["text"] + "\n"
    new_prompt += f"Please summarize the relevant knowledge to help me answer the original query: {query_text}. Provide detailed and technical information. Do not give unrelated information about the query."
    summary = askLLM_with_history(new_prompt, history,mymodel)
    print("Knowledge summary:")
    print(summary)
    return summary


if __name__ == "__main__":
    mymodel = "llama3.1:8b"
    query_text = "I want to design a 4-bit counter that increments on each positive clock edge and resets to zero when it reaches a count of 9 or receives an external reset signal. How can I achieve this?"
    getKnowledge(query_text, mymodel, mytop_k=5)
    #TODO：验证答案效果
