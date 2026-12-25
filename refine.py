from utils import askLLM, extract_code
import knowledge
import evalTask
from rag_gate import should_use_knowledge


MAX_REFINE_CODE_CHARS = 30000


def _compact_spec(spec, max_chars=8000):
    if len(spec) <= max_chars:
        return spec
    return (
        spec[:max_chars]
        + "\n\n[Spec truncated in refine prompt because it is very long. "
        "Preserve the original module interface and use the syntax log as the primary repair target.]\n"
    )


def _build_refine_prompt(
    spec,
    refine_code,
    knowledge_section,
    syntax_section,
    previous_context,
    benchmark,
    fixed_context="",
    repair_context="",
):
    compact_spec = _compact_spec(spec)
    large_code_note = ""
    if len(refine_code) > MAX_REFINE_CODE_CHARS:
        large_code_note = f"""
[Large Module Note]
The current Verilog code is very long ({len(refine_code)} characters). Avoid rewriting or redesigning the module.
Make the smallest syntax/interface/Verilog-2005 compatibility edits needed by the feedback.
Still return one complete Verilog code block if possible.
"""

    return previous_context + f"""
The design description is:
{compact_spec}

Now I have the following Verilog code based on the description:
```verilog
{refine_code}
```

{knowledge_section}
{syntax_section}
{large_code_note}
{fixed_context}
{repair_context}

[Instructions]
1. Check if the Verilog code meets the module name and port requirements specified in the design description. If not, refine the code to satisfy these requirements.
2. Only make necessary small adjustments to the code, such as adding minor structures, without altering the main architecture.
3. Return the complete refined Verilog module in a code block.

[Critical Reminder After Code]
- The code above may be very long. Do not continue unrelated implementation or invent missing submodules.
- Prioritize the explicit syntax/interface log if present.
- Preserve all existing ports and preprocessor conditionals.
- Return Verilog code only, inside one code block.

[Constraint]
- Please use the standard Verilog-2005 construct only. Do not use any SystemVerilog constructs such as logic, always_ff, always_comb, int in for-loop headers, typedef, enum, struct, or interface. Declare loop variables as integer before the always block. Use reg for procedurally assigned signals and wire for continuous assignments. The code must be parseable by PyVerilog.
- Use ASCII characters only.
- Do not declare reg, wire, integer, or any variable inside always blocks or procedural blocks. Declare all signals at module scope before any always block.
- Do not use SystemVerilog enum or typedef. For FSMs, define states using parameter constants and declare state registers as reg vectors, e.g. `parameter IDLE = 2'b00; reg [1:0] state, next_state;`.
"""


def _get_refine_knowledge(spec, rtl_code, mymodel):
    prompt = f"""
The design description is:
{spec}

Now I have the following Verilog code based on the description:
{rtl_code}

In this step, you need to find relevant documentation to refine the Verilog code so it meets the design specifications.

There is a knowledge agent that can retrieve relevant Verilog design documentation from a knowledge base.
Write a query to request relevant documents. First analyze the design specifications, then output your query in a code block.

Example
```text
How to optimize the Verilog code of a 4-bit counter that increments on each positive clock edge and resets to zero when it reaches 9 or receives reset?
```
"""
    print("Refine knowledge query prompt:")
    print(prompt)
    first_query = askLLM(prompt, mymodel)
    print("Refine knowledge query result:")
    print(first_query)

    query_text_list = extract_code(first_query)
    print("Extracted query text list:")
    print(query_text_list)
    return knowledge.getKnowledge(query_text_list, mymodel, mytop_k=5)


def _eval_syntax(query_id, result_code_path, code, benchmark):
    if result_code_path is None:
        return None, ""

    if benchmark == "RTLLM":
        syntax_success, _, syn_log, _ = evalTask.evalTaskRtllm(query_id, result_code_path, code)
    elif benchmark == "verilogEval":
        syntax_success, _, syn_log, _ = evalTask.evalTaskVerilogeval(query_id, result_code_path, code)
    elif benchmark == "RTLLM2":
        syntax_success, _, syn_log, _ = evalTask.evalTaskRtllm2(query_id, result_code_path, code)
    elif benchmark in ("VDB_DEV", "VDB_BUILD"):
        syntax_success, _, syn_log, _ = evalTask.evalTaskVdbDevWave(query_id, result_code_path, code, benchmark)
    elif benchmark == "realbench_module":
        syntax_success, _, syn_log, _ = evalTask.evalTaskRealbenchModule(query_id, result_code_path, code)
    elif benchmark == "realbench_system":
        syntax_success, _, syn_log, _ = evalTask.evalTaskRealbenchSystem(query_id, result_code_path, code)
    else:
        raise ValueError(f"Unknown benchmark: {benchmark}")
    return syntax_success, syn_log


def getMyRefine(
    queryId,
    spec,
    rtl_code,
    mymodel,
    result_code_path=None,
    use_knowledge=None,
    benchmark="verilogEval",
    fixed_context="",
    repair_context="",
    syntax_locked=False,
    knowledge_allowed=True,
):
    max_iteration = 3
    syntax_log = ""
    refine_code = rtl_code
    locked_base_code = rtl_code
    history_design = []
    knowledge_results = None
    knowledge_enabled = should_use_knowledge(spec) if use_knowledge is None else use_knowledge
    knowledge_enabled = knowledge_enabled and knowledge_allowed

    for iteration in range(1, max_iteration + 1):
        if knowledge_enabled and knowledge_results is None:
            knowledge_results = _get_refine_knowledge(spec, refine_code, mymodel)
        elif not knowledge_enabled:
            print("Skip refine knowledge RAG: task is clearly simple for this attempt.")

        previous_context = ""
        if history_design:
            previous_context += "In the previous refinement iterations, I have the following syntax results."
            for i, item in enumerate(history_design):
                previous_context += f"\nDesign {i + 1}: {item}"
            previous_context += "\nNow please refine the Verilog code again using the syntax feedback.\n"

        knowledge_section = ""
        if knowledge_results:
            knowledge_section = f"""
The following relevant knowledge documents are retrieved to help refine the Verilog code:
{knowledge_results}
"""

        syntax_section = ""
        if syntax_log:
            syntax_section = f"""
The previous refined code failed syntax/interface checking with this log:
{syntax_log}
Use this log to fix only the necessary syntax, interface, and Verilog-2005 compliance issues.
"""

        prompt = _build_refine_prompt(
            spec,
            refine_code,
            knowledge_section,
            syntax_section,
            previous_context,
            benchmark,
            fixed_context=(
                "\n" + fixed_context + "\n"
                if fixed_context
                else ""
            ),
            repair_context=(
                "\n[Current Repair Context]\n" + repair_context + "\n"
                if repair_context
                else ""
            ),
        )
        print(f"Refine query iteration {iteration}:")
        print(prompt)
        second_query = askLLM(prompt, mymodel)
        print("Refine query result:")
        print(second_query)

        code_blocks = extract_code(second_query)
        for block in reversed(code_blocks):
            if "endmodule" in block:
                refine_code = block
                break
        else:
            raise ValueError("No complete TopModule Verilog code found")

        syntax_success, syntax_log = _eval_syntax(queryId, result_code_path, refine_code, benchmark)
        if syntax_success is None:
            return refine_code
        if syntax_success == 1:
            print(f"Refine syntax passed at iteration {iteration}.")
            return refine_code

        history_design.append(
            {
                "syntax_success": syntax_success,
                "syntax_log": syntax_log,
            }
        )
        if syntax_locked:
            refine_code = locked_base_code
        # Upstream switched RAG on here even when knowledge was disabled for
        # the run, which crashed refine without Pinecone keys and skipped the
        # syntax-repair loop. Only escalate when knowledge is allowed.
        if not knowledge_enabled and knowledge_allowed:
            knowledge_enabled = True
            print("Enable refine knowledge RAG after syntax failure.")

    return refine_code


if __name__ == "__main__":
    with open("", "r") as f:
        topology = f.read()
    mymodel = "llama2"
    # getMyRefine(1, topology, topologyId=37, mymodel=mymodel)
