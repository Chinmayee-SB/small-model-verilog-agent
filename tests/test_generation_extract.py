from rtl_harness.agents.candidate import extract_generation_code


def test_extracts_fenced_rtl_from_chat_answer():
    answer = "Here it is:\n```verilog\nmodule a(input x, output y);\nassign y = x;\nendmodule\n```\nThis module..."
    code = extract_generation_code(answer)
    assert code.startswith("module a")
    assert code.endswith("endmodule")
    assert "```" not in code
